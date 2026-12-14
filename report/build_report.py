#!/usr/bin/env python3
"""Build the private Uzbek report from the frozen, measured experiment.

python report/build_report.py --draft
python report/build_report.py

The final build refuses missing experiment metrics. Drafts visibly mark every
unavailable result and never synthesize plots or accuracy values. Original
CHA355 illustrations belong in the private report, not the public web bundle.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from pathlib import Path
from xml.sax.saxutils import escape

from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    BaseDocTemplate, Frame, PageTemplate, Paragraph, Spacer, PageBreak,
    NextPageTemplate, Table, TableStyle, Image, Preformatted, KeepTogether,
)
from reportlab.platypus.tableofcontents import TableOfContents

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "report"
WIDTH, HEIGHT = A4
MARGIN = 46
CONTENT = WIDTH - 2 * MARGIN
NAVY = colors.HexColor("#152B43")
TEAL = colors.HexColor("#087F77")
INK = colors.HexColor("#213044")
MUTED = colors.HexColor("#526579")
PALE = colors.HexColor("#EFF5F6")
LINE = colors.HexColor("#D4DFE4")
GOLD = colors.HexColor("#BC8A43")


def read_json(path, required=True):
    path = ROOT / path
    if not path.exists():
        if required:
            raise FileNotFoundError(path)
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def read_csv(path):
    path = ROOT / path
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def number(value, digits=3):
    if value is None:
        return "Hisoblanmagan"
    return f"{float(value):.{digits}f}"


def integer(value):
    return f"{int(value):,}".replace(",", " ") if value is not None else "Hisoblanmagan"


def register_fonts():
    roots = [Path("/usr/share/fonts/truetype"), OUT / "fonts"]
    choices = {
        "Body": ["noto/NotoSerif-Regular.ttf", "NotoSerif-Regular.ttf"],
        "BodyBold": ["noto/NotoSerif-Bold.ttf", "NotoSerif-Bold.ttf"],
        "BodyItalic": ["noto/NotoSerif-Italic.ttf", "NotoSerif-Italic.ttf"],
        "UI": ["artifacts/inter/Inter_400Regular.ttf", "noto/NotoSans-Regular.ttf", "NotoSans-Regular.ttf"],
        "UIBold": ["artifacts/inter/Inter_700Bold.ttf", "noto/NotoSans-Bold.ttf", "NotoSans-Bold.ttf"],
        "Code": ["dejavu/DejaVuSansMono.ttf", "DejaVuSansMono.ttf"],
    }
    for name, relative_paths in choices.items():
        candidates = [root / relative for root in roots for relative in relative_paths]
        match = next((p for p in candidates if p.is_file()), None)
        if match is None:
            raise FileNotFoundError(f"Font {name}: install Noto Serif/Sans and DejaVu Sans Mono, or copy TTFs to report/fonts.")
        pdfmetrics.registerFont(TTFont(name, str(match)))
    pdfmetrics.registerFontFamily("Body", normal="Body", bold="BodyBold", italic="BodyItalic", boldItalic="BodyBold")
    pdfmetrics.registerFontFamily("UI", normal="UI", bold="UIBold", italic="UI", boldItalic="UIBold")


def styles():
    sheet = getSampleStyleSheet()
    result = {
        "body": ParagraphStyle("B", fontName="Body", fontSize=10, leading=14.25,
                               textColor=INK, spaceAfter=7.5, allowWidows=0, allowOrphans=0),
        "small": ParagraphStyle("S", fontName="Body", fontSize=9.15, leading=12.5,
                                textColor=INK, spaceAfter=6),
        "h1": ParagraphStyle("H1", fontName="UIBold", fontSize=18, leading=23,
                             textColor=NAVY, spaceAfter=14, keepWithNext=True),
        "h2": ParagraphStyle("H2", fontName="UIBold", fontSize=11.5, leading=15.5,
                             textColor=TEAL, spaceBefore=6, spaceAfter=6, keepWithNext=True),
        "caption": ParagraphStyle("Caption", fontName="UI", fontSize=8.2, leading=11.2,
                                  textColor=MUTED, spaceBefore=5, spaceAfter=9),
        "table": ParagraphStyle("TableCell", fontName="UI", fontSize=8.55, leading=11.6, textColor=INK),
        "tablehead": ParagraphStyle("TableHead", fontName="UIBold", fontSize=8.55, leading=11.5, textColor=colors.white),
        "source": ParagraphStyle("Source", fontName="Body", fontSize=8.25, leading=11,
                                 textColor=INK, spaceAfter=2),
        "url": ParagraphStyle("URL", fontName="UI", fontSize=7.25, leading=9.5,
                              textColor=TEAL, spaceAfter=5, wordWrap="CJK"),
        "code": ParagraphStyle("CodeBlock", fontName="Code", fontSize=7.4, leading=9.5,
                               textColor=INK, spaceAfter=5),
        "command": ParagraphStyle("Command", fontName="Code", fontSize=8, leading=11,
                                  textColor=NAVY, backColor=PALE, borderPadding=8, spaceAfter=9),
        "formula": ParagraphStyle("Formula", fontName="UI", fontSize=10, leading=16,
                                  textColor=NAVY, backColor=PALE, borderPadding=9, spaceBefore=5, spaceAfter=12),
        "coverwhite": ParagraphStyle("CoverWhite", fontName="UIBold", fontSize=29, leading=36,
                                     textColor=colors.white, spaceAfter=16),
        "covereyebrow": ParagraphStyle("CoverEyebrow", fontName="UIBold", fontSize=11.2, leading=17,
                                       textColor=colors.HexColor("#87D8CE"), spaceAfter=20),
        "coversub": ParagraphStyle("CoverSub", fontName="UI", fontSize=12, leading=18,
                                   textColor=colors.HexColor("#DAE6F1"), spaceAfter=10),
        "coverinstitution": ParagraphStyle("CoverInstitution", fontName="UIBold", fontSize=12.5,
                                           leading=17.5, textColor=colors.white),
        "demolabel": ParagraphStyle("DemoLabel", fontName="UIBold", fontSize=8.5, leading=11,
                                    textColor=MUTED, spaceAfter=5),
        "demolink": ParagraphStyle("DemoLink", fontName="UIBold", fontSize=15, leading=20,
                                   textColor=TEAL),
        "demolinkcompact": ParagraphStyle("DemoLinkCompact", fontName="UIBold", fontSize=13.5,
                                          leading=18, textColor=TEAL),
    }
    return result


def inline(text):
    text = escape(str(text))
    text = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", lambda m: f'<link href="{m.group(2)}" color="#087F77">{m.group(1)}</link>', text)
    text = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", text)
    text = re.sub(r"`([^`]+)`", r'<font name="Code" size="8.3">\1</font>', text)
    # Noto Serif lacks several mathematical symbols; the embedded monospace
    # font supplies these glyphs so PDF equations do not silently lose them.
    for symbol in ("∈", "≥", "≤", "−", "→", "↔", "∑", "∩"):
        text = text.replace(symbol, f'<font name="Code">{symbol}</font>')
    return text


class ReportDoc(BaseDocTemplate):
    def afterFlowable(self, flowable):
        if isinstance(flowable, Paragraph) and hasattr(flowable, "bookmark_key"):
            key = flowable.bookmark_key
            self.canv.bookmarkPage(key)
            self.canv.addOutlineEntry(flowable.getPlainText(), key, level=0, closed=False)
            self.notify("TOCEntry", (0, flowable.getPlainText(), self.page, key))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--draft", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    register_fonts()
    st = styles()
    info = read_json("docs/project_info.json")
    logo_source = read_json("report/assets/tatu_logo_source.json")
    logo_path = OUT / "assets/tatu_official.png"
    if hashlib.sha256(logo_path.read_bytes()).hexdigest() != logo_source["sha256"]:
        raise RuntimeError("The official university logo must retain its original source bytes.")
    data = read_json("data/dataset_metadata.json")
    config = read_json("configs/experiment.json")
    architectures = read_json("artifacts/metrics/model_architectures.json")
    source_audit = read_json("research/sources.json")
    summary = read_json("artifacts/metrics/experiment_summary.json", required=not args.draft)
    selection = read_json("artifacts/metrics/model_selection.json", required=False)
    figure_selection = read_json("artifacts/metrics/figure_selection.json", required=False)
    prototype = read_json("artifacts/metrics/prototype_validation.json", required=False)
    visual_notes = read_json("report/error_analysis_notes.json", required=False) or {}
    records = {m["id"]: m for m in (summary or {}).get("models", [])}
    trained = {key: read_json(f"artifacts/metrics/{key}_training.json", required=False) for key in architectures}
    selected = summary.get("selected_model") if summary else None
    selected_record = records.get(selected, {})
    selected_name = selected_record.get("name", "B modeli yakunlangach tanlanadi")
    new_rows = read_csv("artifacts/metrics/new_predictions.csv")
    if not args.draft:
        if len(records) != 2 or len(new_rows) != 5:
            raise RuntimeError("Final report requires both completed models and exactly five reserved new predictions.")
        actual_hash = hashlib.sha256((ROOT / "data/manifest.csv").read_bytes()).hexdigest()
        if actual_hash != data["manifest_sha256"] or selection["manifest_sha256"] != actual_hash:
            raise RuntimeError("Frozen manifest changed; report must not mix different experiments.")
        expected = {"train": 245, "validation": 52, "test": 53, "new": 5}
        if any(summary["dataset"][key] != value for key, value in expected.items()):
            raise RuntimeError("Unexpected split counts in actual experiment summary.")

    def p(text, style="body", raw=False):
        return Paragraph(text if raw else inline(text), st[style])

    def sub(text):
        return p(text, "h2")

    def table(rows, widths, compact=False):
        converted = []
        for i, row in enumerate(rows):
            converted.append([p(str(cell), "tablehead" if i == 0 else "table") for cell in row])
        t = Table(converted, colWidths=[CONTENT * x for x in widths], repeatRows=1, hAlign="LEFT")
        t.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), NAVY),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, PALE]),
            ("LINEBELOW", (0, 0), (-1, 0), 0.7, TEAL),
            ("LINEBELOW", (0, 1), (-1, -1), 0.3, LINE),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("LEFTPADDING", (0, 0), (-1, -1), 6),
            ("RIGHTPADDING", (0, 0), (-1, -1), 6),
            ("TOPPADDING", (0, 0), (-1, -1), 5 if compact else 7),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 5 if compact else 7),
        ]))
        return t

    def callout(text):
        t = Table([[p(text, "small")]], colWidths=[CONTENT])
        t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), PALE),
                               ("LINEBEFORE", (0, 0), (0, -1), 3, TEAL),
                               ("LEFTPADDING", (0, 0), (-1, -1), 12),
                               ("RIGHTPADDING", (0, 0), (-1, -1), 12),
                               ("TOPPADDING", (0, 0), (-1, -1), 10),
                               ("BOTTOMPADDING", (0, 0), (-1, -1), 5)]))
        return t

    def demo_box(url, compact=False):
        label = "JONLI DEMO · VERCEL" if not compact else "AMALIY PROTOTIPNI OCHISH · VERCEL"
        content = [p(label, "demolabel"),
                   p(f"[{url}]({url})", "demolinkcompact" if compact else "demolink")]
        t = Table([[content]], colWidths=[CONTENT])
        t.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, -1), PALE),
            ("BOX", (0, 0), (-1, -1), 0.6, LINE),
            ("LINEBEFORE", (0, 0), (0, -1), 3, TEAL),
            ("LEFTPADDING", (0, 0), (-1, -1), 12),
            ("RIGHTPADDING", (0, 0), (-1, -1), 12),
            ("TOPPADDING", (0, 0), (-1, -1), 8 if compact else 11),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 8 if compact else 11),
        ]))
        t.spaceAfter = 10 if compact else 0
        return t

    def figure(relative, caption, max_height=460, max_width=CONTENT):
        path = ROOT / relative
        if not path.exists():
            if args.draft:
                return [callout("DRAFT: ushbu rasm haqiqiy o‘qitish/baholash yakunlangach qo‘shiladi. " + str(relative))]
            raise FileNotFoundError(path)
        with PILImage.open(path) as im:
            w, h = im.size
        scale = min(max_width / w, max_height / h)
        image = Image(str(path), width=w * scale, height=h * scale)
        image.hAlign = "CENTER"
        return [image, p(caption, "caption")]

    def metric(model_id, key, split="test"):
        return records.get(model_id, {}).get(split, {}).get(key)

    def val(key, field):
        return records.get(key, {}).get(field)

    story = []
    section_index = 0

    def section(title, bookmark=True):
        nonlocal section_index
        story.append(PageBreak())
        head = p(title, "h1")
        if bookmark:
            section_index += 1
            head.bookmark_key = f"section_{section_index}"
        story.append(head)

    def header(canvas, doc):
        canvas.saveState()
        canvas.setFillColor(TEAL)
        canvas.rect(MARGIN, HEIGHT - 30, 28, 3, fill=1, stroke=0)
        canvas.setFillColor(MUTED)
        canvas.setFont("UI", 7.2)
        canvas.drawString(MARGIN + 36, HEIGHT - 30, "KERN TASVIRLARI  /  DEEP LEARNING")
        canvas.setStrokeColor(LINE)
        canvas.line(MARGIN, 33, WIDTH - MARGIN, 33)
        canvas.setFont("UI", 7.4)
        canvas.drawString(MARGIN, 21, "4-topshiriq  ·  261-23  ·  11-variant")
        canvas.drawRightString(WIDTH - MARGIN, 21, str(doc.page))
        if args.draft:
            canvas.setFillColor(GOLD)
            canvas.drawRightString(WIDTH - MARGIN, HEIGHT - 30, "DRAFT — yakuniy natijalar kutilmoqda")
        canvas.restoreState()

    def cover_background(canvas, doc):
        canvas.saveState()
        canvas.setFillColor(NAVY)
        canvas.rect(0, 427, WIDTH, HEIGHT - 427, fill=1, stroke=0)
        canvas.setStrokeColor(colors.HexColor("#254C65"))
        canvas.setLineWidth(1)
        canvas.circle(WIDTH + 35, HEIGHT - 150, 155, fill=0, stroke=1)
        canvas.circle(WIDTH + 35, HEIGHT - 150, 195, fill=0, stroke=1)
        # Embed the original official PNG unchanged, with its square aspect ratio.
        canvas.setFillColor(colors.white)
        canvas.roundRect(MARGIN - 4, HEIGHT - 147, 90, 90, 6, fill=1, stroke=0)
        canvas.drawImage(str(logo_path), MARGIN, HEIGHT - 143, width=82, height=82,
                         mask="auto", preserveAspectRatio=True)
        institution = p("Muhammad al-Xorazmiy nomidagi<br/>Toshkent axborot texnologiyalari<br/>universiteti",
                        "coverinstitution", raw=True)
        institution.wrapOn(canvas, CONTENT - 105, 60)
        institution.drawOn(canvas, MARGIN + 105, HEIGHT - 124)
        canvas.setFillColor(colors.HexColor("#87D8CE"))
        canvas.setFont("UI", 8)
        canvas.drawString(MARGIN + 105, HEIGHT - 139, "tuit.uz · rasmiy universitet logotipi")
        canvas.linkURL(logo_source["source_page"],
                       (MARGIN + 105, HEIGHT - 142, MARGIN + 247, HEIGHT - 131),
                       relative=0, thickness=0)
        canvas.setFillColor(MUTED)
        canvas.setFont("UI", 8)
        canvas.drawString(MARGIN, 33, "14-dekabr 2026  ·  O‘quv-tadqiqot loyihasi")
        canvas.drawRightString(WIDTH - MARGIN, 33, "DRAFT" if args.draft else "HISOBOT")
        canvas.restoreState()

    filename = args.output or OUT / ("Kern_yoriqlari_11_variant_DRAFT.pdf" if args.draft else "Kern_yoriqlari_11_variant_hisobot.pdf")
    doc = ReportDoc(str(filename), pagesize=A4, leftMargin=MARGIN, rightMargin=MARGIN,
                    topMargin=55, bottomMargin=47,
                    title=info["title"], author=info["student"],
                    subject="Deep Learning · 4-topshiriq · 11-variant")
    frame = Frame(MARGIN, 47, CONTENT, HEIGHT - 102, id="body", leftPadding=0,
                  rightPadding=0, topPadding=0, bottomPadding=0)
    doc.addPageTemplates([PageTemplate(id="cover", frames=[frame], onPage=cover_background),
                          PageTemplate(id="body", frames=[frame], onPage=header)])

    # 1. Cover.
    story += [Spacer(1, 110), p("DEEP LEARNING  /  4-TOPSHIRIQ", "covereyebrow"),
              p("Kern tasvirida<br/>yoriqlarni<br/>segmentatsiya qilish", "coverwhite", raw=True),
              p("Ikki neyron tarmoqni bir xil ma’lumotlarda<br/>o‘qitish, baholash va amaliy prototip", "coversub", raw=True),
              Spacer(1, 24)]
    story.append(table([["LOYIHA REKVIZITLARI", ""],
                        ["Bajardi", info["student"]], ["Guruh", info["group"]],
                        ["Tekshirdi", info["reviewer"]], ["Fan", info["course"]],
                        ["Variant", str(info["variant"]) + " — binar segmentatsiya"]], [0.25, 0.75]))
    if info.get("demo_url"):
        story += [Spacer(1, 18), demo_box(info["demo_url"])]
    story += [Spacer(1, 14), p("355 ta haqiqiy kern tasviri va muallif maskalari. "
                              "245 / 52 / 53 asosiy bo‘linma hamda 5 ta oldindan ajratilgan yangi misol.", "small"),
              NextPageTemplate("body")]

    # 2. Contents and concise outcome.
    section("Hisobot tarkibi va asosiy natija", bookmark=False)
    if summary:
        story.append(callout(f"Tekshiruv bo‘linmasi asosida tanlangan model: **{selected_name}**. "
                             f"53 ta test tasvirida foreground micro Dice **{number(selected_record['test']['dice'])}**, "
                             f"IoU **{number(selected_record['test']['iou'])}**. Bu ko‘rsatkichlar faqat 256×256 "
                             "o‘lchamdagi belgilangan bo‘linma va 0.5 chegara uchun o‘lchangan. "
                             f"Yoriqsiz {selected_record['test']['empty_images']} tasvirning "
                             f"{selected_record['test']['empty_images_with_false_positive']} tasida kamida bir soxta musbat piksel bor; "
                             "bu natija yuqori aniqlikdagi tayyor geologik o‘lchov vositasi sifatida talqin qilinmaydi."))
    else:
        story.append(callout("DRAFT: ikkala modelning o‘qitilishi va yakuniy test baholashi tugamaguncha "
                             "ushbu hisobot natija ko‘rsatmaydi. Bo‘sh joylar o‘lchov o‘rnini bosmaydi."))
    story += [Spacer(1, 10), p("Ish ikki ixcham segmentatsiya tarmog‘ini bitta o‘zgarmas manifestda solishtiradi. "
                              "Asl maskalar rang ma’nosi bo‘yicha binarlashtirildi, aniqlangan qoplanadigan ko‘rinishlar "
                              "bir guruhda saqlandi va test natijalari model tanlovidan keyin hisoblandi. "
                              "Hisobotning kod, vazn, CSV va JSON dalillari loyiha fayllari bilan birga beriladi.", "small")]
    toc = TableOfContents()
    toc.levelStyles = [ParagraphStyle("TOCLevel", fontName="UI", fontSize=8.8, leading=12.4,
                                     textColor=INK, leftIndent=0, firstLineIndent=0, spaceBefore=2)]
    story.append(toc)
    story += [Spacer(1, 10), p("Asosiy cheklov: arxivda quduq/chuqurlik identifikatorlari yo‘q. "
                              "Natija yangi quduq, yangi hudud yoki fizik yoriq kengligi bo‘yicha mustaqil tasdiq hisoblanmaydi.", "caption")]

    # 3. Requirements.
    section("01  Masala va topshiriq talablari")
    story.append(p("Kirish — kern sirtining uch kanalli RGB tasviri. Chiqish — har bir piksel uchun yoriq ehtimoli va binar maska. "
                   "Maqsad sinfi ochiq hamda to‘ldirilgan yoriqlarni qamrab oladi; bo‘shliq, algal tuzilma va fon yoriq bo‘lmagan sinfga o‘tadi. "
                   "Bu tasvirni umumiy sinflashdan farq qiladi: model obyekt joylashuvini piksel darajasida ko‘rsatishi kerak."))
    story.append(table([["Topshiriq talabi", "Loyihadagi bajarilishi / dalil"],
        ["Ikki neyron tarmoq", "Compact U-Net va Residual Attention U-Net; src/corefracture/models.py"],
        ["Bir xil dataset va ajratish", "data/manifest.csv; ikkala model uchun 245 / 52 / 53, rezerv 5"],
        ["Train/validation/test", "70.00% / 14.86% / 15.14%; aniqlangan qoplanish guruhlari kesishmaydi"],
        ["Arxitektura va parametrlar", "Qatlam o‘lchamlari, diagrammalar va avtomatik sanalgan parametrlar"],
        ["O‘qitish va eng yaxshi vazn", "Adam, 32 epoch; checkpoint faqat validation micro Dice bo‘yicha"],
        ["Egri chiziqlar va ko‘rsatkichlar", "Haqiqiy CSV loglari; loss, Dice, IoU, precision, recall"],
        ["Kamida 5 test misoli", "Yoriqli yomon/o‘rta/yaxshi holatlar va 2 ta bo‘sh maskali holat"],
        ["Kamida 5 yangi misol", "Train/val/testdan oldindan chiqarilgan 5 guruh; alohida inferensiya"],
        ["Prototip va topshiruv", "Brauzerda ONNX inferensiya, CLI, notebook, kod, vaznlar, hisobot"]], [0.31, 0.69], True))
    story += [Spacer(1, 12), sub("Berilgan hujjatdagi aniqlashtirish"),
              p("Yuklangan 1796307816.docx hujjatida «2-jadvalda berilgan A va B modellarini» va "
                "«3-jadvaldagi metrikalar» iboralari bor, lekin tegishli jadval mazmunlari fayl tarkibida topilmadi. "
                "Shuning uchun arxitektura, o‘qitish giperparametrlari va metrikalar loyiha "
                "uchun tanlanib, configs/experiment.json da ochiq qayd etildi. Ular o‘qituvchi bergan jadval qiymatlari sifatida ko‘rsatilmaydi.", "small"),
              p("11-variant: Rustamjonov Davronbek Rustamjon o‘g‘li — kern tasvirida yoriqlarni segmentatsiya qilish. "
                "Hisobot muqovasi foydalanuvchi tasdiqlagan fan, guruh va tekshiruvchi ma’lumotlari asosida tuzildi.", "small")]

    # 4–5. Carefully selected literature from the separately saved review.
    review = (ROOT / "research/literature_review_uz.md").read_text()
    chunks = re.split(r"\n## ", review)[1:]
    def literature_chunk(chunk):
        lines = chunk.split("\n", 1)
        result = [sub(lines[0])]
        for paragraph in lines[1].strip().split("\n\n"):
            if paragraph.strip():
                result.append(p(paragraph.strip(), "small"))
        return result
    section("02  Adabiyotlar: bevosita kern tasvirlari")
    for chunk in chunks[:2]:
        story.extend(literature_chunk(chunk))
    section("03  Adabiyotlar: domen va model tanlovi")
    for chunk in chunks[2:4]:
        story.extend(literature_chunk(chunk))

    # 6. Data and RGB semantics.
    section("04  CHA355 va maskalarning ma’nosi")
    story.append(p("CHA355 arxivi maqola mualliflarining MFAPNet omboridan olindi. "
                   "Bu real optik kern skaner tasvirlari va asl ko‘p sinfli annotatsiyalarning 355 juftidir. "
                   "Mualliflarning annotatsiya jarayoni SAM yordamidan foydalanadi; loyiha maskalarni mustaqil geologik "
                   "ekspertizadan qayta o‘tkazganini da’vo qilmaydi. [S06](https://doi.org/10.3389/feart.2023.1331391)"))
    story.append(table([["Mahalliy audit", "Natija"], ["Rasm / asl maska juftlari", "355 / 355"],
        ["Yoriqli / yoriqsiz tasvir", "140 / 215"], ["Tasvir o‘lchami", "269 ta 1024×1024; 86 ta boshqa kvadrat o‘lcham"],
        ["Arxiv hajmi", "24 684 348 bayt"], ["Asl quduq va chuqurlik ID", "Relizda berilmagan"],
        ["Sun’iy ma’lumot", "Asosiy tajribada ishlatilmagan"]], [0.44, 0.56], True))
    story += [Spacer(1, 10), sub("Rang bo‘yicha binarlashtirish")]
    story.append(table([["Rang / RGB", "Asl belgi", "Binar qiymat"],
        ["Qizil (255, 0, 0)", "Ochiq yoriq", "1 → PNG 255"],
        ["Sariq (255, 255, 0)", "To‘ldirilgan yoriq", "1 → PNG 255"],
        ["Yashil / havorang", "To‘lmagan / to‘ldirilgan bo‘shliq", "0"],
        ["Binafsha / qora", "Algal tuzilma / fon", "0"]], [0.36, 0.43, 0.21], True))
    story += [Spacer(1, 9), callout("**Muhim audit topilmasi:** PNG palitra indeksi fayllar orasida bir xil emas. "
        "Masalan, ochiq yoriq 0003.png da indeks 2, 0090.png da indeks 3; to‘ldirilgan yoriq esa 0001.png da 3, "
        "0089.png da 4. Shuning uchun maska RGB ga dekodlanib, qizil va sariq ranglarning birlashmasi olinadi."),
        Spacer(1, 9), p("Arxiv SHA-256: " + data["archive_sha256"], "url"),
        p("Asl manba: [github.com/zyng886/MFAPNet](https://github.com/zyng886/MFAPNet). "
          "Har bir fayl hash qiymati data/cha355/audited_sources.csv da saqlangan.", "caption")]

    # 7. Preprocessing and five prepared images.
    section("05  Tayyorlangan tasvir–maska juftlari")
    story.append(p("RGB tasvir 256×256 ga bilinear, binar maska nearest-neighbor usuli bilan keltiriladi. "
                   "Kirish qiymatlari 255 ga bo‘linadi. O‘qitishda 90° ga karrali burish, gorizontal/vertikal akslantirish "
                   "va 0.85–1.15 yorqinlik o‘zgarishi bor; validation/testda augmentatsiya qo‘llanmaydi.", "small"))
    story.extend(figure("artifacts/figures/prepared_samples.png",
                        "1-rasm. O‘qitish qismidan uchta yoriqli va ikkita yoriqsiz misol. Oq piksellar — binar yoriq annotatsiyasi. "
                        "Ko‘rsatilgan holatlar shunchaki eng yaxshi bashoratlar emas, kirish va maqsad juftlaridir.", max_height=535))
    story.append(p("Qora maska tasvirning yaroqsizligini anglatmaydi: unda maqsad yoriq yo‘q, lekin bo‘shliq yoki algal "
                   "tekstura mavjud bo‘lishi mumkin. Bunday misollar soxta yoriq belgilanishini kamaytirish uchun o‘quv to‘plamida qoldirildi.", "caption"))

    # 8. Split audit.
    section("06  Guruhlar va ma’lumotlar ajratilishi")
    story.append(p("Arxivdagi ketma-ket fayl nomlari quduq identifikatori emas. Guruhlashdan oldin dekodlangan "
                   "piksel hashlar, pHash nomzodlari, SIFT mosliklari va RANSAC geometrik tekshiruvi qo‘llandi. "
                   "5 073 nomzod juft orasida 26 ta qoplanadigan yoki takror ko‘rinish jufti aniqlanib, 329 guruh hosil qilindi."))
    split_table = [["Bo‘linma", "Tasvir", "Guruh", "Yoriqli", "Yoriqsiz"]]
    for split, label in [("train", "Train"), ("val", "Validation"), ("test", "Test"), ("new", "Rezerv yangi")]:
        r = data["split_counts"][split]
        split_table.append([label, r["images"], r["groups"], r["positive_images"], r["images"] - r["positive_images"]])
    split_table.append(["Jami", 355, 329, 140, 215])
    story.append(table(split_table, [0.30, 0.16, 0.16, 0.19, 0.19]))
    story += [Spacer(1, 12), sub("O‘zgarmas tartib"),
        p("Avval 5 ta yoriqli yakka guruh yangi misollar uchun ajratildi: 0108, 0119, 0184, 0216, 0336. "
          "Qolgan 350 tasvir 245/52/53 ko‘rinishida bo‘lindi: 70.00% / 14.86% / 15.14%. Urug‘ — 20261214. "
          "Guruhlar saqlangan holda yoriqli tasvirlar ulushini yaqinlashtirish uchun 2 000 deterministik nomzod taqsimot ko‘rildi. "
          "Bu jarayon model bashorati yoki test metrikasiga qaramadi.", "small"),
        p("Aniqlangan 26 juftning 18 tasi train, 4 tasi validation, 4 tasi test qismiga tushdi. "
          "Dekodlangan piksel bo‘yicha aynan bir xil rasm topilmadi. Butun tasvir korrelyatsiyasining aylantirish/akslantirish "
          "variantlari bo‘yicha qo‘shimcha tekshiruv ham yangi takror qo‘shmadi.", "small"),
        callout("**Guruhlar chegarasi:** bu 329 guruh 329 mustaqil quduq degani emas. "
                "Usul qoplanmaydigan, ammo ayni kernga tegishli ko‘rinishlarni aniqlay olmasligi mumkin. "
                "Shuning uchun test natijasi quduqlararo mustaqil umumlashtirish isboti sifatida talqin qilinmaydi."),
        Spacer(1, 10), p("Maqolada 266/71/18 ajratish tasvirlangan, lekin relizda tegishli fayl ro‘yxatlari berilmagan. "
                         "Topshiriqdagi taxminiy 70/15/15 talabini bajaruvchi yuqoridagi yangi manifest ochiq hujjatlashtirildi.", "small"),
        p("Manifest SHA-256: " + data["manifest_sha256"], "url")]

    # 9–10. Exact model shapes and diagrams.
    for idx, key in enumerate(["model_a", "model_b"]):
        a = architectures[key]
        section(f"{7 + idx:02d}  Model {'A' if idx == 0 else 'B'}: {a['name']}")
        if idx == 0:
            story.append(p("Bazaviy model ikki 3×3 konvolyutsiya, BatchNorm va ReLU bloklari bilan ishlaydi. "
                           "Uchta max-pooling bosqichi kontekstni kengaytiradi; dekoderda bilinear kattalashtirish va "
                           "encoder xususiyatlarini kanal bo‘yicha birlashtirish fazoviy ma’lumotni qaytaradi. "
                           "Bu U-Net g‘oyasining ixcham moslashtirilgan varianti. [M01](https://arxiv.org/abs/1505.04597)", "small"))
        else:
            story.append(p("Ikkinchi model bir xil kanal ko‘lamlari va kirish/chiqishni saqlaydi. Konvolyutsiya bloklari "
                           "qoldiq ulanish bilan, skip ulanishlar esa attention darvozalari bilan boyitilgan. "
                           "Darvoza dekoder konteksti va encoder xususiyatidan og‘irlik chiqarib, skip xususiyatini ko‘paytiradi. "
                           "[M02](https://arxiv.org/abs/1804.03999), [M03](https://arxiv.org/abs/1512.03385)", "small"))
        story.extend(figure(f"artifacts/figures/{key}_architecture.png",
                            f"{2 + idx}-rasm. {a['name']} — haqiqiy models.py implementatsiyasidan qurilgan diagramma.", max_height=315))
        story.append(table([["Bosqich", "Tensor o‘lchami (B, C, H, W)"],
            ["RGB kirish → encoder 1", "(B, 3, 256, 256) → (B, 12, 256, 256)"],
            ["Encoder 2 / encoder 3", "(B, 24, 128, 128) / (B, 48, 64, 64)"],
            ["Bottleneck", "(B, 96, 32, 32)"],
            ["Dekoder 3 → 2 → 1", "48×64×64 → 24×128×128 → 12×256×256"],
            ["1×1 chiqish", "(B, 1, 256, 256), logits; inferensiyada sigmoid"],
            ["O‘qitiladigan parametr", integer(a["parameters"])]], [0.34, 0.66], True))
        if idx == 1:
            extra = 100 * (a["parameters"] / architectures["model_a"]["parameters"] - 1)
            story.append(p(f"B modeli A dan {extra:.2f}% ko‘proq parametrga ega. Bu qo‘shimcha murakkablikning foydasi "
                           "oldindan taxmin qilinmaydi; bir xil validation/test protokoli bilan o‘lchanadi. "
                           "Ikkala model ham tasodifiy boshlang‘ich vaznlardan o‘qitildi.", "caption"))
        else:
            story.append(p("B — batch o‘lchami. Model ImageNet yoki boshqa oldindan o‘qitilgan vaznlardan foydalanmaydi. "
                           "Original U-Net maqolasidagi arxitektura va e’lon qilingan aniqlik aynan takrorlandi deb da’vo qilinmaydi.", "caption"))

    # 11. Training settings and real implemented loss.
    section("09  O‘qitish protokoli va loss funksiyasi")
    story.append(table([["Parametr", "Ikkala model uchun qiymat"],
        ["Epoch / batch", f"{config['epochs']} / {config['batch_size']}"],
        ["Optimizator / learning rate", f"Adam / {config['learning_rate']}"],
        ["Weight decay / RNG seed", f"{config['weight_decay']} / {config['seed']}"],
        ["Kirish / chegaraviy qiymat", "RGB 256×256 / sigmoid ≥ 0.5"],
        ["Muhit", "CPU, PyTorch; 4 hisoblash oqimi; mixed precision ishlatilmagan"],
        ["Tanlov mezoni", "Validation foreground micro Dice; tenglikda validation loss"],
        ["Augmentatsiya", "90° burish, ikki akslantirish, yorqinlik 0.85–1.15"]], [0.40, 0.60], True))
    story += [Spacer(1, 10), sub("Amalda ishlatilgan formula"),
        p("p = sigmoid(z), y ∈ {0,1}; N — batchdagi tasvirlar, M — har bir tasvirdagi piksellar. "
          "w faqat train maskalaridan hisoblanadi.", "small"),
        p("w = min(N<sub>manfiy,train</sub> / N<sub>yoriq,train</sub>, 20)<br/>"
          "L<sub>BCE</sub> = −(1/NM) Σ<sub>n,i</sub> [w y<sub>ni</sub> log p<sub>ni</sub> + "
          "(1−y<sub>ni</sub>) log(1−p<sub>ni</sub>)]<br/>"
          "D<sub>soft,n</sub> = (2 Σ<sub>i</sub> p<sub>ni</sub>y<sub>ni</sub> + 1) / "
          "(Σ<sub>i</sub> p<sub>ni</sub> + Σ<sub>i</sub> y<sub>ni</sub> + 1)<br/>"
          "L = 0.5 L<sub>BCE</sub> + 0.5 [1 − (1/N) Σ<sub>n</sub> D<sub>soft,n</sub>]", "formula", raw=True)]
    train_record = trained.get("model_a")
    if train_record:
        px = train_record["train_pixel_statistics"]
        story.append(p(f"256×256 train maskalarida {integer(px['fracture_pixels'])} / {integer(px['pixels'])} piksel "
                       f"yoriqqa tegishli ({100*px['foreground_fraction']:.4f}%). Amaldagi w = "
                       f"{number(train_record['positive_weight'], 1)}. Og‘irlik sinflar nomutanosibligi uchun cheklangan; "
                       "validation yoki test piksel ulushi uni sozlashda ishlatilmagan.", "small"))
    story += [p("Soft Dice dagi +1 silliqlash faqat lossga tegishli. Yakuniy Dice/IoU metrikalari qattiq binar "
                "bashoratdan, alohida formula bilan hisoblanadi. Eng yaxshi checkpoint har epochdan keyingi validation "
                "natijasi asosida yoziladi; oxirgi epoch vazni avtomatik ravishda eng yaxshi deb olinmaydi.", "small"),
              p("Adam: [M04](https://arxiv.org/abs/1412.6980). Har epochda augmentatsiya urug‘i qayta belgilanadi va "
                "ma’lumot tartibi uchun alohida deterministik generator ishlatiladi. Eksperiment bir urug‘ bilan bajarilgan.", "caption")]

    # 12. Curves and actual logged interpretation.
    section("10  O‘qitish va validation dinamikasi")
    story.extend(figure("artifacts/figures/learning_curves.png",
                        "4-rasm. Saqlangan CSV loglaridan olingan haqiqiy train/validation loss hamda validation Dice/IoU. "
                        "Test bo‘linmasi ushbu egri chiziqlarga kiritilmagan.", max_height=360))
    curve_rows = [["Model", "Best epoch", "Best val Dice", "Oxirgi val Dice", "Train loss: avval → oxiri"]]
    for key in architectures:
        history = read_csv(f"artifacts/metrics/{key}_history.csv")
        tr = trained.get(key)
        if history and tr:
            first, last = history[0], history[-1]
            curve_rows.append(["A: Compact U-Net" if key == "model_a" else "B: Residual Attention",
                               tr["best_epoch"], number(tr["best_validation_dice"]), number(last["val_dice"]),
                               number(first["train_loss"]) + " → " + number(last["train_loss"])])
    if len(curve_rows) > 1:
        story += [table(curve_rows, [0.26, 0.12, 0.18, 0.18, 0.26], True), Spacer(1, 10)]
    story += [callout("**Talqin:** cheklangan 32 epoch va bitta urug‘ modelning global optimumga kelganini isbotlamaydi. "
                    "Egri chiziq tebranishi yoki oxirgi epochning pastroq qiymati validation bo‘yicha checkpoint tanlash "
                    "sababini ko‘rsatadi. Testga qarab epoch, threshold yoki model qayta sozlanmagan."),
              Spacer(1, 8), p("Train loss augmentatsiyalangan batchlarda, validation loss esa o‘zgartirilmagan tekshiruv "
                              "tasvirlarida hisoblangan. Shuning uchun ikkala egri chiziqning mutlaq farqi faqat yodlab olishning "
                              "o‘lchovi sifatida talqin qilinmaydi.", "caption")]

    # 13. Primary results, uncertainty and cost.
    section("11  Bir xil testdagi miqdoriy natijalar")
    story.append(p("Asosiy ko‘rsatkichlar 53 ta test tasviridagi TP, FP va FN ni yig‘ib, yoriq sinfi uchun micro "
                   "agregatsiyada hisoblanadi. Har tasvir 256×256; sigmoid chegarasi 0.5. Barcha qiymatlar "
                   "artifacts/metrics/experiment_summary.json dan olinadi.", "small"))
    results_table = [["Ko‘rsatkich", "Compact U-Net", "Residual Attention U-Net"]]
    for title, key in [("Validation Dice", "dice"), ("Test Dice", "dice"), ("Test IoU", "iou"),
                       ("Test precision", "precision"), ("Test recall", "recall"), ("Test pixel accuracy", "accuracy")]:
        split = "validation" if title.startswith("Validation") else "test"
        results_table.append([title, number(metric("model_a", key, split)), number(metric("model_b", key, split))])
    for title, key, digits in [("O‘qitish vaqti, s", "train_time_seconds", 1),
                               ("Inferensiya mediani, ms", "inference_ms", 2),
                               ("Inferensiya p95, ms", "inference_p95_ms", 2),
                               ("ONNX fayli, MB", "model_size_mb", 3),
                               ("PyTorch checkpoint, MB", "weights_size_mb", 3)]:
        results_table.append([title, number(val("model_a", key), digits), number(val("model_b", key), digits)])
    results_table.append(["O‘qitiladigan parametr", integer(architectures["model_a"]["parameters"]), integer(architectures["model_b"]["parameters"])])
    story.append(table(results_table, [0.42, 0.29, 0.29], True))
    if summary:
        background = 100 * summary["background_baseline"]["accuracy"]
        story += [Spacer(1, 9), callout(f"Hamma pikselni fon deb belgilashning o‘zi **{background:.2f}% pixel accuracy** "
                                       "beradi, lekin yoriq Dice/IoU/recall = 0. Shuning uchun yuqori umumiy aniqlik "
                                       "yoriqlar muvaffaqiyatli ajratilganini anglatmaydi."),
                  Spacer(1, 9), p(f"Model tanlovi: **{selected_name}**, faqat validation Dice asosida. "
                                 "O‘qitish vaqti epochlar, validation va checkpoint yozishni qamrab oladi, dastlabki "
                                 "dataset yuklashini qamramaydi. Latency — batch 1, 10 warmupdan keyingi 100 CPU forward "
                                 "o‘tish; preprocessing va postprocessing kiritilmagan. MB = 1 000 000 bayt.", "small")]
        story.append(p(f"B modelining recall qiymati {number(metric('model_b', 'recall'))}, "
                       f"precision qiymati {number(metric('model_b', 'precision'))}; A da ular mos ravishda "
                       f"{number(metric('model_a', 'recall'))} va {number(metric('model_a', 'precision'))}. "
                       "Bu tajribada B ko‘proq haqiqiy yoriq pikselini qamrab oldi, lekin ko‘proq soxta musbat chiqardi. "
                       "Yuqoriroq recallning o‘zi umumiy segmentatsiya sifati yuqoriligini bildirmaydi.", "small"))
    story.append(p("Dice = 2TP/(2TP+FP+FN); IoU = TP/(TP+FP+FN). Precision = TP/(TP+FP); "
                   "recall = TP/(TP+FN). Bu foreground ko‘rsatkichlari fon sinfi bilan o‘rtachalanmagan.", "caption"))

    # 14. Five actual test cases.
    section("12  Test natijalari: beshta turli holat")
    story.append(p("Vizual qatorlar tanlangan modelning yoriqli misollaridan eng past, median va eng yuqori Dice, "
                   "shuningdek yoriqsiz tasvirlarda eng ko‘p va eng kam soxta musbat piksel holatini ko‘rsatadi. "
                   "Bu tanlov faqat tushuntirish uchun; model yoki thresholdni o‘zgartirmaydi.", "small"))
    story.extend(figure("artifacts/figures/test_predictions.png",
                        "5-rasm. Chapdan: haqiqiy RGB kirish, asl binar maska, A modeli, B modeli bashorati. "
                        "Bir xil tasvirlar va bir xil 0.5 chegara ishlatilgan. Tasvir IDlari to‘liq CSV natijalari bilan bog‘lanadi.", max_height=565))

    # 15. Error analysis, confusion counts, conditional CIs.
    section("13  Xatolar va ishonchlilik chegaralari")
    if summary:
        details = read_csv(f"artifacts/metrics/{selected}_test_per_sample.csv")
        by_id = {r["id"]: r for r in details}
        chosen_ids = figure_selection["test_ids"]
        rows = [["ID / holat", "Dice", "TP", "FP", "FN"]]
        for name in chosen_ids:
            r = by_id[name]
            positive = int(r["tp"]) + int(r["fn"]) > 0
            rows.append([name + (" · yoriqli" if positive else " · yoriqsiz"), number(r["dice"]),
                         integer(r["tp"]), integer(r["fp"]), integer(r["fn"])])
        story.append(table(rows, [0.30, 0.15, 0.18, 0.18, 0.19], True))
        story.append(p(f"Jadval {selected_name} natijalarini ko‘rsatadi. FP — yoriq bo‘lmagan joyning yoriq deb "
                       "belgilanishi, FN — annotatsiyadagi yoriq pikselining o‘tkazib yuborilishi. Kichik obyektlarda "
                       "chegaraning bir necha pikselga siljishi ham Dice ga sezilarli ta’sir qilishi mumkin.", "caption"))
        secondary = [["Qo‘shimcha tekshiruv", "A", "B"]]
        for label, key in [("Faqat 20 yoriqli rasm: macro Dice", "positive_macro_dice"),
                            ("53 rasm: macro Dice", "macro_dice"),
                            ("33 bo‘sh rasmdan FP > 0 holatlar", "empty_images_with_false_positive")]:
            secondary.append([label, number(metric("model_a", key)) if "Dice" in label else integer(metric("model_a", key)),
                              number(metric("model_b", key)) if "Dice" in label else integer(metric("model_b", key))])
        for label, key in [("Guruh bootstrap 95% Dice", "dice"), ("Guruh bootstrap 95% IoU", "iou")]:
            bounds = []
            for m in ["model_a", "model_b"]:
                lo, hi = records[m]["test"]["group_bootstrap_95pct"][key]
                bounds.append(f"{lo:.3f}–{hi:.3f}")
            secondary.append([label, *bounds])
        story.append(table(secondary, [0.54, 0.23, 0.23], True))
        story += [Spacer(1, 10), p("Bo‘sh haqiqiy va bo‘sh bashorat maskasi uchun per-image Dice/IoU = 1. "
                                   "Shu sababli yoriqsiz tasvirlar ko‘p bo‘lgan korpusda macro ko‘rsatkichni alohida ko‘rish kerak. "
                                   "Faqat yoriqli tasvirlar bo‘yicha macro natija va bo‘sh maskalarda FP soni bu farqni ochadi.", "small")]
        for note in visual_notes.get("observations", []):
            story.append(p(note, "small"))
    else:
        story.append(callout("DRAFT: xatolar jadvali va intervallar faqat haqiqiy test natijalaridan keyin to‘ldiriladi."))
    story += [p("Bootstrap 1 000 marta aniqlangan ko‘rinish guruhlarini qayta tanlaydi. Bu interval ayni test korpusi "
                "uchun tavsifiy baho; yetishmayotgan quduq identifikatorlarini tiklamaydi. Ikkita intervalning ustma-ust "
                "kelishi yoki farqi bitta urug‘li tajribada universal ustunlik testi o‘rnini bosmaydi.", "small"),
              callout("Xatolarni kamaytirishning keyingi tekshiriladigan yo‘llari: yuqori o‘lchamdagi bo‘laklar, "
                      "yangi quduqlardan mustaqil test, annotatsiyalarni geolog ko‘rigi va bir necha urug‘li qayta tajriba. "
                      "Ular ushbu ishda o‘lchab bajarilgan natijalar sifatida ko‘rsatilmaydi.")]

    # 16. New reserved images and actual inference.
    section("14  Oldindan ajratilgan beshta yangi misol")
    story.append(p("0108, 0119, 0184, 0216 va 0336 tasvirlari o‘qitish, validation va testga kirmaydi. "
                   "Ular oldindan rezerv qilingan beshta yoriqli guruh bo‘lib, modelning amaliy chiqishini ko‘rsatadi. "
                   "Bular ayni korpusdan; mustaqil tashqi quduq ma’lumotlari sifatida talqin qilinmaydi.", "small"))
    story.extend(figure("artifacts/figures/new_predictions.png",
                        "6-rasm. Besh rezerv misolda kirish, haqiqiy maska va ikki model chiqishi. "
                        "Ularning natijalari model tanlashda yoki threshold sozlashda ishlatilmagan.", max_height=480))
    if new_rows:
        rows = [["ID", "A: Dice", "B: Dice", "A: maska, %", "B: maska, %"]]
        for r in new_rows:
            rows.append([r["id"], number(r.get("model_a_dice")), number(r.get("model_b_dice")),
                         number(100 * float(r["model_a_fracture_fraction"]), 2),
                         number(100 * float(r["model_b_fracture_fraction"]), 2)])
        new_table = table(rows, [0.16, 0.21, 0.21, 0.21, 0.21], True)
        new_table.setStyle(TableStyle([("TOPPADDING", (0, 0), (-1, -1), 2),
                                       ("BOTTOMPADDING", (0, 0), (-1, -1), 2)]))
        story.append(new_table)
    story.append(p("Maska foizi — bashorat qilingan piksel maydoni, fizik kenglik yoki porozlik emas. "
                   "Bu beshta oldindan tanlangan yoriqli misolning Dice qiymatlari tashqi populyatsiya aniqligi bahosi emas.", "caption"))

    # 17. Prototype.
    section("15  Amaliy prototip: fayldan maskagacha")
    demo_url = info.get("demo_url")
    github_url = info.get("github_url")
    if demo_url:
        story.append(demo_box(demo_url, compact=True))
    else:
        story.append(p("Jonli namoyish manzili docs/project_info.json orqali yakuniy yig‘ishda kiritiladi. "
                       "Mahalliy ishga tushirish web/README.md da berilgan.", "small"))
    story.append(table([["Qadam", "Foydalanuvchi amali va dastur natijasi"],
        ["1. Kirish", "Rasm yuklash yoki manbasi ko‘rsatilgan maqola illyustratsiyasini tanlash"],
        ["2. Model", "A/B variantini tanlash; ONNX modeli brauzer xotirasiga yuklanadi"],
        ["3. Hisoblash", "RGB /255, 256×256 kirish → logits → sigmoid ehtimol xaritasi"],
        ["4. Natija", "Chegara 256×256 da qo‘llanadi; binar maska asl o‘lchamga nearest-neighbor bilan qaytariladi"],
        ["5. Eksport", "Binar maskani PNG formatida yuklab olish"]], [0.19, 0.81], True))
    screenshot = next((ROOT / name for name in ("report/demo_screenshot.jpg", "report/demo_screenshot.png")
                       if (ROOT / name).exists()), None)
    if screenshot is not None:
        story.extend(figure(str(screenshot.relative_to(ROOT)),
                            "7-rasm. Jonli saytdagi haqiqiy A/B taqqoslash sinovi. Yuklangan namuna — Lai va hammualliflar "
                            "(2024), 6-rasm panelidan olingan CC BY 4.0 illyustratsiya [S06](https://doi.org/10.3389/feart.2023.1331391). "
                            "Bu tashqi test emas; ekrandagi bir martalik vaqt statistik latency o‘lchovini almashtirmaydi.", max_height=260))
    story += [sub("Tekshiruv va chegaralar"),
        p("Model xatosi yuz bersa, foydalanuvchiga tayyor maska o‘rniga xato holati ko‘rsatilishi kerak. "
          "Hisobotdagi ko‘rsatkichlar har doim 0.5 chegara uchun; foydalanuvchi slayderni o‘zgartirsa, "
          "shu o‘zgarish bilan boshqa benchmark qiymati avtomatik isbotlangan bo‘lmaydi. Hisoblash brauzerda bajariladi; "
          "foydalanuvchi tasvirini inferensiya serveriga yuborish talab qilinmaydi.", "small")]
    if prototype:
        story.append(p("Topshiriqdagi oddiy Python prototipi scripts/predict.py orqali ham bajarilgan. "
                       "Beshta rezerv tasvir uchun alohida CLI jarayonlarining bajarilish dalili "
                       "artifacts/metrics/prototype_validation.json da saqlangan: haqiqiy chiqish fayli, o‘lcham, "
                       "binar qiymatlar va checkpoint hash tekshiriladi.", "small"))
    if summary:
        parity = read_json("artifacts/metrics/onnx_parity.json")
        maxima = [max(c["max_abs_logit_difference"] for c in parity[k]["checks"]) for k in ["model_a", "model_b"]]
        story.append(p(f"PyTorch ↔ ONNX tekshiruvi har model uchun 5 ta validation tasvirida o‘tkazildi. "
                       f"Maksimal logits farqi A: {maxima[0]:.2e}, B: {maxima[1]:.2e}; "
                       "tolerans atol=rtol=1e−4. Bu raqamlar brauzer tezligi emas, eksport sonli mosligi tekshiruvidir.", "caption"))

    # 18. Reproducibility, useful paths and model limits.
    section("16  Qayta bajarish va topshiriladigan fayllar")
    commands = "\n".join([
        "python -m pip install -r requirements.txt",
        "python -m pip install -r report/requirements-report.txt",
        "python scripts/download_data.py",
        "python scripts/download_data.py --verify-only",
        "python scripts/train.py --model both",
        "python scripts/evaluate.py",
        "python report/build_report.py",
    ])
    story.append(Preformatted(commands, st["command"]))
    story.append(p("RAR ochish uchun libarchive-c va tizim libarchive kutubxonasi kerak. Yuklovchi skript asl arxiv "
                   "hashini va har bir rasm/maska faylini tekshiradi; guruhlashni boshidan taxminan yaratmaydi, muzlatilgan "
                   "manifestni saqlaydi. Auditni alohida qayta bajarish uchun requirements-audit.txt va research skriptlari bor.", "small"))
    story.append(table([["Artefakt", "Nima uchun kerak"],
        ["src/corefracture/ + scripts/", "Model, dataset, loss, trening, baholash, inferensiya va yuklash kodi"],
        ["notebooks/11_Kern_yoriqlari_segmentatsiyasi.ipynb", "Bosqichma-bosqich ishga tushirish va natijalarni ko‘rish"],
        ["artifacts/models/*.pt, *.onnx", "Eng yaxshi haqiqiy vaznlar va brauzer formati"],
        ["artifacts/metrics/*.csv, *.json", "Epoch loglari, test natijalari, tanlov va hash dalillari"],
        ["data/manifest.csv + metadata", "Bo‘linmalar va ma’lumotlar kelib chiqishi"],
        ["web/", "Interfeys, brauzer inferensiyasi va joylashtirish sozlamalari"],
        ["research/ + docs/MODEL_CARD.md", "Adabiyotlar, audit, litsenziya va foydalanish chegaralari"]], [0.45, 0.55], True))
    story += [Spacer(1, 10), sub("Haqiqiy tajriba muhiti")]
    env = (summary or {}).get("environment") or (trained.get("model_a") or {}).get("environment", {})
    if env:
        versions = env.get("versions", {})
        story.append(p(f"{env.get('cpu', '')}; Python {env.get('python', '')}; PyTorch {versions.get('torch', '')}; "
                       f"NumPy {versions.get('numpy', '')}; ONNX Runtime {versions.get('onnxruntime', '')}. "
                       "Aniq platforma va barcha qayd etilgan versiyalar model_a_training.json / model_b_training.json da bor.", "small"))
    if github_url:
        story.append(p(f"Kod ombori: [{github_url}]({github_url})", "small"))
    story.append(callout("Asl CHA355 arxivida alohida litsenziya topilmagan; ommaviy ombor xom datasetni "
                        "qayta tarqatmaydi. Ushbu o‘quv hisobotidagi namunalar manbaga havola bilan beriladi. "
                        "Ommaviy demo esa maqolaning CC BY 4.0 illyustratsiya panellaridan foydalanadi. "
                        "Kodning MIT litsenziyasi ma’lumotlarga egalik huquqini o‘tkazmaydi."))

    # 19–20. Every supplied source plus four methodology references.
    all_sources = source_audit["sources"]
    short_authors = {
        "S01": "Li va hammualliflar", "S02": "Yang va hammualliflar", "S03": "Alzubaidi va hammualliflar",
        "S04": "Ozturk va Saricam", "S05": "Ozturk va Saricam", "S06": "Lai va hammualliflar",
        "S07": "Tabrizipour va hammualliflar", "S08": "Yaqoob va hammualliflar", "S10": "Imdad va hammualliflar",
        "S11": "Я. Г. Аухатов", "S13": "VISOR", "S15": "TV BRICS", "S16": "Zou va hammualliflar",
        "M01": "Ronneberger, Fischer, Brox", "M02": "Oktay va hammualliflar", "M03": "He va hammualliflar",
        "M04": "Kingma va Ba",
    }
    for part in range(2):
        section(f"{17 + part:02d}  Manbalar va havolalar auditi — {part+1}")
        for source in all_sources[part * 10:(part + 1) * 10]:
            key = source["id"]
            title = source.get("title_english") or source.get("title_translation") or source.get("title") or source.get("supplied_query") or "Mazmuni tasdiqlanmagan havola"
            year = source.get("year") or ("qidiruv, maqola emas" if key == "S12" else "yil tasdiqlanmagan")
            author = short_authors.get(key, source.get("kind", "Manba"))
            head = f"[{key}] {author} ({year}). {title}"
            note = source.get("note") or source.get("relevance", "")
            url = source.get("url") or "Qidiruv iborasi; bibliografik URL yo‘q."
            block = [p("<b>" + escape(head) + "</b>", "source", raw=True), p(note, "source")]
            if source.get("url"):
                block.append(p(f'<link href="{escape(url)}" color="#087F77">{escape(url)}</link>', "url", raw=True))
            else:
                block.append(p(url, "url"))
            story.append(KeepTogether(block))
        if part == 1:
            story.append(p("Tekshiruv: 14-dekabr 2026. Kirishdagi texnik xato havola mavjud emasligini isbotlamaydi. "
                           "To‘liq mualliflar, DOI, ko‘rilgan matn darajasi va fayl dalillari research/sources.json da saqlangan. "
                           "ResearchGate va takroriy VISOR havolalari alohida ilmiy ish sifatida sanalmagan.", "caption"))

    # 21–22. Complete source of both model architectures, without truncation.
    code_lines = (ROOT / "src/corefracture/models.py").read_text().splitlines()
    cut = (len(code_lines) + 1) // 2
    for part, lines in enumerate([code_lines[:cut], code_lines[cut:]]):
        section(f"{19 + part:02d}  Ilova: ikki modelning to‘liq kodi — {part + 1}")
        if part == 0:
            story.append(p("Quyida src/corefracture/models.py to‘liq keltirilgan. Model A oddiy DoubleConv, "
                           "Model B ResidualBlock va AttentionGate bilan shu umumiy encoder–decoder tuzilmasini ishlatadi. "
                           "O‘qitish, loss va metrikalar alohida fayllarda to‘liq berilgan.", "caption"))
        numbered = "\n".join(f"{i + 1 + (cut if part else 0):03d}  {line}" for i, line in enumerate(lines))
        story.append(Preformatted(numbered, st["code"]))
        if part == 1:
            story.append(p("Parametrlar soni qo‘lda taxmin qilinmagan: parameter_count(model) barcha "
                           "requires_grad parametrlarining numel qiymatini yig‘adi. Kod va natijalarning mosligi "
                           "manifest hamda checkpoint hash yozuvlari bilan tekshiriladi.", "caption"))

    doc.multiBuild(story)
    if not args.draft:
        write_model_card(info, data, summary, records, selected_name, config, prototype)
    print(filename)


def write_model_card(info, data, summary, records, selected_name, config, prototype):
    selected = summary["selected_model"]
    r = records[selected]
    rows = []
    for key in ["model_a", "model_b"]:
        m = records[key]
        rows.append(f"| {m['name']} | {m['parameters']:,} | {m['validation']['dice']:.4f} | "
                    f"{m['test']['dice']:.4f} | {m['test']['iou']:.4f} | {m['test']['precision']:.4f} | "
                    f"{m['test']['recall']:.4f} | {m['inference_ms']:.2f} |")
    text = f"""# Model kartasi — kern yoriqlarini segmentatsiya qilish

## Identifikatsiya

Deep Learning, 4-topshiriq, 11-variant. Bajardi: {info['student']}, {info['group']} guruhi. Tekshirdi: {info['reviewer']}.

Ikki model: Compact U-Net va Residual Attention U-Net. U-Net, residual blok va attention darvozasi g‘oyalarining ixcham moslashtirilgan implementatsiyasi; MFAPNet yoki original maqolalarning aynan nusxasi emas. Ikkala model tasodifiy vaznlardan o‘qitilgan; pretrained vazn yo‘q.

## Vazifa va ma’lumotlar

RGB optik kern skaner tasvirida ochiq va to‘ldirilgan yoriq piksellarining birlashmasini ajratish. Chiqish binar maska. Bo‘shliq, algal tuzilma va fon musbat sinf emas.

CLI va veb chiqishida ehtimol xaritasiga chegara 256×256 o‘lchamda qo‘llanadi, so‘ng binar maska asl tasvir o‘lchamiga nearest-neighbor bilan qaytariladi. Test metrikalari 256×256 da hisoblanadi.

CHA355, 355 real tasvir/asl annotatsiya jufti. Manba: [Lai va hammualliflar, 2024](https://doi.org/10.3389/feart.2023.1331391), [muallif relizi](https://github.com/zyng886/MFAPNet). Qizil RGB(255,0,0) + sariq RGB(255,255,0) → musbat; PNG indekslariga tayanilmaydi.

Train 245 / validation 52 / test 53 / rezerv yangi 5. Aniqlangan 26 qoplanish jufti 329 ko‘rinish guruhiga birlashtirilgan. Quduq va chuqurlik identifikatorlari yo‘q; bu quduqlararo mustaqil ajratish deb da’vo qilinmaydi. Rezervdagi 5 tasvir ayni korpusdan oldindan ajratilgan yoriqli misollar; tashqi validatsiya emas.

## O‘qitish va tanlash

Kirish 256×256 RGB /255; tasvir bilinear, maska nearest-neighbor usulida o‘lchamlanadi. Adam learning rate 0.001, weight decay 1e-5, batch 8, 32 epoch, seed 20261214; CPU 4 oqim. Loss: 0.5 weighted BCE + 0.5 soft Dice; musbat sinf og‘irligi faqat train maskalaridan, yuqori chegara 20. Geometrik augmentatsiya tasvir va maskaga birga, yorqinlik o‘zgarishi faqat tasvirga qo‘llanadi.

Tanlangan model: **{selected_name}**. Qaror validation micro Dice asosida testni hisoblashdan oldin muzlatilgan. Sigmoid chegarasi 0.5; eng yaxshi epochlar har modelning training JSON faylida saqlangan.

## Haqiqiy test natijalari

53 ta tasvir; 256×256 o‘lcham; chegara 0.5; yoriq sinfi uchun micro agregatsiya.

| Model | Parametr | Val Dice | Test Dice | Test IoU | Precision | Recall | CPU median, ms |
|---|---:|---:|---:|---:|---:|---:|---:|
{chr(10).join(rows)}

CPU vaqti — batch 1, 10 warmup va 100 forward o‘tish; preprocessing/postprocessing kiritilmagan. U foydalanuvchi brauzeri tezligini kafolatlamaydi. To‘liq o‘qitish vaqti, fayl hajmi, intervallar, har bir test tasviri natijasi va ONNX moslik dalillari artifacts/metrics ichida. Hammasini fon deyish accuracy = {100*summary['background_baseline']['accuracy']:.2f}%, lekin yoriq Dice/IoU/recall = 0; pixel accuracy alohida sifat mezoni emas.

**Asosiy xato:** 33 ta yoriqsiz test tasvirining {records['model_a']['test']['empty_images_with_false_positive']} tasida A, {records['model_b']['test']['empty_images_with_false_positive']} tasida B kamida bir soxta musbat piksel chiqargan. A precision = {records['model_a']['test']['precision']:.4f}; B precision = {records['model_b']['test']['precision']:.4f}. Shuning uchun yuqori pixel accuracy ni yuqori yoriq aniqligi deb ko‘rsatish mumkin emas. Bu haqiqiy o‘lchangan, ammo sifati cheklangan o‘quv prototipi; yangi ma’lumotlarda tekshiruv va yaxshilash talab etiladi.

## Qo‘llanish chegaralari

- O‘quv tadqiqoti va pikselli segmentatsiya prototipi; geotexnik xavfsizlik, mustahkamlik, o‘tkazuvchanlik yoki millimetrdagi kenglikni tasdiqlamaydi.
- Bir urug‘ va cheklangan epoch byudjeti universal arxitektura ustunligi yoki konvergensiya isboti emas.
- Quduq identifikatorlari yetishmaydi; qoplanmaydigan bir kern ko‘rinishlari turli guruhlarda qolishi mumkin.
- Bootstrap intervallari aniqlangan ko‘rinish guruhlariga shartlangan; yangi quduq uchun kafolat emas.
- Ingichka yoriqlar 256×256 ga kichraytirishda o‘zgarishi mumkin. Maskalar mustaqil qayta ekspertiza qilinmagan.
- Rasm domeni/litologiya/yoritish o‘zgarsa xato ortishi mumkin. CT, karotaj yoki oddiy qoya fotosuratlarida bu tajriba bilan sifat isbotlanmagan.
- Ommaviy galereyadagi 6-rasm panellari nashr illyustratsiyalari; train to‘plamiga kirishi noma’lum, benchmark yoki rezerv yangi misollar emas.

## Litsenziya va takrorlash

Maqola CC BY 4.0; alohida CHA355 ombori/arxiv litsenziyasi topilmadi. Xom dataset ommaviy GitHub/demo orqali qayta tarqatilmaydi; scripts/download_data.py uni muallif URL manbasidan oladi. Kodning MIT litsenziyasi datasetga tatbiq etilmaydi. Ommaviy demo uchun maqoladagi CC BY panellari manba va qirqib olish o‘zgarishi bilan ko‘rsatilgan.

Manifest SHA-256: `{data['manifest_sha256']}`.
Arxiv SHA-256: `{data['archive_sha256']}`.

`python scripts/download_data.py --verify-only`; `python scripts/train.py --model both`; `python scripts/evaluate.py`; `python report/build_report.py`.

Manbalar: [U-Net](https://arxiv.org/abs/1505.04597), [Attention U-Net](https://arxiv.org/abs/1804.03999), [ResNet](https://arxiv.org/abs/1512.03385), [Adam](https://arxiv.org/abs/1412.6980). Barcha berilgan URLlar auditi: research/sources.json.
"""
    (ROOT / "docs/MODEL_CARD.md").write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
