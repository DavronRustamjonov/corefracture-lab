#!/usr/bin/env python3
"""Create an explanatory, rerunnable notebook without fabricating cell output."""
from pathlib import Path
import re
import json
import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]


def main():
    md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
    notebook = nbf.v4.new_notebook(cells=[
        md("""#11-variant · Kern tasvirida yoriqlarni segmentatsiya qilish

**Talaba:** Rustamjonov Davronbek Rustamjon o‘g‘li  
**Natija:** haqiqiy kern tasviridagi ochiq va to‘ldirilgan yoriq piksellaridan binar niqob hosil qilish.  
**Muhit:** Python / PyTorch; A — Compact U-Net, B — Residual Attention U-Net.

Hisoblash jarayoni `scripts/train.py` va `scripts/evaluate.py` bilan bajariladi.
Ushbu notebook shu jarayonni tushuntiradi va qayta bajarish imkonini beradi.
Tayyor tajribaning haqiqiy jurnallari, vaznlari va natijalari `artifacts/` ichida.
Notebook kataklari uchun soxta bajarilish natijalari kiritilmagan.

Fan va guruh nomi foydalanuvchi tomonidan berilmagan. Topshiriqdagi 2–3-jadvallar
ushbu nusxada mavjud emas; arxitektura, boshlang‘ich parametr va metrikalar
loyiha uchun tanlangan, o‘qituvchi bergan qiymatlar deb ko‘rsatilmaydi.
"""),
        md("""##1. Muhit va loyiha papkasi

Avval butun repozitoriyni yuklab oling. Linux’da RAR uchun tizim `libarchive`
kutubxonasi kerak. Windows’da arxivni 7-Zip bilan `data/cha355/` ga ochib,
keyin tayyorlash skriptini ishga tushirish ham mumkin.
"""),
        code("""from pathlib import Path
import json, sys, subprocess, os, csv
ROOT = Path.cwd()
if not (ROOT / 'configs/experiment.json').exists():
    ROOT = ROOT.parent
assert (ROOT / 'configs/experiment.json').exists(), 'Notebookni loyiha ichida oching.'
os.chdir(ROOT)
print(ROOT)
"""),
        code("""# Birinchi ishga tushirishda kerakli paketlarni o‘rnating.
subprocess.run([sys.executable, '-m', 'pip', 'install', '-r', 'requirements.txt'], check=True)
"""),
        md("""##2. Dataset va manba

CHA355 — MFAPNet maqolasi mualliflari e’lon qilgan 355 ta haqiqiy kern tasviri
va ko‘p sinfli niqob. Bizning binar vazifamizda **qizil ochiq yoriq** hamda
**sariq to‘ldirilgan yoriq** birlashtiriladi. Kovaklar, suv o‘tlari va fon 0.

PNG palitrasidagi sonli indekslar fayllar orasida bir xil emas. Shuning uchun
niqob avval RGB ga o‘tkazilib, ranglar bo‘yicha ajratiladi.

Manba: [Lai va boshq., Frontiers](https://doi.org/10.3389/feart.2023.1331391),
[muallif repozitoriysi](https://github.com/zyng886/MFAPNet).
Dataset uchun alohida litsenziya ko‘rsatilmagan; original tasvirlar ushbu loyiha
bilan qayta tarqatilmaydi. Skript ularni to‘g‘ridan-to‘g‘ri muallifdan oladi.
"""),
        code("""subprocess.run([sys.executable, 'scripts/download_data.py'], check=True)
metadata = json.loads(Path('data/dataset_metadata.json').read_text())
print(json.dumps(metadata['split_counts'], indent=2))
"""),
        md("""##3. Ajratish va sizib kirishni cheklash

350 ta asosiy rasm 245/52/53 nisbatda train/validation/test guruhlariga ajratilgan;
yana 5 rasm oldindan yangi misollar uchun saqlangan. Aniqlangan ustma-ust
ko‘rinishlar bitta guruhda qoladi. Biroq asl quduq va chuqurlik identifikatorlari
berilmagani sababli boshqa quduqlarga umumlashtirish isbotlanmagan.

RGB qiymatlar 255 ga bo‘linadi; ma’lumotdan normalizatsiya statistikasi
hisoblanmaydi. Burish, akslantirish va yorqinlik augmentatsiyasi faqat train’da.
Niqob o‘lchami nearest-neighbor usulida o‘zgartiriladi.
"""),
        code("""sys.path.insert(0, str(ROOT / 'src'))
from corefracture.data import read_manifest, summarize_manifest, FractureDataset
rows = read_manifest(ROOT / 'data/manifest.csv', ROOT)
print(json.dumps({k: {'samples': v['samples'], 'groups': len(v['groups'])}
                  for k, v in summarize_manifest(rows).items()}, indent=2))
"""),
        code("""import matplotlib.pyplot as plt
cfg = json.loads(Path('configs/experiment.json').read_text())
train_rows = [r for r in rows if r['split'] == 'train' and int(r['positive_pixels']) > 0][:3]
train_rows += [r for r in rows if r['split'] == 'train' and int(r['positive_pixels']) == 0][:2]
examples = FractureDataset(train_rows, ROOT, cfg['image_size'])
fig, axes = plt.subplots(5, 2, figsize=(8, 16))
for i in range(5):
    x, y, name = examples[i]
    axes[i, 0].imshow(x.permute(1, 2, 0)); axes[i, 0].set_title(name)
    axes[i, 1].imshow(y[0], cmap='gray', vmin=0, vmax=1)
for ax in axes.flat: ax.axis('off')
plt.tight_layout()
"""),
        md("""##4. Ikki model va bir xil tajriba sharoiti

Ikkala model 3×256×256 kirishdan 1×256×256 logit xaritasini hosil qiladi.
Sigmoid natijasi 0.5 chegarada binar niqobga aylanadi. A oddiy U-Net bloklarini,
B qoldiq ulanishlar va attention bilan boshqariladigan skip ulanishlarini ishlatadi.
Ikkalasi ham tayyor vaznlarsiz o‘qitiladi.

Loss: `0.5 × weighted BCEWithLogits + 0.5 × soft Dice loss`.
Musbat vazn faqat train piksellaridan olinadi va 20 bilan cheklanadi.
Adam, learning rate 0.001, batch 8, 32 epoch. Eng yaxshi checkpoint validation
**micro Dice** asosida saqlanadi. Test checkpoint tanlashga ishlatilmaydi.
"""),
        code("""from corefracture.models import build_model, parameter_count, MODEL_NAMES
for model_id, name in MODEL_NAMES.items():
    model = build_model(model_id, cfg['base_channels'])
    print(model_id, name, 'parameters=', parameter_count(model))
print(json.dumps(cfg, indent=2, ensure_ascii=False))
"""),
        code("""# Bu katak ikkala modelni boshidan o‘qitadi va mavjud vaznlarni almashtiradi.
# Tayyor natijalarni ko‘rish uchun uni o‘tkazib, 6-bo‘limga o‘tish mumkin.
subprocess.run([sys.executable, '-u', 'scripts/train.py', '--model', 'both'], check=True)
"""),
        md("""##5. Tanlash, test va ONNX tekshiruvi

Baholash skripti avval validation asosidagi model tanlovini faylga yozadi.
Shundan keyin ikkala model bir xil 53 test rasmida tekshiriladi. Dice, IoU,
precision, recall, parametrlar soni, model hajmi, o‘qitish va inference vaqti
saqlanadi. ONNX chiqarilgach, 5 validation rasmida PyTorch bilan sonli moslik
tekshiriladi. Bu jarayon test asosida parametr tanlamaydi.
"""),
        code("""subprocess.run([sys.executable, '-u', 'scripts/evaluate.py'], check=True)
subprocess.run([sys.executable, '-m', 'unittest', 'discover', '-s', 'tests', '-v'], check=True)
"""),
        md("##6. Saqlangan haqiqiy natijalar"),
        code("""from IPython.display import display, Markdown, Image as DisplayImage
summary = json.loads(Path('artifacts/metrics/experiment_summary.json').read_text())
table = '| Model | Val Dice | Test Dice | Test IoU | Precision | Recall |\\n'
table += '|---|---:|---:|---:|---:|---:|\\n'
for r in summary['models']:
    t = r['test']
    table += f\"| {r['name']} | {r['validation']['dice']:.4f} | {t['dice']:.4f} | {t['iou']:.4f} | {t['precision']:.4f} | {t['recall']:.4f} |\\n\"
display(Markdown(table))
print('Validation asosida tanlangan:', summary['selected_model'])
display(DisplayImage(filename='artifacts/figures/learning_curves.png'))
display(DisplayImage(filename='artifacts/figures/test_predictions.png'))
"""),
        md("""##7. Yangi tasvirda qayta yuklash va bashorat

Quyidagi misol oldindan saqlangan 5 yangi rasmdan birini oladi. Ular shu
e’lon qilingan korpusdan ajratilgan; tashqi yangi quduq validatsiyasi deb talqin
qilinmaydi. O‘zingizdagi rasmdan foydalanish uchun `image_path` ni almashtiring.
"""),
        code("""new_row = next(r for r in rows if r['split'] == 'new')
image_path = new_row['image']
model_path = f\"artifacts/models/{summary['selected_model']}.pt\"
subprocess.run([sys.executable, 'scripts/predict.py', '--image', image_path,
                '--model', model_path, '--output', 'output'], check=True)
display(DisplayImage(filename=f\"output/{Path(image_path).stem}_overlay.png\"))
"""),
        md("""##8. Xulosa va amaliy chegaralar

- Hisobotdagi sonlar `artifacts/metrics/experiment_summary.json` dan olinadi.
- Barcha fonni to‘g‘ri topish pixel accuracy’ni baland ko‘rsatishi mumkin;
  yoriq sinfi uchun Dice va IoU asosiy mezon.
- 256 pikselga kichraytirish juda ingichka yoriqlarni yo‘qotishi mumkin.
- Kovak, qoramtir tekstura va yoriq o‘xshashligi xatolarga olib kelishi mumkin;
  aniq xatolar saqlangan haqiqiy rasmlar bo‘yicha tahlil qilinadi.
- Namuna/quduq identifikatorlari yo‘q; yangi quduqdagi sifat alohida tekshirilishi kerak.
- Bu o‘quv-tadqiqot prototipi; fizik yoriq kengligi yoki geotexnik xavfsizlik
  bo‘yicha kalibrlangan o‘lchov tizimi emas.

Koddagi modellar U-Net, ResNet va Attention U-Net g‘oyalariga moslashtirilgan
ixcham arxitekturalardir; asl maqola natijalarini takrorlaganlik da’vo qilinmaydi.
"""),
    ])
    info_path = ROOT / "docs/project_info.json"
    if info_path.exists():
        info = json.loads(info_path.read_text())
        details = (f"**Fan:** {info.get('course') or 'Ko‘rsatilmagan'}  \n"
                   f"**Guruh:** {info.get('group') or 'Ko‘rsatilmagan'}  \n"
                   f"**Tekshirdi:** {info.get('reviewer') or 'Ko‘rsatilmagan'}  \n"
                   f"**Topshiriq:** {info.get('assignment') or '4-topshiriq'}\n\n")
        notebook.cells[0].source = notebook.cells[0].source.replace(
            "Fan va guruh nomi foydalanuvchi tomonidan berilmagan. ", details)
    for cell in notebook.cells:
        if cell.cell_type == "markdown":
            cell.source = re.sub(r"(?m)^(#{1,6})(?=\d)", r"\1 ", cell.source)
    notebook.metadata = {"kernelspec": {"display_name": "Python3", "language": "python", "name": "python3"},
                         "language_info": {"name": "python", "version": "3.12"}}
    target = ROOT / "notebooks/11_Kern_yoriqlari_segmentatsiyasi.ipynb"
    nbf.write(notebook, target)
    print(target)


if __name__ == "__main__":
    main()
