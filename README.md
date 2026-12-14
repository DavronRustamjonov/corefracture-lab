# CoreFracture Lab

## Kern tasvirida yoriqlarni segmentatsiya qilish

**11-variant · Deep Learning · 4-topshiriq**  
**Talaba:** Rustamjonov Davronbek Rustamjon o‘g‘li · **Guruh:** 261-23  
**Tekshirdi:** Jurayev Dilshod

[GitHub](https://github.com/DavronRustamjonov/corefracture-lab) · [Jonli demo](https://corefracture-lab.vercel.app) · [Model kartasi](docs/MODEL_CARD.md) · [Tadqiqot sharhi](research/literature_review_uz.md) · [Manbalar auditi](research/sources.json)

Burg‘ilash kerni tasviridagi ochiq va to‘ldirilgan yoriqlarni pikselma-piksel ajratib, binar niqob hosil qiluvchi qayta tekshiriladigan o‘quv loyihasi. **Ikkala neyron tarmoq haqiqatan o‘qitilgan.** Saqlangan PyTorch va ONNX vaznlari, haqiqiy epoch loglari, ajratilgan test natijalari, notebook va ishlaydigan brauzer prototipi mavjud. Hech qanday sintetik o‘lchov yoki tasodifiy niqob ishlatilmagan.

![A model arxitekturasi](artifacts/figures/model_a_architecture.png)

## O‘lchangan natija

Quyidagi ko‘rsatkichlar bir xil **53 ta ajratilgan test tasviri** uchun, **256×256** kirishda va oldindan belgilangan **0.5** ehtimol chegarasida hisoblangan. Dice, IoU, Precision va Recall — yoriq sinfi bo‘yicha barcha test piksellaridan jamlangan **micro** ko‘rsatkichlar.

| Model | Dice ↑ | IoU ↑ | Precision ↑ | Recall ↑ | Parametrlar | O‘qitish | CPU median inferens |
|---|---:|---:|---:|---:|---:|---:|---:|
| Compact U-Net | 0.3718 | 0.2284 | 0.2718 | 0.5881 | 274,849 | 10.15 min | 15.66 ms |
| Residual Attention U-Net | 0.3442 | 0.2078 | 0.2339 | 0.6512 | 295,198 | 14.42 min | 23.02 ms |

**Validation bo‘yicha tanlangan model: Compact U-Net.** Uning eng yaxshi checkpointi — 23-epoch. Tanlov test yorliqlarini baholashdan oldin `model_selection.json` ga yozilgan. Modellarning testdagi farqi qayta sozlash uchun ishlatilmagan.

CPU vaqti — batch 1, 10 qizdirishdan keyingi 100 forward pass medianasi; tasvirni tayyorlash va natijani qayta o‘lchamlash kiritilmagan. Brauzerda ko‘rsatiladigan vaqt boshqa muhitdagi alohida hisoblashdir. GPU ishlatilmagan. To‘liq muhit, chalkashlik matritsasi, tasvirlar bo‘yicha natijalar, pozitiv/bo‘sh niqoblar tahlili va guruh bootstrap oralig‘i [eksperiment JSON](artifacts/metrics/experiment_summary.json) da.

![O‘qitish egri chiziqlari](artifacts/figures/learning_curves.png)

## Ma’lumot va ajratish

**CHA355** — Lai va hammualliflarning haqiqiy kernning aylantirib skanerlangan 355 ta tasvir/annotatsiya juftligi. [Asosiy maqola](https://doi.org/10.3389/feart.2023.1331391) · [Muallif kodi va dataset manbasi](https://github.com/zyng886/MFAPNet).

| Qism | Tasvir | Aniqlangan ko‘rinish guruhi | Yoriqli tasvir |
|---|---:|---:|---:|
| Train | 245 | 227 | 95 |
| Validation | 52 | 48 | 20 |
| Test | 53 | 49 | 20 |
| Oldindan rezerv qilingan yangi misollar | 5 | 5 | 5 |

Asosiy 350 tasvir 70 / 14.86 / 15.14 foiz nisbatda ajratilgan. Beshta qo‘shimcha tasvir o‘qitish va model tanlovida qatnashmagan, ammo **shu datasetdan** olingan; ular tashqi mustaqil validatsiya emas. 26 ta ustma-ust yoki takroriy ko‘rinish jufti tekshirilib, bir xil guruhning turli qismlarga tushishiga yo‘l qo‘yilmagan. Quduq/chuqurlik identifikatorlari berilmaganligi sabab quduqlararo mustaqillik isbotlanmaydi.

Binar target: RGB **qizil (255, 0, 0)** ochiq yoriqlar va **sariq (255, 255, 0)** to‘ldirilgan yoriqlar birlashmasi. Palette indekslari fayllar orasida turlicha: indeksni to‘g‘ridan-to‘g‘ri sinf deb olish xato. Kovak, suv o‘ti va fon yoriq targetiga kirmaydi.

Original dataset uchun alohida litsenziya aniqlanmagan, shuning uchun original CHA355 tasvirlari bu repoda qayta tarqatilmaydi. Yuklash skripti muallif manbasidan arxivni oladi, SHA-256 ni tekshiradi va aynan shu rang qoidasi bo‘yicha niqoblarni tiklaydi. [Ma’lumot va litsenziyalar](docs/DATA_AND_LICENSES.md) · [O‘zgarmas manifest](data/manifest.csv) · [Guruhlar auditi](research/split_audit.json).

## Tez ishga tushirish

Sinov muhiti: Python 3.12, Linux CPU; aniq paketlar `requirements.txt` da mahkamlangan. `libarchive-c` uchun tizimdagi libarchive kutubxonasi kerak; skript yetishmagan kutubxona bo‘yicha yo‘l-yo‘riq beradi. Windows foydalanuvchisi WSL2 yoki notebook muhitidan foydalanishi mumkin.

```bash
git clone https://github.com/DavronRustamjonov/corefracture-lab.git
cd corefracture-lab
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

### Tayyor model bilan yangi tasvir

```bash
python scripts/predict.py --image your_core.jpg --output output
```

Natija: asl piksel o‘lchamidagi `*_mask.png` (faqat 0/255), rangli `*_overlay.png`, 256×256 ehtimollar `*_probability.npz` va o‘lchovlar `*_prediction.json`. Default model validation tanlovidan olinadi. Boshqasini tanlash:

```bash
python scripts/predict.py --image your_core.jpg --model artifacts/models/model_b.pt --output output_b
```

Niqob 256×256 da threshold qilinadi, keyin nearest-neighbor bilan asl o‘lchamga qaytariladi. Bu asl yuqori aniqlikdagi yangi o‘lchov hosil qilmaydi.

### Tajribani qayta bajarish

```bash
python scripts/download_data.py
python -m unittest discover -s tests -v
python scripts/train.py --model both
python scripts/evaluate.py
python scripts/verify_prototype.py
```

O‘qitish va qayta baholash tegishli model/log fayllarini yangilaydi. Nashr qilingan natijalarni saqlamoqchi bo‘lsangiz, yangi clone yoki alohida nusxada ishlating. Turli platforma va kutubxona versiyalarida natijalar ozroq farqlanishi mumkin.

Interaktiv yo‘riqnoma: [11_Kern_yoriqlari_segmentatsiyasi.ipynb](notebooks/11_Kern_yoriqlari_segmentatsiyasi.ipynb). Notebook kodni qayta ishlatadi; bajarilmagan celllarga soxta output yozilmagan.

## Brauzer demosi

```bash
cd web
npm ci
npm run build
npm run dev -- --root dist --host 127.0.0.1 --port 4173
```

`http://127.0.0.1:4173` ni oching. Rasm tanlang, A yoki B modelini tanlang, **Yoriqlarni aniqlash** tugmasini bosing. Ustma-ust, asl tasvir, niqob va A/B ko‘rinishlaridan foydalaning. **Niqob PNG** bilan binar natijani yuklab oling.

Hisoblash ONNX Runtime Web orqali Worker ichida, foydalanuvchining brauzerida bajariladi. Yuklangan tasvir serverga yuborilmaydi. Tashqi CDN yoki maxfiy API kaliti talab qilinmaydi. Model vaznlari va runtime birinchi tahlilda yuklanadi; birinchi ishga tushish keyingisidan sekinroq bo‘lishi mumkin.

Demodagi beshta misol — maqolaning CC BY 4.0 litsenziyali 6-rasmidan qirqilgan panellar. Ularning train tarkibiga kirishi aniqlanmagan; ular test natijalarini hisoblash yoki topshiriqdagi beshta rezerv misol o‘rnida ishlatilmagan. [Attribution](web/data/public-demo-attribution.json).

### Vercel / Netlify

- Root/Base directory: `web`
- Install command: `npm ci`
- Build command: `npm run build`
- Output/Publish directory: `dist`
- Framework: Other / None

`web/vercel.json` va `web/netlify.toml` kiritilgan. `vendor` va `dist` build vaqtida qayta yaratiladi. Production build ikkala haqiqiy model va o‘lchangan metrikalar bo‘lmasa to‘xtaydi. [Batafsil demo yo‘riqnomasi](web/README.md).

## Eksperiment protokoli

A — ixcham U-Net; B — residual bloklar va attention gate qo‘shilgan ixcham U-Net. Bu original maqolalar arxitekturalarining aynan nusxasi emas. 3 encoder bosqichi (12/24/48 kanal), 96 kanalli bottleneck, skip ulanishlar, bilinear upsampling va bir kanalli logit chiqishi ishlatiladi.

Ikkala model: 32 epoch, batch 8, Adam (lr 0.001, weight decay 1e-5), seed 20261214, RGB/255. Loss: 0.5 weighted BCEWithLogits + 0.5 per-image soft Dice; ijobiy sinf vazni faqat train piksellaridan olinib, 20 bilan cheklanadi. Aylantirish, akslantirish va yorqinlik augmentatsiyasi faqat train uchun. Pretrained vaznlar qo‘llanmagan. To‘liq sozlamalar [configs/experiment.json](configs/experiment.json) da.

Topshiriq matni 2- va 3-jadvallarga havola qiladi, ammo berilgan DOCX ichida ushbu jadvallarning mazmuni yo‘q. Shu sabab arxitektura, giperparametr va metrikalar loyiha doirasida asoslangan holda tanlangan; ular o‘qituvchi bergan aniq qiymat deb ko‘rsatilmagan.

## Cheklovlar va natijani talqin qilish

- Test natijalari aynan shu kichik dataset va ajratishga tegishli. Bir seed va 32 epoch arxitekturaning universal ustunligini isbotlamaydi.
- Juda ingichka yoriqlar 256×256 ga kichraytirishda yo‘qolishi mumkin. Soya, qatlam chizig‘i yoki tekstura noto‘g‘ri musbat natija keltirishi mumkin.
- Fon juda ko‘p bo‘lgani uchun pixel accuracy asosiy ko‘rsatkich emas. Barcha pikselni fon deyuvchi baseline yoriq Dice/IoU bo‘yicha 0 oladi.
- Galereyadagi yoriq piksellari ulushi aniqlik foizi emas. Etalon niqobsiz yuklangan yangi tasvir uchun Dice/IoU ni hisoblab bo‘lmaydi.
- Quduqlararo mustaqil tashqi test va geolog mutaxassis tekshiruvi keyingi ishlar sifatida qoladi. Bu loyiha mm dagi yoriq kengligi yoki tog‘ jinsining muhandislik xavfsizligini baholamaydi.

## Fayllar xaritasi

| Yo‘l | Mazmun |
|---|---|
| `src/corefracture/` | Modellar, dataset, loss va metrikalar |
| `scripts/` | Yuklash, o‘qitish, baholash, ONNX export, predict va tekshiruv |
| `notebooks/` | Izohlangan qayta bajariladigan notebook |
| `artifacts/models/` | Haqiqiy `.pt` va `.onnx` vaznlari |
| `artifacts/metrics/` | Epochlar, model tanlovi, test jadvallari, vaqt va parity tekshiruvlari |
| `artifacts/figures/` | Arxitektura va o‘qitish grafiklari |
| `data/` | Xeshlar, metadata va ajratish manifesti; original dataset emas |
| `research/` | Adabiyotlar, manbalar auditi, guruhlash protokoli |
| `report/` | PDF hisobotni haqiqiy natijalardan yaratish kodi |
| `web/` | Brauzerda ishlaydigan statik demo |

PDF hisobot shaxsiy topshiruv uchun alohida beriladi. Unda original datasetdan o‘quv misollari borligi sabab PDF va raw tasvirlar ommaviy repoga qo‘shilmagan. Uni qayta yaratish uchun avval datasetni yuklab, `python scripts/evaluate.py`, so‘ng `python -m pip install -r report/requirements-report.txt` va `python report/build_report.py` ni bajaring.

## Ilmiy manbalar

- Lai va boshq. (2024). *Quantitative characterization of fractures and holes in core rolling scan images based on the MFAPNet deep learning model*. [DOI](https://doi.org/10.3389/feart.2023.1331391).
- Ronneberger, Fischer, Brox (2015). *U-Net*. [arXiv](https://arxiv.org/abs/1505.04597).
- Oktay va boshq. (2018). *Attention U-Net*. [arXiv](https://arxiv.org/abs/1804.03999).
- He va boshq. (2015/2016). *Deep Residual Learning for Image Recognition*. [arXiv](https://arxiv.org/abs/1512.03385).
- Kingma, Ba (2014/2015). *Adam*. [arXiv](https://arxiv.org/abs/1412.6980).

Foydalanuvchi bergan barcha noyob havolalar, takrorlar, mos kelmagan domenlar va ochilmagan manbalar [sources.json](research/sources.json) da alohida qayd etilgan. Maqoladagi boshqa tajriba metrikalari ushbu loyiha natijasi sifatida ko‘chirilmagan.

## Litsenziya

Original kod — [MIT](LICENSE). Dataset, uchinchi tomon kutubxonalari va maqola rasmlarining huquqlari o‘z manbalariga tegishli: [DATA_AND_LICENSES.md](docs/DATA_AND_LICENSES.md).
