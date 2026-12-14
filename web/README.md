# CoreFracture Lab — brauzer demosi

Statik HTML/CSS/JavaScript ilova. Segmentatsiya **haqiqiy ONNX modellarida** bajariladi. Tasvir serverga jo‘natilmaydi; model Web Worker ichidagi ONNX Runtime Web orqali brauzerda ishlaydi. Server yoki maxfiy API kaliti talab qilinmaydi.

## Ishga tushirish

```bash
cd web
npm ci
npm run check
npm run build
python3 -m http.server 4173 --directory dist
```

Brauzerda `http://localhost:4173` ni oching. Faylni `file://` orqali ochish mumkin emas: brauzerning Worker va fetch cheklovlari sabab HTTP server talab qilinadi.

`npm run build` ikkita model, o‘lchangan test ko‘rsatkichlari va haqiqiy namuna tasvirlari mavjudligini tekshiradi. Tugallanmagan loyihani haqiqiy natijadek tarqatishni oldini olish uchun bu tekshiruvlar yakuniy build uchun majburiy. Faqat ishlab chiqish paytida `node scripts/build.mjs --allow-missing` vaqtinchalik ko‘rinishni tayyorlaydi; bu yakuniy demo emas.

## Ishlab chiqish muhiti

```bash
npm run dev -- --host 127.0.0.1 --port 4173 --strictPort
```

Node static server WASM/ONNX MIME turlarini, HEAD va byte-range so‘rovlarini qo‘llaydi. `--root dist` tayyor buildni ko‘rsatadi. Server faqat `web` ichidagi fayllarni o‘qiydi; katalogdan tashqariga yo‘llar va tashqi symlinklar bloklanadi.

## Joylashtirish

Netlify yoki Vercel’da **Root/Base directory = `web`**:

- Install: `npm ci`
- Build: `npm run build`
- Publish/output: `dist`
- Framework: Other / None

`web/dist` katalogini istalgan statik HTTPS hostingga ham yuklash mumkin. ONNX Runtime kutubxonasi va WASM fayli bir versiyadan (`1.22.0`) olinadi va saytdan xizmat ko‘rsatiladi. Tashqi CDN, shrift yoki analitika chaqiruvi yo‘q. `vendor` kutubxonasining MIT litsenziyasi shu katalogda saqlanadi.

## Model shartnomasi

`data/model-spec.json` arxitektura, kirish o‘lchami, chegarasi, manbalari va havolalarini belgilaydi. Har bir model uchun:

- kirish: `image`, `float32`, `[1, 3, H, W]`, RGB / 255;
- chiqish: `logits`, `[1, 1, H, W]`;
- postprocessing: sigmoid, keyin `p >= threshold`;
- `url`: `models/model_a.onnx` yoki `models/model_b.onnx`;
- o‘lcham `input.width` va `input.height` dan o‘qiladi; 128 yoki 256 kvadrat kirish mos keladi.

Misol:

```json
{
  "input": {"width": 256, "height": 256},
  "default_model": "model_a",
  "models": [{"id": "model_a", "name": "Compact U-Net", "url": "models/model_a.onnx", "input_name": "image", "output_name": "logits", "output_type": "logits", "threshold": 0.5}]
}
```

Model tasvirni kvadratga qayta o‘lchamlab qabul qiladi. Demo avtomatik crop yoki yoriq topishga o‘xshash qoida kiritmaydi. Browser canvas resize va Pillow resize o‘rtasida kichik sonli farq bo‘lishi mumkin. Kvadrat sample fayllari model o‘lchamida berilsa bu farq kamayadi. Uzun kern tasvirlarini segmentlarga bo‘lib tahlil qilish tavsiya etiladi. JPEG EXIF orientatsiyasi native image decoder orqali hisobga olinadi; shaffof piksel oq fonda qayta ishlanadi.

## Natija va manbalar

`data/metrics.json`:

```json
{
  "dataset": {"name": "...", "train": 0, "validation": 0, "test": 0, "source_url": "...", "note": "..."},
  "selected_model": "model_a",
  "selection_basis": "validation Dice",
  "evaluation": {"threshold": 0.5, "aggregation": "micro"},
  "models": [{"id": "model_a", "name": "...", "parameters": 0, "model_size_mb": 0, "train_time_seconds": 0, "inference_ms": 0, "best_epoch": 1, "test": {"dice": 0, "iou": 0, "precision": 0, "recall": 0}, "validation": {"dice": 0}}],
  "notes": []
}
```

Yuqoridagi 0 qiymatlari **format namunasi**; ularni yakuniy o‘lchov sifatida ishlatish mumkin emas. Asl JSON haqiqiy eksperiment natijalaridan shakllantiriladi. Metrikalar [0,1] diapazonida beriladi; UI ularni foiz ko‘rinishida ko‘rsatadi. GPU/CPU tajriba inferensi bilan brauzer inferensi alohida ko‘rsatiladi.

`data/examples.json`: `{"examples": [{"id":"core01","label":"Kern 01","src":"examples/core01.png","split":"test","source_url":"...","caption":"..."}], "note":"..."}`.

`data/model-spec.json` ichidagi `links.github`, `links.model_card`, `links.report` mavjud bo‘lsa, pastki qismdagi havolalar avtomatik ko‘rinadi. `sources` manbalar ro‘yxatini, `notes` loyiha cheklovlari va tanlovlarini ko‘rsatadi.

## Funksiyalar

- JPG/PNG/WEBP upload va drag-and-drop; 25 MB va 40 MP chegarasi.
- Manbasi ko‘rsatilgan haqiqiy namunalar.
- Model A, Model B va ikkala natijani yonma-yon surib taqqoslash.
- Asl tasvir, binar niqob, ustma-ust ko‘rinish; threshold va shaffoflik boshqaruvi.
- Asl o‘lchamga nearest-neighbor bilan qaytarilgan faqat qora/oq PNG niqobi.
- Joriy tasvirdagi yoriq piksellari ulushi **aniqlik deb ko‘rsatilmaydi**.
- Model yuklanishi, kutubxona xatosi, noto‘g‘ri fayl, ishlamayotgan model va bekor qilish holatlari.
- Klaviaturadan foydalanish, mobil layout va reduced-motion sozlamasini hisobga olish.

## Asosiy texnik manbalar

- [ONNX Runtime Web deployment](https://onnxruntime.ai/docs/tutorials/web/deploy.html)
- [ONNX Runtime Web flags](https://onnxruntime.ai/docs/tutorials/web/env-flags-and-session-options.html)

Bir oqimli WASM qasddan tanlangan: oddiy statik hostingda `SharedArrayBuffer` yoki cross-origin isolation sarlavhalarini talab qilmaydi. Og‘ir hisoblash Worker ichida bajarilgani sabab boshqaruv elementlari ishlashda davom etadi.

## Ochiq namunalarning kelib chiqishi

Galereyadagi 5 tasvir Qiang Lai va hammualliflar (2024) maqolasining 6-rasmidagi real kern panellaridan qirqib olingan (CC BY 4.0). Hech biri generatsiya qilinmagan yoki retushlanmagan. Manba, mualliflar, qirqish koordinatalari, litsenziya va SHA-256 `data/public-demo-attribution.json` da berilgan. Bu panellarning o‘qitish to‘plamiga kirishi aniqlanmagan: ular mustaqil test, tashqi validatsiya yoki topshiriqdagi ajratilgan 5 yangi namuna sifatida hisoblanmaydi. Alohida CHA355 arxivining asl tasvirlari ochiq saytga ko‘chirilmagan.
