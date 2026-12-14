# Ma’lumotlar va litsenziyalar

## CHA355 — o‘qitish va baholash

Manba: Qiang Lai va hammualliflar, *Quantitative characterization of fractures and holes in core rolling scan images based on the MFAPNet deep learning model*, Frontiers in Earth Science, 15-yanvar 2024. DOI: [10.3389/feart.2023.1331391](https://doi.org/10.3389/feart.2023.1331391).

Mualliflar [MFAPNet repositoriysida](https://github.com/zyng886/MFAPNet) CHA355’ni ommaviy tadqiqot dataseti sifatida e’lon qilgan. Repo va RAR uchun mustaqil litsenziya fayli aniqlanmadi. Maqolaning CC BY litsenziyasi avtomatik ravishda butun datasetga tatbiq etilgan deb hisoblanmaydi. Shu sababli repo original CHA355 tasvirlari/arxivini qayta tarqatmaydi; `scripts/download_data.py` ularni muallif manbasidan oladi va SHA-256 bilan tekshiradi. Ushbu kod litsenziyasi dataset huquqlarini o‘zgartirmaydi.

355 ta rasm/annotatsiya juftligi haqiqiy kernning aylantirib skanerlangan tasvirlaridir. Binar maqsad — qizil (ochiq yoriq) va sariq (to‘ldirilgan yoriq) ranglarning birlashmasi. Kovaklar, suv o‘tlari va fon targetga kiritilmaydi. PNG palette indekslari rasmlar orasida o‘zgaradi; maskani faqat ranglarning RGB qiymatlari orqali tiklash kerak.

`data/manifest.csv` — o‘zgarmas ajratish ro‘yxati; `data/dataset_metadata.json` va `research/cha355_audit.json` — kelib chiqish, xeshlar, aniqlangan takrorlar va cheklovlar. Quduq/chuqurlik identifikatorlari ommaviy relizda mavjud emas. Shuning uchun vizual o‘xshashlik bo‘yicha ajratish quduqlararo to‘liq mustaqillikni isbotlamaydi.

## Ommaviy demo tasvirlari

Demo galereyasi yuqoridagi maqolaning 6-rasmidagi original kern panellaridan olingan. Ular maqolaning CC BY 4.0 shartlari va har bir tasvirning muallif/manba havolalari bilan beriladi. Kesib olish koordinatalari, xeshlar va qo‘llangan o‘zgartirishlar `web/data/public-demo-attribution.json` da saqlanadi. Bu rasmlar mustaqil test sifatida ishlatilmaydi; ularning o‘qitish datasetiga kirgan-kirmagani aniq emas.

## Kod va kutubxonalar

Original loyiha kodi MIT litsenziyasida. ONNX Runtime Web o‘z MIT litsenziyasida tarqatiladi; nusxasi veb paket ichida mavjud. PyTorch, NumPy, Pillow, Matplotlib va boshqa paketlar o‘z litsenziyalarini saqlaydi. Dataset va adabiyotlar muallifligi loyiha muallifiga o‘tkazilmaydi.

## Natijalardan foydalanish

Bu o‘quv tadqiqot prototipi. Ko‘rsatkichlar 256×256 o‘lchamga keltirilgan, aniq belgilangan test qismiga tegishli. Millimetrdagi yoriq kengligi, tosh mustahkamligi yoki muhandislik xavfsizligi bu loyiha bilan baholanmagan. Ommaviy veb ilova yuklangan foydalanuvchi tasvirini serverga yubormaydi.
