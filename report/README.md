# Hisobotni qayta yaratish

Yakuniy hujjat: `Kern_yoriqlari_11_variant_hisobot.pdf`.

```bash
python -m pip install -r requirements.txt
python -m pip install -r report/requirements-report.txt
python report/build_report.py
```

Generator `docs/project_info.json`, muzlatilgan dataset metadatasi, haqiqiy `artifacts/metrics/experiment_summary.json`, o‘qitish loglari, beshta rezerv misol natijalari va tajriba rasmlarini o‘qiydi. Haqiqiy metrikalar yetishmasa, yakuniy PDF tuzilmaydi. O‘qitish tugamasidan maketni ko‘rish uchun `--draft` rejimi bor; unda yo‘q natijalar ochiq belgilangan va soxta egri chiziq/raqam kiritilmaydi.

Shriftlar: Noto Serif (Regular/Bold/Italic), Noto Sans yoki Inter (Regular/Bold), DejaVu Sans Mono. Odatda `/usr/share/fonts/truetype/` dan olinadi. Boshqa tizimda tegishli TTF fayllarni `report/fonts/` ichiga joylashtirish mumkin; shrift fayllari avtomatik ko‘chirilmaydi.

`report/demo_screenshot.jpg` yoki `report/demo_screenshot.png` mavjud bo‘lsa, haqiqiy prototip ekran tasviri qo‘shiladi; fayl formati qayta nomlash bilan almashtirilmaydi. `docs/project_info.json` dagi yakuniy GitHub/demo URLlari har yig‘ishda qayta o‘qiladi. `report/error_analysis_notes.json` dagi kuzatuvlar haqiqiy bashorat rasmlari ko‘rilgach yoziladi.

Yakuniy yig‘ish `docs/MODEL_CARD.md` ni ham ayni o‘lchangan natijalardan yaratadi. Nusxalanadigan A/B arxitektura kodi to‘liq `src/corefracture/models.py` dan olinadi; hisobot ilovasida satrlar tushirib qoldirilmaydi.

PDF shaxsiy o‘quv topshiruv uchun va asl CHA355 misollarini o‘z ichiga oladi. Uni ommaviy demo paketiga qo‘shmang. Ommaviy saytda faqat alohida ruxsati aniqlangan maqola illyustratsiyalari bor. `*_DRAFT.pdf` va `review_page_*.png` ko‘rik materiallari, yakuniy topshiruv emas.
