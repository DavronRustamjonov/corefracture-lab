# CHA355 ma’lumotlari: kelib chiqish, audit va foydalanish chegaralari

Tekshiruv sanasi: 2026-12-14. Ushbu hujjat o‘qitish natijalarini emas, ma’lumotlarning tayyorlanishini bayon qiladi.

## Manba

Asl muallif ombori: https://github.com/zyng886/MFAPNet

Arxiv: https://raw.githubusercontent.com/zyng886/MFAPNet/main/CHA355.rar

Maqola: Lai va hammualliflar, 2024, https://doi.org/10.3389/feart.2023.1331391

Arxiv hajmi 24 684 348 bayt. SHA-256:
`08a188d19cad9bc9e8d6d1025cf727bbabb1e78f1bfca230393f3ffce3ad6621`.

Yuklab olingan faylda 355 ta JPEG va mos nomli 355 ta palitrali PNG maska bor. 269 rasm 1024×1024, qolgan 86 rasm boshqa kvadrat o‘lchamlarda. Barcha tasvirlar o‘lchamini 1024×1024 deb yozish mahalliy arxivga mos kelmaydi.

## Binar maqsadning aniq ta’rifi

Maqolaning 5.2-bo‘limi va 7-rasmidagi rang izohi asl maska semantikasini tekshirish uchun ishlatildi. Model uchun 1 ochiq yoki to‘ldirilgan yoriq, 0 esa qolgan barcha sinflar demakdir. PNG chiqishida bu qiymatlar 255 va 0 ko‘rinishida saqlandi.

| Asl maskaning RGB rangi | Geologik sinf | Binar maqsad |
|---|---|---:|
| (255, 0, 0), qizil | Ochiq yoriq | 1 |
| (255, 255, 0), sariq | To‘ldirilgan yoriq | 1 |
| Yashil | To‘lmagan bo‘shliq | 0 |
| Havorang | To‘ldirilgan bo‘shliq | 0 |
| Binafsha | Algal tuzilma | 0 |
| Qora | Fon | 0 |

**Palitra indeksi sinf ma’nosi bilan adashtirilmasligi kerak.** Masalan, `0003.png` da ochiq yoriq palitra indeksi 2, `0090.png` da esa 3. To‘ldirilgan yoriq `0001.png` da indeks 3, `0089.png` da 4. Shuning uchun bir xil raqamlar bo‘yicha maska yaratish ayrim fayllarda boshqa obyektni yoriq deb belgilaydi. Ishlatilgan yechim: `Image.open(path).convert("RGB")` va qizil/sariq ranglarning aniq birlashmasi.

Yangi annotatsiya yoki sun’iy yoriq chizilmadi; mualliflar taqdim etgan asl maskalar binar vazifaga o‘tkazildi. Manba maqola SAM yordamidagi annotatsiya jarayonini tasvirlaydi; bu maskalar mustaqil qayta geologik ekspertizadan o‘tkazildi degani emas.

## Takrorlar va guruhlar

Fayllarda quduq yoki chuqurlik identifikatorlari va rasmiy train/validation/test ro‘yxati yo‘q. Maqoladagi 266/71/18 sonlari qaysi fayllarga tegishli ekanini arxivdan tiklab bo‘lmaydi.

Mahalliy tekshiruv ketma-ketligi:

1. Har bir rasm, asl maska va binar maskaning SHA-256 qiymati hisoblandi.
2. Dekodlangan piksel bo‘yicha aynan takror tasvirlar qidirildi; bunday juft topilmadi.
3. pHash va SIFT xususiyatlari asosida o‘xshash ko‘rinishlar izlandi. 5 073 nomzod juftda RANSAC orqali geometrik moslik tekshirildi.
4. Kamida 10 inlier, kamida 0,45 inlier ulushi va yetarli fazoviy qamrov mezoni bilan 26 ta ustma-ust ko‘rinish jufti topildi. Ular 329 guruhni hosil qildi.
5. Barcha juftlarda 64×64 normallashtirilgan ko‘rinishlarning 8 aylantirish/aks ettirish varianti uchun korrelyatsiya >0,96 bo‘yicha qo‘shimcha tekshiruv yangi takror topmadi.

Har bir aniqlangan juft bir bo‘linmada saqlandi. Ushbu usul bir-birini qoplamaydigan, lekin ayni quduqqa tegishli tasvirlarni aniqlay olmaydi. **329 guruh 329 mustaqil quduq yoki kern degani emas.** Aniq atama: “vizual takror yoki qoplanish belgisi asosida tuzilgan guruhlar”.

## Muzlatilgan taqsimot

Tasodifiy urug‘: `20261214`. Avval beshta yoriqli singleton guruh `new` sifatida ajratildi: `0108, 0119, 0184, 0216, 0336`. Qolgan 350 tasvir guruhlarni buzmagan holda sinf mavjudligi bo‘yicha muvozanatlashtirildi. Bo‘linmani tanlashda model natijalari ishlatilmadi.

| Bo‘linma | Tasvirlar | Guruhlar | Yoriqli tasvirlar | Yoriqsiz tasvirlar |
|---|---:|---:|---:|---:|
| Train | 245 | 227 | 95 | 150 |
| Validation | 52 | 48 | 20 | 32 |
| Test | 53 | 49 | 20 | 33 |
| New | 5 | 5 | 5 | 0 |
| Jami | 355 | 329 | 140 | 215 |

Asosiy taqsimot ulushi 70,00% / 14,86% / 15,14%. Bir-biriga bog‘langan 26 juft train/validation/test bo‘linmalariga 18/4/4 shaklida, qolgan yakka guruhlar 209/44/45 shaklida tushdi. Sinf bor/yo‘qligi bo‘yicha tasvirlar sonini tenglashtirish uchun 2 000 deterministik nomzod taqsimot tekshirildi. Tanlov hech qanday test bashorati, aniqligi yoki loss natijasiga qaramadi.

`data/manifest.csv` SHA-256:
`aa314f209f2fe7ac61f6745be477a6fd798fef6bcdc544ecb675649bf2507432`.

Shu manifest ikkala model uchun o‘zgarmasdir. `new` misollari o‘qitish, model tanlash va test hisobiga kirmaydi. Ular ayni korpusning oldindan rezerv qilingan ko‘rinishlari; tashqi muassasa, yangi quduq yoki boshqa hududdan mustaqil olingan rasmlar deb atalmaydi.

## Litsenziya va ommaviy namoyish

Maqola CC BY 4.0, lekin mualliflar GitHub ombori/arxivida alohida dataset litsenziyasi topilmadi. Shu sababli ommaviy loyiha omborida xom CHA355 rasmlari o‘rniga muallif manbasidan yuklovchi skript, manifest va nazorat yig‘indilari beriladi.

Ommaviy brauzer namoyishi uchun maqolaning CC BY shartidagi 6-rasmidan beshta panel qirqib olindi. Manba, mualliflar, litsenziya va o‘zgarish `research/public_demo/attribution.json` da qayd etilgan. Ular maqola illyustratsiyalari bo‘lib, o‘quv korpusiga kirishi aniqlanmagan. Ular test/new misollarining o‘rnini bosmaydi. 7-rasmdan olingan mos nashr maskalari ko‘rsatish uchun; siqish va qayta o‘lchash tufayli ulardan benchmark metrikalari hisoblanmaydi.

## Qayta bajarish va dalillar

- `research/prepare_cha355.py`: ranglar, maskalar, hashlar va qoplanish auditi.
- `research/split_cha355.py`: guruhli taqsimot.
- `research/cha355_audit.json`: palitralar, o‘lchamlar va topilgan juftlar.
- `research/split_audit.json`: taqsimot sababi va to‘liq guruhlar.
- `data/cha355/audited_sources.csv`: har bir asl fayl va binar maskaning hash qiymati.
- `data/dataset_metadata.json`: mashina o‘qiydigan cheklov va hisoblar.

RAR Python `libarchive-c==5.3` bilan, a’zolar yo‘lida absolyut yo‘l yoki `..` bo‘lmasligi tekshirilib ochildi. Audit muhiti: `opencv-python-headless==5.1.0.95`, `scipy==1.17.0`, `numpy==2.3.5`, `pillow==13.0.0`. Nashrdagi yoki yuklangan ombordagi kod avtomatik bajarilmadi.

GeoCrack zaxira arxivi ushbu tajribada ishlatilmagan. Yakuniy topshiruvga uning 1 GB hajmdagi xom yuklamasini qo‘shish kerak emas; manba va litsenziya auditi kichik JSON faylda saqlangan.

