# Model kartasi — kern yoriqlarini segmentatsiya qilish

## Identifikatsiya

Deep Learning, 4-topshiriq, 11-variant. Bajardi: Rustamjonov Davronbek Rustamjon o‘g‘li, 261-23 guruhi. Tekshirdi: Jurayev Dilshod.

Ikki model: Compact U-Net va Residual Attention U-Net. U-Net, residual blok va attention darvozasi g‘oyalarining ixcham moslashtirilgan implementatsiyasi; MFAPNet yoki original maqolalarning aynan nusxasi emas. Ikkala model tasodifiy vaznlardan o‘qitilgan; pretrained vazn yo‘q.

## Vazifa va ma’lumotlar

RGB optik kern skaner tasvirida ochiq va to‘ldirilgan yoriq piksellarining birlashmasini ajratish. Chiqish binar maska. Bo‘shliq, algal tuzilma va fon musbat sinf emas.

CLI va veb chiqishida ehtimol xaritasiga chegara 256×256 o‘lchamda qo‘llanadi, so‘ng binar maska asl tasvir o‘lchamiga nearest-neighbor bilan qaytariladi. Test metrikalari 256×256 da hisoblanadi.

CHA355, 355 real tasvir/asl annotatsiya jufti. Manba: [Lai va hammualliflar, 2024](https://doi.org/10.3389/feart.2023.1331391), [muallif relizi](https://github.com/zyng886/MFAPNet). Qizil RGB(255,0,0) + sariq RGB(255,255,0) → musbat; PNG indekslariga tayanilmaydi.

Train 245 / validation 52 / test 53 / rezerv yangi 5. Aniqlangan 26 qoplanish jufti 329 ko‘rinish guruhiga birlashtirilgan. Quduq va chuqurlik identifikatorlari yo‘q; bu quduqlararo mustaqil ajratish deb da’vo qilinmaydi. Rezervdagi 5 tasvir ayni korpusdan oldindan ajratilgan yoriqli misollar; tashqi validatsiya emas.

## O‘qitish va tanlash

Kirish 256×256 RGB /255; tasvir bilinear, maska nearest-neighbor usulida o‘lchamlanadi. Adam learning rate 0.001, weight decay 1e-5, batch 8, 32 epoch, seed 20261214; CPU 4 oqim. Loss: 0.5 weighted BCE + 0.5 soft Dice; musbat sinf og‘irligi faqat train maskalaridan, yuqori chegara 20. Geometrik augmentatsiya tasvir va maskaga birga, yorqinlik o‘zgarishi faqat tasvirga qo‘llanadi.

Tanlangan model: **Compact U-Net**. Qaror validation micro Dice asosida testni hisoblashdan oldin muzlatilgan. Sigmoid chegarasi 0.5; eng yaxshi epochlar har modelning training JSON faylida saqlangan.

## Haqiqiy test natijalari

53 ta tasvir; 256×256 o‘lcham; chegara 0.5; yoriq sinfi uchun micro agregatsiya.

| Model | Parametr | Val Dice | Test Dice | Test IoU | Precision | Recall | CPU median, ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| Compact U-Net | 274,849 | 0.4291 | 0.3718 | 0.2284 | 0.2718 | 0.5881 | 15.66 |
| Residual Attention U-Net | 295,198 | 0.4004 | 0.3442 | 0.2078 | 0.2339 | 0.6512 | 23.02 |

CPU vaqti — batch 1, 10 warmup va 100 forward o‘tish; preprocessing/postprocessing kiritilmagan. U foydalanuvchi brauzeri tezligini kafolatlamaydi. To‘liq o‘qitish vaqti, fayl hajmi, intervallar, har bir test tasviri natijasi va ONNX moslik dalillari artifacts/metrics ichida. Hammasini fon deyish accuracy = 99.45%, lekin yoriq Dice/IoU/recall = 0; pixel accuracy alohida sifat mezoni emas.

**Asosiy xato:** 33 ta yoriqsiz test tasvirining 30 tasida A, 32 tasida B kamida bir soxta musbat piksel chiqargan. A precision = 0.2718; B precision = 0.2339. Shuning uchun yuqori pixel accuracy ni yuqori yoriq aniqligi deb ko‘rsatish mumkin emas. Bu haqiqiy o‘lchangan, ammo sifati cheklangan o‘quv prototipi; yangi ma’lumotlarda tekshiruv va yaxshilash talab etiladi.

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

Manifest SHA-256: `aa314f209f2fe7ac61f6745be477a6fd798fef6bcdc544ecb675649bf2507432`.
Arxiv SHA-256: `08a188d19cad9bc9e8d6d1025cf727bbabb1e78f1bfca230393f3ffce3ad6621`.

`python scripts/download_data.py --verify-only`; `python scripts/train.py --model both`; `python scripts/evaluate.py`; `python report/build_report.py`.

Manbalar: [U-Net](https://arxiv.org/abs/1505.04597), [Attention U-Net](https://arxiv.org/abs/1804.03999), [ResNet](https://arxiv.org/abs/1512.03385), [Adam](https://arxiv.org/abs/1412.6980). Barcha berilgan URLlar auditi: research/sources.json.
