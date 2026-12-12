# Doğrulama kaydı — 29 Eylül 2026

## Masa tenisi batch1 + batch2 — 9 Aralık 2026

### Batch 2 (9 Aralık 2026)

- Yeni kareler: **419** (395 top algılanan), tamamı `train` bölümüne.
  Kaynaklar: WTT MA Yeongjun–Bonchev finali (158), Naura–Areta amatör
  finali (84), Harimoto–Sun Yingsha rallisi (42), 10 Tips gösteri
  vuruşları (32) ve batch1 videolarına üst sınır artışı (#1 +60, #7 +43).
- Çıkarma yapılandırması **2.0.0**: top kabul eşiği **0.45** (batch1: 0.35),
  `hard_fraction=0.2` tanıtıldı ancak tüm yeni videolarda **hard_kept=0**
  ölçüldü — 0.45 üzerindeki açık toplar üst sınırı doldurdu.
- `valid` (149 kare, tek video) ve `test` (248 kare, #13+#14) batch2'de
  değiştirilmedi; test donduruldu.
- Toplam veri: train 872 / valid 149 / test 248 = 1269 kare; manifest ↔
  disk bire bir eşleşiyor. Etiketleme bu kayda göre sürüyor; kutu denetimi
  ve Colab paketi etiketleme bitiminde yeniden üretilecek.

**Etiketleme sonrası (aynı gün):**

- Kutu denetimi (train, eski+yeni): biçim hatası 0, sınır dışı 0, sıfır
  boyut 0, sınıf dışı 0. Train COCO: 824 kare, 1213 kutu.
- Batch2 etiketleri: **188 ball / 286 racket** (419 kareden 184'ü kutusuz
  kaydedildi). Batch1 etiketleri aynı oturumda 35 karede güncellendi
  (32 kutu eklendi, 8 silindi): ball 250→265, racket 465→474.
- **Dışlananlar toplam 133** (112 batch1 + 21 batch2 onaylı): 18'i 10Tips
  konuşma kareleri, 3'ü ekran (subscribe/sonuç/altyazı). Dosyalar diskte
  kaldı; manifest `excluded` sütunu ve paket filtresi güncel.
- **Raket kuralı:** yalnızca oyun ve hazırlık ânındaki raketler etiketlenir;
  puan arası duruşlardaki raketler etiketlenmez. Model tarafından ≥0.50
  güvenle bulunan ancak etiketsiz 76 kare bu kurala göre incelendi ve
  **hiçbiri etiketlenmedi** (duruş arası kareler); `train` COCO'suna dokunulmadı.
- Paket yeniden üretildi (`table_tennis_dataset_batch12`): train 803 kare
  (453 ball / 758 racket, 212 kutusuz), valid 127 (71/171), test 206 (142/284,
  yalnızca yerel). `train.zip`/`valid.zip` aynı `pack_pilot.py` biçiminde.

**Batch1 vs batch12 karşılaştırması — test (tek ölçüm, eşik 0.30 sabit):**

| Sınıf | Ölçü | batch1 | batch12 |
|---|---|---|---|
| ball | AP | 0.4091 | **0.4814** |
| ball | Precision | 0.3523 | 0.3938 |
| ball | Recall | 0.4789 | **0.5352** |
| ball | TP/FP/FN | 68/125/74 | 76/117/66 |
| racket | AP | 0.7548 | 0.7394 |
| racket | Precision | 0.7304 | **0.8436** |
| racket | Recall | 0.7535 | 0.6268 |
| racket | TP/FP/FN | 214/79/70 | 178/33/106 |

- Eşik **0.30** iki modelde de sabit tutuldu; test üzerinde hiç eşik ayarı
  yapılmadı. Sonuç: top her ölçüde iyileşti; raket daha kesin ama daha az
  duyarlı (P↑, R↓) — dengeli ve kabul edilebilir trade-off.
- #13 analizi sayıları (41 sekme / 21 şut adayı) **sağlık ölçüsü değildir**;
  bunlar aynı videoda aynı kalibrasyonla iki modelin aday üretim sayılarıdır,
  yalnızca göreli karşılaştırma için kaydedildi.
- Raket eşik taraması yalnızca **valid** üzerinde yapıldı (yeni model):
  0.20 → P 0.7463 / R 0.8772; **0.30 → P 0.8606 / R 0.8304 (en dengeli)**;
  0.40 → P 0.9085 / R 0.7544. Varsayılan 0.30 korundu.
- Yeni model (`models/masa_tenisi_modeli/table-nano.pth`, sha256 `1e3b57e5…`)
  varsayılan yapıldı; batch1 modeli `table-nano_batch1.pth` yedeği olarak kaldı.

### Batch 1 modeli (RFDETRNano, 640, 40 epoch istenen)

- Valid (eğitim kaydı): mAP50:95 **0.2334**, mAP50 **0.6214**, en iyi F1
  **0.651** (P 0.852 / R 0.539); en iyi EMA checkpoint epoch 11'de (**0.2510**).
- Test (tek seferlik, eşik 0.30, `scripts/eval_tt_detector.py`):
  ball AP **0.4091**, P 0.3523, R 0.4789 (68/142 karede top algılandı);
  racket AP **0.7548**, P 0.7304, R 0.7535.
- Zamansal filtre valid'de: FP 134→91, recall aynı (0.4085), AP 0.2861→0.3012
  (`valid_filter_comparison.json`). Filtre test üzerinde hiç ayarlanmadı.

## Duvar tenisi batch2 + batch3 — 10 Aralık 2026

- **Batch2 (internet videoları, 781 kare):** train'e TENİS DUVAR (220),
  Ultimate (170), Tennis Wall Drills (160), Forehand Practice (60),
  TECHNIQUE (60), beginners (26), shorts (25); valid'e Target Training (60).
  Çıkarma: `scripts/extract_wall_frames.py`, config **2.0.0**, top eşiği
  **0.45**, zor kare oranı ~%10, kamera sabit + top algılanan anlar.
  Orijinal eğitim kaynağı `How to Train on a Tennis Wall` çıkarılmadı (sızıntı).
- **Batch3 (kendi çekimlerimiz, 885 kare):** yedi video (…165–…174),
  train 775 + valid 110 (…171). Aynı sıkı filtre, yükseltilmiş üst sınırlar.
- **Etiketleme kuralı:** top yalnızca oyunda, raket yalnızca oyun/hazırlık
  anında; duruş arası raketler etiketlenmez. Masa tenisi için incelenen
  76 raket adayı da bu kurala göre etiketlenmedi.
- **Dışlananlar:** masa tenisi 133 (112 + 21 onaylı); duvar için
  `scripts/wall_exclude.txt` şu an boş (ekstrakson konuşma anlarını zaten
  eledi; çalışma sırasında bulunan konuşma/ekranlar ayrıca eklenecek).
- **Nihai sayılar (train/valid):** train 2230 kare (1767 ball / 1970 racket,
  137 kutusuz), valid 350 kare (304 ball / 310 racket, 7 kutusuz).
  Toplam etiketli 2580 kare. `test` 166 kareye dokunulmadı, hiç değerlendirme yapılmadı.
- **Paket:** `wall_dataset_batch123/` içinde `train.zip` (2230 kare, 3737 kutu)
  ve `valid.zip` (350 kare, 614 kutu), `pack_pilot.py` biçiminde, SHA256'lı
  `wall_dataset_info.json` ile. Yedekler: `datasets_backup_wall_pre_batch2`,
  `..._pre_batch3`, `..._batch123_labeled`.
- **Sıradaki:** Colab'da birleşik veri üzerinde sıfırdan eğitim; eşik/test
  ölçümü yalnızca valid üzerinden, test tek seferlik son ölçüm için.

## Doğrulama kaydı — 13 Kasım 2026

### RF-DETR Nano eğitimi ve model doğrulaması

**Eğitim:** Google Colab (T4 GPU), `rfdetr==1.11.0`, 40 epoch, `train` 734 kare /
`valid` 180 kare, çözünürlük 576. Çıktı `wall-nano.pth` + `wall-nano.json`
(`models/` klasörüne yerleştirildi).

**Model bütünlüğü:**

| Kontrol | Sonuç |
|---|---|
| `wall-nano.json` içindeki SHA256 ile `wall-nano.pth` özeti | ✔ **aynı** (`63ddb47b…900d9f`) |
| Mimari / sınıf eşlemesi | ✔ `RFDETRNano`, `ball=0`, `racket=1` |
| Çözünürlük uygunluğu | ✔ 576 = 32 × 18 (`patch_size 16 × num_windows 2`) |
| Checkpoint yapısı | ✔ 477 tensor, 116.3 MB, PyTorch arşivi geçerli |
| Uygulama yükleyicisi | ✔ `RFDETRDetector` modeli 5.2 sn'de yükledi |
| Çıkarım hızı (CPU) | ✔ ~0.20 sn/kare |

### Kutü tespiti: RF-DETR vs HSV (elle etiketlenmiş `valid` bölümü)

Referans: 178 karenin elle çizilmiş `ball` ve `racket` kutuları. Her iki dedektör
**aynı karelerde, aynı referansa** karşı çalıştırıldı.

| Sınıf | Yöntem | TP | FP | FN | P | R | F1 |
|---|---|---|---|---|---|---|---|
| ball | RF-DETR | 32 | 124 | 97 | 20.5% | 24.8% | 22.5% |
| ball | HSV | 0 | 301 | 129 | 0.0% | 0.0% | 0.0% |
| racket | RF-DETR | 140 | 30 | 15 | 82.4% | 90.3% | 86.2% |
| racket | HSV | 0 | 0 | 155 | 0.0% | 0.0% | 0.0% |

**Toplam (iki sınıf):** RF-DETR P=52.8% R=60.6% F1=**56.4%** · HSV F1=**0.0%**

#### Küçük nesne düzeltmesi

Top referans kutuları kare alanının medyan **%0.09**'u (en küçük %0.016) — yani
birkaç piksel genişliğinde. Bu kutular için IoU oranı, modelin kutusunun
referanstan birkaç piksel farklı olmasıyla bile çöker. Bu yüzden ikinci bir
ölçüt de raporlandı: **tahmin merkezinin referans kutusunun içinde olması**.

| Sınıf | Yöntem | P | R | F1 |
|---|---|---|---|---|
| ball | RF-DETR | 79.5% | 96.1% | **87.0%** |
| ball | HSV | 40.2% | 93.8% | 56.3% |
| racket | RF-DETR | 91.2% | 100.0% | **95.4%** |
| racket | HSV | 0.0% | 0.0% | 0.0% |
| **toplam** | **RF-DETR** | **85.6%** | **98.2%** | **91.5%** |
| **toplam** | **HSV** | 40.2% | 42.6% | 41.4% |

RF-DETR'in top tahminlerinin **%99.2**'si doğru topun üzerine düşüyor; IoU'yu
düşüren tek şey kutu boyutundaki fark. HSV ise çok daha fazla yanlış pozitif
üretiyor (276 top tahmini).

Raplayıcı: `scripts/compare_detectors.py` → `data/rfdetr_vs_hsv.json`

### Uçtan uca uygulama doğrulaması

`clip_09_0269-0299.mp4` **aynı kalibrasyonla** iki kez analiz edildi:

| | HSV (renk/hareket) | RF-DETR (wall-nano) |
|---|---|---|
| Vuruş adayı | 13 | **32** |
| Duvar teması bulunan | 12 | 31 |
| Konum bulunan | 12 | 31 |
| forehand / backhand / belirsiz | 2 / 7 / 4 | **17 / 11 / 4** |
| Ortalama güven | 0.564 | **0.729** |
| Uyarı sayısı | 2 | 1 |

±0.3 sn eşleştirmesinde **HSV'nin 13 adayının 13'ü de RF-DETR tarafından
bulundu** (yalnız HSV: 0). RF-DETR 19 aday daha üretti; bunların gerçek vuruş
olup olmadığı **elle inceleme ile** belirlenmelidir.

Ayrıca uygulamaya `--session` seçeneği eklendi: bir oturum doğrudan inceleme
sekmesinde açılabiliyor.

```powershell
.\.venv\Scripts\python.exe -m tennis_tracking.app --session d1e747d3c39b402994afc54f077d5c1d
```

### Bekleyen doğrulamalar

- **Vuruş F1'i ölçülmedi.** `scripts/evaluate.py` elle incelenmiş bir referans
  ister; 32 adayın hangilerinin gerçek vuruş olduğu henüz incelenmedi.
- `valid` bölümü **aynı kayıttan** geldiği için genellenebilirlik kanıtı
  değildir; üçüncü bağımsız kayıt hâlâ eksik.
- `test` bölümünün (166 kare, farklı kayıt) etiketleri yok; gerçek tutulmuş
  ölçüm için etiketlenmeli.

## Doğrulama kaydı — 12 Kasım 2026

### Donanım yazılımı derlemesi

- PlatformIO 6.2.0 kuruldu; `espressif32@6.10.0` ve `esp32dev` hedefi ile
  `.\.venv\Scripts\python.exe -m platformio run -d firmware` **başarıyla tamamlandı**.
- Çıktı: `firmware/.pio/build/esp32dev/firmware.bin` ve `firmware.elf`.
- Kaynak kullanımı: RAM %6.7 (22.016 / 327.680 bayt), Flash %23.4 (307.273 / 1.310.720 bayt).
- Eylül ayındaki ArduinoJson 7 proxy hatası mevcut kaynakta zaten giderilmiş durumda;
  `JsonObjectConst` okuması derlendi. **Kart yazılımı artık derleme açısından doğrulanmıştır.**
- Derleme süresi ilk kurulumda yaklaşık 14 dakika sürdü (araç zinciri indirmesi dahil).

### Bilgisayar tarafı protokol sözleşmesi

- `tests/test_hardware_protocol.py` eklendi: `firmware/src/main.cpp` içindeki
  `receiveLine()` doğrulama mantığının Python karşılığı. Kart bağlanmadan önce
  özet paketinin kart tarafından kabul edileceğini kanıtlar.
- Kapsanan durumlar: sürüm, sayaç tutarlılığı (FH+BH+belirsiz=toplam), reviewed ve
  localized sınırları, isabet oranı aralığı (0-100), negatif hız, eksik alan, bozuk satır.
- Toplam test sayısı 74'e çıktı (64 + 10), Ruff denetimi temiz.

### Gerçek video ile yapılan saha ölçümü

- Üç video adayı sisteme yüklendi ve ölçüldü:
  - 480p, oyuncu kadrajda yok: **0 vuruş adayı**, reddedildi.
  - 1080p, kamera eğik: 41 aday, yalnızca 13'ünde duvar konumu bulundu, güvenilmez.
  - 1080p/24fps, sahne değişimi var: bölünmeden önce 189 aday ancak **0 duvar konumu**.
- Sahne değişimleri `scripts/split_video.py` ile tespit edilip 30 saniyelik kliplere
  bölündü (ses korunarak). Kliplerden birinde: top tespiti **%92,2**, 13 vuruş adayı,
  **12'sinde duvar konumu (%92)**, ortalama yaklaşma hızı 30,4 km/sa.
- **Not:** Bu değerler tek bir klibin ölçümüdür, saha başarı iddiası değildir.
  Tam incelenmiş referans, oturum düzeyinde ayrım ve 100+ vuruşluk test kümesi hâlâ eksiktir.

## Yapılan yazılım kontrolleri

- Windows, Python 3.11.9: sanal ortam ve uygulama bağımlılıkları kuruldu; `pip check` temiz.
- Pytest tam paketi: **38 test geçti**. Bu çalıştırmadan sonra eklenen stereo ses ve telefon dönüklüğü dahil hedefli 12 ve 11 testlik çalıştırmalar da geçti. Son ekrandaki değişiklikler bu hedefli çalıştırmada kapsandı.
- Ruff denetimi ve Python bytecode derlemesi temiz.
- Sentetik örnekle uygulama açıldı, ekran görüntüsü incelendi; video, temel kartlar ve grafikler görüntülendi. Bu örnek gerçek saha verisi değildir.
- Gerçek resmi MediaPipe Lite modeli indirildi, SHA256 kontrol edildi ve boş kare testiyle yüklendi.
- Sentetik MP4'ün içe alınması, değişken kare zamanları, döndürülmüş önizleme, stereo ses, elle düzeltme, geçmiş ve işaretlenmiş MP4 çıktısı sınandı.
- Veri etiketleyicisinin COCO çıktısı ve aynı videonun train/valid/test bölümlerine dağılmasının reddi test edildi.

## Bekleyen doğrulamalar

- Kullanıcıya ait tenis duvarı videosu olmadığı için otomatik vuruş sayısı, tür, hedef isabeti veya yaklaşma hızı için saha başarısı ölçülmedi.
- RF-DETR Nano modeli kullanıcının görüntüleriyle henüz eğitilmedi; isteğe bağlı model bağımlılığı mevcut temel ortama kurulmadı.
- Bağlı ESP32/OLED/COM portu bulunmadı. Kullanıcının isteğiyle donanım testleri şimdilik durduruldu.
- İlk PlatformIO derleme denemesi ArduinoJson 7 proxy karşılaştırmasında hata verdi. Kaynak, sabit `JsonObjectConst` okumasına çevrildi. **12 Kasım 2026'da derleme tekrar çalıştırıldı ve başarılı oldu** (bkz. yukarıdaki kayıt). Kart yazılımının **fiziksel çalışması ve ekran testi hâlâ doğrulanmamıştır.**

## Saha kabulü için uygulanacak deney

1. Farklı gün ve ışıklarda, kalibrasyonu kaydedilmiş en az üç gerçek çekim oturumu topla.
2. Test oturumunda en az 100 vuruşu videodan elle işaretle ve referansı bağımsız gözden geçir.
3. Eğitim/test ayrımı oturum düzeyinde olsun; test videolarını eşik ayarı için kullanma.
4. `scripts/evaluate.py` ile raket ve duvar teması F1, sınıflandırma kapsaması/doğruluğu ve isabet konumu hatasını raporla.
5. Hız doğruluğu için bağımsız referans yoksa başarı iddiasında bulunma; sonuç yalnızca yaklaşma hızı tahmini olarak kalır.
6. Donanım testleri tekrar kapsamdayken `docs/DONANIM.md` içindeki fiziksel kontrol adımlarını uygula.
