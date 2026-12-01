# CNN Tabanlı Sürücü Uyku ve Telefon Tespiti

Uygulamalı Yapay Sinir Ağları dersi projesi.

Kameradan sürücüyü izler ve üç durumdan birini söyler:

| Durum | Ne zaman | Alarm |
|---|---|---|
| UYANIK | Gözler açık, telefon yok | Yok |
| UYKULU | Göz kapağı kapanınca (yaklaşık 0.25 sn) | Sesli alarm, göz açılınca hemen kesilir |
| TELEFON | Telefon kadraja girince (göz açık ya da kapalı fark etmez) | Sesli alarm, telefon çekilince kesilir |

## Sistem

```
Webcam -> MediaPipe Face Landmarker (yüzün 478 noktası) -> göz kapanma derecesi -> süre kuralı -> UYANIK / UYKULU
       -> YOLO (önceden eğitilmiş CNN dedektörü, "cell phone")                  -> TELEFON
```

- **Ana demo (`demo_arac.py`):** Arabalardaki sürücü takip sistemleri gibi yüz noktalarını izler,
  göz kapağının kapanma derecesini her karede ölçer. Kişiye özel eğitim gerekmez; farklı yüzlerde çalışacak şekilde tasarlanmıştır, ancak sınırlı sayıda kişide denenmiştir.
- **Telefon tespiti:** COCO üzerinde önceden eğitilmiş YOLO nano modeli (transfer öğrenme mantığı).
- **Göz CNN'i (`train.py`, `demo.py`):** Kaggle ve kendi verimizle eğittiğimiz küçük CNN.
  Ders kapsamındaki deneyler (optimizer, dropout, augmentation, L2, MobileNetV2) bu modelle yapılır.

## Kurulum (bir kez)

```
py -m pip install keras torch numpy pillow scikit-learn matplotlib "opencv-python<5" ultralytics
py -m pip install mediapipe --no-deps
py -m pip install absl-py flatbuffers certifi
```

`--no-deps` önemlidir: mediapipe'ın OpenCV'yi yeniden kurup mevcut OpenCV 4'ü bozmasını engeller.

## Canlı demo

```
py demo_arac.py
```

İlk çalıştırmada yüz modeli (`face_landmarker.task`) ve YOLO ağırlığı (~5 MB) otomatik indirilir.

Tuşlar: `q` çıkış, `a/z` göz eşiği, `s/x` telefon eşiği.
Ekranda yüzün etrafında köşeli çerçeve, gözlerin etrafında yeşil kareler görünür.
Alt satır `kapanma`, `EAR` ve `telefon` değerlerini gösterir.

Seçenekler: `--closed-secs 0.15` (daha hızlı tepki), `--eye-thr 0.5`, `--phone-conf 0.20`, `--no-phone`.

CNN tabanlı eski demo: `py demo.py`

## Veri seti

Kaggle: https://www.kaggle.com/datasets/serenaraju/yawn-eye-dataset-new
`train` ve `test` klasörlerinde `Closed`, `Open` klasörleri olmalı (iç içe klasör sorun değil).
Veri seti repoya eklenmemiştir.

## Eğitim (göz CNN'i)

```
py train.py --data "$HOME\Downloads\archive" --quick                          # tek deney (Adam)
py train.py --data "$HOME\Downloads\archive" --epochs 15 --out results_deney  # tam deney tablosu
```

Çıktılar `results/`: `sonuclar.csv`, `*_egitim.png`, `*_confusion_matrix.png`, `eye_model.keras`.

## Kendi kameranızdan göz verisi

```
py collect.py --person kisi1     # önce 1 (gözler açık), sonra 2 (gözler kapalı)
```

Her kişi kendi adıyla kayıt yapar. Yüz görüntüleri kişiseldir, repoya eklenmez (`.gitignore`).
`--holdout kisi2` ile o kişi eğitime katılmadan test edilir (en dürüst ölçüm).

## Bilinen sınırlar

- Öğrenci prototipidir, güvenlik amaçlı kullanıma uygun değildir.
- Telefon kameranın görüş alanının dışındaysa, çok küçükse ya da elle kapanmışsa tespit edilemez.
- Gözlük, güçlü yansıma, yandan bakış ve çok düşük ışıkta göz kapanma ölçümü zayıflar.
- Doğal olarak kısık gözlü kişilerde `a/z` ile göz eşiği ayarlanması gerekebilir.
- Gece / kızılötesi kamera için ayrıca test gerekir.
