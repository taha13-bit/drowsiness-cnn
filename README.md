# CNN Tabanlı Uyku / Yorgunluk Tespiti

Uygulamalı Yapay Sinir Ağları dersi projesi.

## Sistem

```
Webcam -> yüz bul (Haar) -> göz bölgesi -> Göz CNN'i  (Open / Closed)
                         -> ağız bölgesi -> Ağız CNN'i (no_yawn / yawn)
       -> zaman penceresi (PERCLOS, ardışık kapalı göz süresi)
       -> durum: UYANIK / ESNEME / UYKULU + sesli alarm
```

Üç durum iki ayrı CNN'in çıktısı ve zaman kuralıyla üretilir. Veri setinde göz kırpıntıları
ile yüz kırpıntıları ayrı olduğu için tek bir 3 sınıflı model yerine iki küçük model kullanıldı.

## Kurulum (bir kez)

```
py -m pip install keras torch numpy pillow scikit-learn matplotlib opencv-python
```

## Veri seti

Kaggle: https://www.kaggle.com/datasets/serenaraju/yawn-eye-dataset-new
(Kaggle hesabı gerekir). İndirilen zip'i bu klasörde `data` içine açın.
`data` altında `train` ve `test` klasörleri, onların içinde `Closed`, `Open`, `yawn`, `no_yawn`
klasörleri bulunmalı (iç içe bir klasör daha olması sorun değil, script kendisi bulur).

## Eğitim

```
py train.py --data data --quick          # tek deney (Adam), ~20 dk, her şey çalışıyor mu kontrol
py train.py --data data                  # tam deney tablosu (CPU'da 30-60 dk)
```

Çıktılar `results/` klasörüne yazılır:
- `sonuclar.csv`: tüm deneylerin tablosu (sunuma doğrudan konur)
- `*_egitim.png`: loss/accuracy grafikleri (overfitting kanıtı)
- `*_confusion_matrix.png`, `*_rapor.txt`: en iyi modelin test sonuçları
- `eye_model.keras`, `mouth_model.keras`: demo için modeller

En iyi model **doğrulama** setine göre seçilir, test setine bakılarak seçilmez.

## Deney tablosu (derslerle eşleşme)

| Deney | Ders konusu |
|---|---|
| Adam / SGD / RMSProp | Optimizasyon algoritmaları |
| Dropout 0.5 / yok | Regularization 1: Dropout |
| EarlyStopping (patience=5) | Regularization 2: Early Stopping |
| Augmentation var / yok | Regularization 3: Data Augmentation |
| L2 = 1e-4 | Regularization 4: L1/L2 |
| Sıfırdan CNN / MobileNetV2 | Transfer learning karşılaştırması |
| batch=32, epoch=25, lr | Hiper-parametreler |
| Softmax çıkış, ReLU gizli | Aktivasyon fonksiyonu seçimi |

## Canlı demo

```
py demo.py
```
`q` ile çıkılır. Kamera aydınlık ve yüz karşıdan görünür olmalı.
Gözler 1.5 sn kapalı kalırsa ya da son 5 sn'nin yarısından fazlası kapalıysa UYKULU + alarm.

## Kendi testiniz (önemli)

Kaggle test seti, eğitimle aynı kişilerin kareleri içerebilir (veri sızıntısı), bu yüzden
doğruluk olduğundan yüksek çıkabilir. Dürüst ölçüm için ekip arkadaşlarınızla kayıt alın:

```
py demo.py --label uyanik --log kendi_test.csv     # 30 sn normal bak, q
py demo.py --label uykulu --log kendi_test.csv     # 30 sn gözleri kapalı tut, q
py demo.py --label esneme --log kendi_test.csv     # esneyin, q
py own_report.py kendi_test.csv
```
Farklı kişilerle ve farklı ışıkta tekrarlayın.

## Bilinen sınırlar (sunumda söyleyin)
- Yüz bulma Haar cascade ile yapılıyor, yandan bakışta ve gözlükte zayıf.
- Göz kırpıntıları dar kesim olduğu için canlı demoda göz bölgesi kutusu veri setinden biraz farklıdır;
  gerekirse `--eye-thr` ile eşik ayarlanır.
- Gece/kızılötesi kamera için ayrıca veri gerekir.

## Birden fazla kisiyle veri toplama (genelleme icin)
```
py collect.py --person taha       # once 1 (gozler acik) ile baslayin, sonra 2, 3, 4
py collect.py --person ayse       # her arkadas kendi adiyla kayit yapar
py train.py --data "<kaggle klasoru>" --extra own_data --quick
py train.py --data "<kaggle klasoru>" --extra own_data --holdout ayse --quick   # ayse'yi HIC gormeden test
```
`--holdout` modelin hic gormedigi kisi uzerindeki durust sonucunu verir (sunumda kullanin).
