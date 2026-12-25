# StyleVision — Fashion-MNIST: CNN ve Aktarım Öğrenmesi Karşılaştırması

FET312 Derin Öğrenme · İstanbul Topkapı Üniversitesi · Dr. Yıldız Karadayı
Ekip: **Youmna Hawaj (22040301162)** · **Fatima Sams ALdien (22040301182)**

**Araştırma sorusu:** Fashion-MNIST veri setinde aktarım öğrenmesi, sıfırdan eğitilen CNN modeline göre özellikle sınırlı eğitim verisi kullanıldığında daha yüksek sınıflandırma performansı sağlar mı?

Dosyalar, yönergedeki adlandırmaya göre her üyenin kendi adı ve numarasıyla adlandırılmıştır.

- Rapor: [`YoumnaHawaj_22040301162_StyleVision_FET312_ProjectReport.pdf`](YoumnaHawaj_22040301162_StyleVision_FET312_ProjectReport.pdf) · [`FatimaSamsALdien_22040301182_StyleVision_FET312_ProjectReport.pdf`](FatimaSamsALdien_22040301182_StyleVision_FET312_ProjectReport.pdf) (aynı ortak rapor)
- Sunum (PowerPoint): [`YoumnaHawaj_22040301162_StyleVision_FET312_Presentation.pptx`](YoumnaHawaj_22040301162_StyleVision_FET312_Presentation.pptx) · [`FatimaSamsALdien_22040301182_StyleVision_FET312_Presentation.pptx`](FatimaSamsALdien_22040301182_StyleVision_FET312_Presentation.pptx) (aynı ortak sunum)
- Sunum videosu (MP4): `YoumnaHawaj_22040301162_StyleVision_FET312_Presentation.mp4`
- YouTube: <YouTube bağlantısı eklenecek>

## Depo içeriği

| Dosya | İçerik | Yazan |
|---|---|---|
| `YoumnaHawaj_22040301162_StyleVision_FET312_1.ipynb` | Veri, kaydedilmiş bölünme, veri keşfi, çoğunluk ve MLP temel modelleri, A modeli (CNN), öğrenme oranı ayarı, %25/%100 × 3 tohum, test ve hata analizi | Youmna Hawaj |
| `FatimaSamsALdien_22040301182_StyleVision_FET312_2.ipynb` | B modeli: ImageNet ön eğitimli ResNet-18, B1 (yalnızca başlık), B2 (layer4 + başlık), B3 (tüm ağ), öğrenme oranı denemeleri, 18 çalıştırma, kilitli tek seferlik test, hata analizi, ortak karşılaştırma tablosu | Fatima Sams ALdien |
| `YoumnaHawaj_22040301162_StyleVision_FET312_1.py`, `FatimaSamsALdien_22040301182_StyleVision_FET312_2.py` | Not defterlerinin Python karşılıkları | Youmna Hawaj, Fatima Sams ALdien |
| `…_ProjectReport.pdf`, `…_Presentation.pptx` | Ortak rapor ve PowerPoint sunumu (konuşmacı notlarında anlatım metni), her üyenin adıyla birer kopya | Ekip |
| `data/` | Kullanılan veri seti: Fashion-MNIST ham dosyaları ve ortak bölünme `dataset_indices.npz` | |
| `requirements.txt` | Kütüphane sürümleri | |

## Veri seti (depoda)

Fashion-MNIST — Zalando Research, MIT lisansı: https://github.com/zalandoresearch/fashion-mnist (makale: arXiv:1708.07747).

```
data/
├── FashionMNIST/raw/          ← resmî dosyalar (.gz), Zalando deposundakilerle bayt bayt aynı
│   ├── train-images-idx3-ubyte.gz.part1 / .part2   (GitHub’ın 25 MB web sınırı nedeniyle iki parça)
│   ├── train-labels-idx1-ubyte.gz
│   └── t10k-images-idx3-ubyte.gz    t10k-labels-idx1-ubyte.gz
└── dataset_indices.npz        ← ortak bölünme (train_indices 54.000, val_indices 6.000, train_25_indices 13.500)
```

Açılmış dosyaların SHA256 özetleri (not defterlerinin `split_manifest.json` kaydıyla aynı):
`train-images` c59f468a…, `train-labels` bad3541b…, `t10k-images` 5b4141f0…, `t10k-labels` 0402a96d….

Önce iki parçayı birleştirin, sonra `.gz` dosyalarını torchvision’ın beklediği biçimde açın (internet gerekmez, yerel dosyalar kullanılır):

```python
from pathlib import Path
raw = Path("data/FashionMNIST/raw")
parts = [raw / "train-images-idx3-ubyte.gz.part1", raw / "train-images-idx3-ubyte.gz.part2"]
(raw / "train-images-idx3-ubyte.gz").write_bytes(b"".join(p.read_bytes() for p in parts))
# SHA256 (birleşik .gz): 3aede38d61863908ad78613f6a32ed271626dd12800ba2636569512369268a84

from torchvision import datasets
datasets.FashionMNIST("data", train=True, download=True)
datasets.FashionMNIST("data", train=False, download=True)
```

Bölünme, Model A’nın kodu ile (katmanlı `train_test_split`, `random_state=42`) bir kez oluşturulmuştur. Depodaki
`dataset_indices.npz`, Drive’daki özgün dosyayla aynı indeksleri içerir (dizilerin int64 SHA256 özetleri: train a616f6aa…,
val 2c18d164…, train_25 e34d72da…); dosya özeti, zip zaman damgası nedeniyle özgün dosyanınkinden (85fa3103…) farklı olabilir.
Resmî 10.000 görüntülük test kümesi değiştirilmeden kullanılır.

## Klasör yapısı (Google Drive / yerel)

```
Derin Öğrenme/StyleVision/
├── Youmna/
│   ├── 01_Dataset/data/FashionMNIST/raw/   ← torchvision dosyaları
│   ├── 01_Dataset/dataset_indices.npz      ← ortak bölünme
│   ├── 02_…12_ (A'nın kayıtlı çalıştırmaları)
│   └── Model_A_Final/                       ← not defteri 1'in çıktıları
└── Fatima/Model_B_Final/                    ← not defteri 2 ve çıktıları
```

## Çalıştırma

1. Google Colab'da not defterini açın ve Drive'ı bağlayın; proje klasörü `MyDrive/Derin Öğrenme/StyleVision/` (boşluklu) olmalıdır.
   Depodan başlamak için: `data/` klasörünü `Youmna/01_Dataset/` altına koyun (`data/FashionMNIST/raw` ve `dataset_indices.npz`)
   ve yukarıdaki komutla `.gz` dosyalarını açın. Yerel Jupyter için `STYLEVISION_DIR` ortam değişkenini proje klasörüne ayarlayın.
2. **Not defteri 1 (A):** Runtime → Run all (GPU gerekmez). `RUN_MODE = "reuse"` kayıtlı çalıştırmalardan tüm tablo ve şekilleri yeniden üretir; `"train"` eksik çalıştırmaları ayrı bir klasöre yeniden eğitir.
3. **Not defteri 2 (B):** Runtime → Change runtime type → GPU, sonra Run all. Biten çalıştırmalar yeniden kullanılır, yarıda kalanlar son epoch'tan devam eder. Test yalnızca 18 çalıştırma bitip `FINAL_CONFIGS_LOCKED = True` yapıldığında bir kez değerlendirilir.

## Deney ayarları

| | A: CNN (sıfırdan) | B: ResNet-18 (IMAGENET1K_V1) |
|---|---|---|
| Girdi | 3×96×96, gri kanal 3 kez, ImageNet ortalama/std | aynı |
| Veri artırma (yalnızca eğitim) | yatay çevirme 0,5; döndürme ±10° | aynı |
| Eğitilebilir parametre | 153.962 | B1 5.130 · B2 8.398.858 · B3 11.181.642 |
| Optimizasyon | Adam, 1e-3 | B1 1e-3, B2 1e-4, B3 1e-4 |
| Bütçe | ≤30 epoch, erken durdurma sabır 5 | B1 ≤10; B2/B3 B1'in üzerine ≤20 |
| Seçim | en yüksek doğrulama doğruluğu (eşitlikte kayıp) | aynı |
| Tohumlar | 42, 123, 2026 | aynı |
| Veri | %25 (13.500) ve %100 (54.000) | aynı |

Öğrenme oranları yalnızca doğrulama kümesiyle seçilmiştir. Ön eğitimli ağırlıklar: https://download.pytorch.org/models/resnet18-f37072fd.pth (torchvision, SHA256 denetlenir).

## Kaynaklar
[1] H. Xiao, K. Rasul, R. Vollgraf, Fashion-MNIST, arXiv:1708.07747, 2017. [2] K. He et al., Deep Residual Learning for Image Recognition, CVPR 2016. [3] torchvision resnet18 belgeleri.
