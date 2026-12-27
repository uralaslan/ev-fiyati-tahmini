# Ev Fiyatı Tahmini (Regresyon)

**Hazırlayan:** Ural Aslan  
**Ders:** Bulut Bilişim ve Yapay Zeka

## Problem
Bir bölgenin medyan ev değerini gelir, konum ve konut bilgilerinden tahmin etmek. Linear Regression, Ridge ve Random Forest modelleri aynı eğitim/test ayrımıyla karşılaştırıldı ve en etkili 5 özellik belirlendi.

## Veri kaynağı
California Housing verisi: 1990 ABD nüfus sayımından 20.640 mahalle bloğu.
- Dosya: [housing.csv](https://raw.githubusercontent.com/ageron/handson-ml2/master/datasets/housing/housing.csv) (bu depoda da var, erişim tarihi: 23.12.2026)
- Asıl kaynak: Pace, R. K. ve Barry, R. (1997). *Sparse Spatial Autoregressions*. Statistics & Probability Letters, 33(3), 291–297.

Veride kişisel bilgi yoktur; satırlar kişileri değil mahalle bloklarını gösterir.

## Çalıştırma adımları

**Google Colab**
1. `ev_fiyati_tahmini.ipynb` dosyasını [Colab](https://colab.research.google.com)'a yükleyin.
2. **Çalışma zamanı > Tümünü çalıştır** seçeneğine basın. Veri internetten otomatik iner.

**Kendi bilgisayarınız**
```bash
pip install -r requirements.txt
python ev_fiyati_tahmini.py
```

Tablo ve grafikler `outputs/` klasörüne kaydedilir.

## Akış şeması
![Akış şeması](docs/akis_semasi.png)

## Sonuçlar

| Model | MAE ($) | RMSE ($) | R² (test) | R² (eğitim) |
|---|---:|---:|---:|---:|
| Linear Regression | 53.356 | 74.551 | 0,576 | 0,613 |
| Ridge | 53.354 | 74.546 | 0,576 | 0,613 |
| **Random Forest** | **32.672** | **50.462** | **0,806** | **0,974** |

En iyi model Random Forest. Fiyatın konum ve gelirle ilişkisi düz bir çizgi olmadığı için doğrusal modeller geride kaldı.

![Gerçek ve tahmin edilen değerler](outputs/gercek_tahmin_grafigi.png)

En etkili 5 özellik: medyan gelir, enlem, boylam, hane başına kişi, bina yaşı.

![En etkili 5 özellik](outputs/en_etkili_5_ozellik.png)

## Emlak şirketinde kullanım
Şirket, yeni bir portföy için ilk fiyat aralığını belirlerken bu modelden yararlanabilir. Fiyatı tahminden çok sapan ilanlar da uzman incelemesine gönderilebilir. Tahminlerin %69,3'ü gerçek değerin ±%20 içinde kaldığı için son kararı uzman vermelidir. Gerçek kullanımdan önce model güncel satış kayıtlarıyla yeniden eğitilmelidir.

## Sınırlılıklar
1. **Eski veri:** Fiyatlar 1990 yılına aittir, bugünkü fiyatlar için doğrudan kullanılamaz.
2. **Kesilmiş fiyatlar:** 965 blokta değer 500.001 dolarda sınırlanmıştır; bu blokların gerçek değeri bilinmiyor.
3. **Kısmi ezberleme:** Random Forest'ın R² değeri eğitimde 0,974, testte 0,806'dır.
4. **Eksik bilgi:** Satırlar tek ev değil mahalle bloğudur; metrekare, kat ve binanın durumu gibi bilgiler yoktur.

## Dosyalar
| Dosya | İçerik |
|---|---|
| `ev_fiyati_tahmini.ipynb` | Açıklamalı not defteri |
| `ev_fiyati_tahmini.py` | Aynı kodun Python dosyası |
| `housing.csv` | Veri |
| `outputs/` | Kodun ürettiği tablo ve grafikler |
| `docs/akis_semasi.png` | Akış şeması |
| `requirements.txt` | Gerekli kütüphaneler |
| `NOTLAR.md` | Çalışma notları |
