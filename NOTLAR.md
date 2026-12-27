# Notlar

## Ne denedim?
Kaliforniya ev fiyatı verisinde Linear Regression, Ridge ve Random Forest modellerini karşılaştırdım. Kodu hazırlarken yapay zekâ aracı (Claude) kullandım. Ayarların etkisini görmek için araçla birkaç deneme yapıldı. Random Forest'ta ağaç sayısı 200'den 10'a inince R² 0,806'dan 0,783'e düştü. Ağaç derinliği 5 ile sınırlanınca R² 0,647 oldu.

## Ne yanlış gitti?
Başta projenin ne işe yaradığını anlamadım. Veride yatak odası sütununda 207 eksik değer vardı. Doğrusal modeller 15 mahalle için negatif fiyat tahmin etti, bu gerçekte mümkün değil. En etkili özellik gelir çıktığı halde, gelir sütunu silinip model yeniden eğitilince R² düşmedi, 0,822 oldu.

## Nasıl düzelttim?
Projenin mantığını yapay zekâ aracına daha basit anlattırdım. Eksik değerler, eğitim verisinin medyanıyla dolduruldu. Negatif tahminler Random Forest'ta görülmedi. Gelir sonucunun nedeni, modelin benzer bilgiyi konum gibi diğer özelliklerden öğrenebilmesi olabilir.

## Ne öğrendim?
Modelleri adil karşılaştırmak için hepsini aynı test verisiyle denemek gerekiyor. Ev fiyatı düz bir formüle uymadığı için Random Forest daha iyi sonuç verdi.
