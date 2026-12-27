"""Ev fiyatı tahmini: Linear Regression, Ridge ve Random Forest karşılaştırması.

Çalıştırma: python ev_fiyati_tahmini.py
Çıktılar outputs/ klasörüne kaydedilir.
"""

# ============================================================
# 1. Kütüphaneler
# ============================================================
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, cross_val_score, KFold
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, RidgeCV
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.inspection import permutation_importance

# Tablo ve grafiklerin kaydedileceği klasör
os.makedirs("outputs", exist_ok=True)

# ============================================================
# 2. Veriyi yükleme
# ============================================================
# Dosya yanımızda varsa oradan, yoksa internetten okunur
url = "https://raw.githubusercontent.com/ageron/handson-ml2/master/datasets/housing/housing.csv"
ham = pd.read_csv("housing.csv" if os.path.exists("housing.csv") else url)

print("Satır, sütun:", ham.shape)
print(ham.head())

# ============================================================
# 3. Veriyi inceleme
# ============================================================
print("Eksik değer sayısı:")
print(ham.isna().sum())
print("\nTekrarlanan satır:", ham.duplicated().sum())
print("Fiyatı üst sınırda (500.001 $) kesilmiş blok:", (ham["median_house_value"] == 500001).sum())
print(ham.describe().round(2))

# ============================================================
# 4. Özellikleri hazırlama
# ============================================================
def ozellikleri_hazirla(ham):
    """Ham tablodan modelin kullanacağı 8 özelliği üretir."""
    return pd.DataFrame({
        "MedInc":     ham["median_income"],                        # medyan gelir (10.000 $)
        "HouseAge":   ham["housing_median_age"],                   # medyan bina yaşı
        "AveRooms":   ham["total_rooms"] / ham["households"],      # hane başına oda
        "AveBedrms":  ham["total_bedrooms"] / ham["households"],   # hane başına yatak odası
        "Population": ham["population"],                           # blok nüfusu
        "AveOccup":   ham["population"] / ham["households"],       # hane başına kişi
        "Latitude":   ham["latitude"],                             # enlem
        "Longitude":  ham["longitude"],                            # boylam
    })


X = ozellikleri_hazirla(ham)
y = ham["median_house_value"]                                  # hedef: ev değeri ($)
print(X.describe().round(2))

# ============================================================
# 5. Eğitim / test ayrımı
# ============================================================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42)

print("Eğitim:", X_train.shape, " Test:", X_test.shape)

# ============================================================
# 6. Modelleri kurma ve eğitme
# ============================================================
modeller = {
    "Linear Regression": make_pipeline(
        SimpleImputer(strategy="median"), StandardScaler(), LinearRegression()),
    "Ridge": make_pipeline(
        SimpleImputer(strategy="median"), StandardScaler(),
        RidgeCV(alphas=np.logspace(-2, 4, 25))),
    "Random Forest": make_pipeline(
        SimpleImputer(strategy="median"),
        RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1)),
}

tahminler = {}
for ad, model in modeller.items():
    model.fit(X_train, y_train)
    tahminler[ad] = model.predict(X_test)
    print(ad, "eğitildi")

print("Ridge için seçilen alpha:", round(modeller["Ridge"][-1].alpha_, 2))

# ============================================================
# 7. Karşılaştırma tablosu
# ============================================================
def metrikleri_hesapla(gercek, tahmin):
    """MAE, RMSE ve R² değerlerini hesaplar."""
    mae = mean_absolute_error(gercek, tahmin)
    rmse = np.sqrt(mean_squared_error(gercek, tahmin))
    r2 = r2_score(gercek, tahmin)
    return mae, rmse, r2


satirlar = []
for ad, tahmin in tahminler.items():
    mae, rmse, r2 = metrikleri_hesapla(y_test, tahmin)
    satirlar.append({
        "Model": ad,
        "MAE ($)": mae,
        "RMSE ($)": rmse,
        "R² (test)": r2,
        "R² (eğitim)": modeller[ad].score(X_train, y_train),
    })

tablo = pd.DataFrame(satirlar).set_index("Model")
tablo.to_csv("outputs/karsilastirma_tablosu.csv", encoding="utf-8-sig")
print(tablo.round(3).to_string())

# ============================================================
# 8. 5 katlı çapraz doğrulama
# ============================================================
kat = KFold(n_splits=5, shuffle=True, random_state=42)
for ad, model in modeller.items():
    skor = cross_val_score(model, X_train, y_train, cv=kat, scoring="r2")
    print(f"{ad:18s} ortalama R² = {skor.mean():.3f}  (en düşük {skor.min():.3f}, en yüksek {skor.max():.3f})")

# ============================================================
# 9. Gerçek - tahmin grafiği
# ============================================================
fig, eksenler = plt.subplots(1, 3, figsize=(14, 5), sharex=True, sharey=True)
for eksen, (ad, tahmin) in zip(eksenler, tahminler.items()):
    eksen.scatter(y_test / 1000, tahmin / 1000, s=9, alpha=0.25, color="#257de0", linewidths=0)
    eksen.plot([0, 500], [0, 500], color="#191919", linewidth=1.5, linestyle="--")
    eksen.set_title(f"{ad}\nR² = {r2_score(y_test, tahmin):.3f}")
    eksen.set_xlabel("Gerçek değer (bin $)")
    eksen.set_xlim(0, 520)
    eksen.set_ylim(-100, 800)
    eksen.grid(color="#e7e7e7", linewidth=0.7)
    eksen.set_axisbelow(True)
    eksen.spines[["top", "right"]].set_visible(False)
eksenler[0].set_ylabel("Tahmin (bin $)")
eksenler[0].text(495, 535, "kusursuz tahmin", ha="right", fontsize=9)
fig.tight_layout()
fig.savefig("outputs/gercek_tahmin_grafigi.png", dpi=150)
plt.close(fig)

for ad, tahmin in tahminler.items():
    print(ad, "- negatif tahmin:", (tahmin < 0).sum(),
          "- grafiğin dışında kalan:", ((tahmin < -100000) | (tahmin > 800000)).sum())

# ============================================================
# 10. En etkili 5 özellik
# ============================================================
sonuc = permutation_importance(modeller["Random Forest"], X_test, y_test,
                               n_repeats=10, random_state=42, scoring="r2")
onem = pd.Series(sonuc.importances_mean, index=X.columns).sort_values(ascending=False)
ilk5 = onem.head(5)

fig, eksen = plt.subplots(figsize=(8, 3.8))
cubuk = eksen.barh(ilk5.index[::-1], ilk5.values[::-1], color="#257de0", height=0.55)
eksen.bar_label(cubuk, fmt="%.2f", padding=4)
eksen.set_title("Random Forest: en etkili 5 özellik")
eksen.set_xlabel("Özellik karıştırılınca R²'deki düşüş")
eksen.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig("outputs/en_etkili_5_ozellik.png", dpi=150)
plt.close(fig)

print("Bütün özelliklerin önemi:")
print(onem.round(3))
print("\nFiyatla doğrusal korelasyon:")
print(X_train.corrwith(y_train).round(3))

# ============================================================
# 11. Emlak şirketinde kullanım
# ============================================================
rf_tahmin = tahminler["Random Forest"]
yuzde_hata = (rf_tahmin - y_test).abs() / y_test
print(f"Medyan yüzde hata: %{yuzde_hata.median() * 100:.1f}")
print(f"Gerçek değerin ±%20 içinde kalan tahminler: %{(yuzde_hata <= 0.20).mean() * 100:.1f}")

print("\nBitti. Çıktılar outputs/ klasöründe.")
