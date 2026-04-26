import numpy as np

print("\n" + "="*50)
print("SPAM RESIDUALS (FARK) GÖRSELLEŞTİRME DEMOSU")
print("="*50 + "\n")

# 3x3 boyutunda çok basit yapay bir resim (matris) yaratalım.
img = np.array([
    [10, 20, 30],
    [40, 50, 60],
    [70, 80, 90]
])

print("--- 0. ORİJİNAL RESİM MATRİSİ ---")
print(img)
print("\n")

# ------------------------------------------------------------------
# 1. YATAY (HORIZONTAL) KONTROL : Kendisi eksi sağındaki
# Formül: img[:, :-1] - img[:, 1:]
# ------------------------------------------------------------------
ust_sol_kisim = img[:, :-1]
ust_sag_kisim = img[:, 1:]

print("--- 1. YATAY (HORIZONTAL) FARK ---")
print("ADIM A) `img[:, :-1]` -> En sağ sütunu at (Bize sadece 'Sol Pikseller' kalsın):")
print(ust_sol_kisim)
print("\nADIM B) `img[:, 1:]`  -> En sol sütunu at (Bize sadece 'Sağ Pikseller' kalsın):")
print(ust_sag_kisim)
print("\nADIM C) Sol Pikseller - Sağ Pikseller (İki tabloyu birbirinden çıkar):")
print(ust_sol_kisim - ust_sag_kisim)
print("DİKKAT: (10-20 = -10), (20-30 = -10), (40-50 = -10) vb. tek hamlede çözüldü!\n\n")

# ------------------------------------------------------------------
# 2. DİKEY (VERTICAL) KONTROL : Kendisi eksi altındaki
# Formül: img[:-1, :] - img[1:, :]
# ------------------------------------------------------------------
ust_satirlar = img[:-1, :]
alt_satirlar = img[1:, :]

print("--- 2. DİKEY (VERTICAL) FARK ---")
print("ADIM A) `img[:-1, :]` -> En alt satırı at (Bize sadece 'Üstteki Pikseller' kalsın):")
print(ust_satirlar)
print("\nADIM B) `img[1:, :]`  -> En üst satırı at (Bize sadece 'Alttaki Pikseller' kalsın):")
print(alt_satirlar)
print("\nADIM C) Üst Pikseller - Alt Pikseller:")
print(ust_satirlar - alt_satirlar)
print("DİKKAT: (10-40 = -30), (20-50 = -30) vb. tek hamlede çözüldü!\n")

print("="*50)
print("İşte steganografi programın bu yüzden NumPy Slicing kullanıyor.")
print("Bunu koca bir 1000x1000 resme uyarlarsan, saniyede milyarlarca hesap yapar!")
print("="*50 + "\n")

# ------------------------------------------------------------------
# 3. KESME / SINIRLANDIRMA (np.clip) KONTROLÜ
# Formül: np.clip(residuals, -T, +T)
# ------------------------------------------------------------------
T = 15  # Diyelim ki Threshold (Eşik) değerimiz 15 olsun
dikey_fark = ust_satirlar - alt_satirlar

print("--- 3. EŞİK(THRESHOLD) VE KIRPMA (np.clip) ---")
print("ADIM A) Kırpılmadan Önceki Doğal Dikey Fark Matrisi (Büyük sayılar var):")
print(dikey_fark)

print(f"\nLimitlerimiz: Minimum -{T}, Maksimum +{T} olacak")
print("ADIM B) `np.clip(matris, -15, 15)` Uygulandıktan Sonraki Yeni Matris:")
print(np.clip(dikey_fark, -T, T))

print("\nDİKKAT:")
print("Az önceki matristeki '-30' gibi devasa farklar, bizim limitimiz 15 olduğu için")
print("sınırı aşamadı ve zorla '-15' e kırpıldı (Truncation / Budama).")
print("Steganografi veri gizlerken -30 gibi devasa oynamalar yapmaz, sadece +1 / -1 yapar.")
print("Analiz yaparken bu devasa doğal çizgilerin (örneğin saçın bittiği yüzün başladığı siyah-beyaz zıtlık)")
print("kafamızı karıştırmaması için onları böyle budayıp devreden çıkarırız!\n")
