# Steganalysis Presentation Cheat Sheet

Bu belge, sunum sırasında HUGO ve SPAM algoritmalarını hem teorik/matematiksel hem de akıcı bir İngilizce ile anlatabilmen için bir hazırlık rehberidir.

## 1. The Concept of HUGO (Highly Undetectable steGO)

**Matematiksel/Teorik Temel:** Normal steganografi algoritmaları LSB (Least Significant Bit) yöntemiyle resmi dümdüz değiştirir. HUGO ise bir "Distortion Function" (Bozulma Fonksiyonu) kullanır. Amacı, veri gizlerken yüksek frekanslı (karmaşık/dokulu) alanları seçerek, resmin genel zıtlıklarını ve piksellerin istatistiksel bağımlılıklarını (statistical dependencies) korumaktır.

**Sunumda Söyleyebileceğin İngilizce Cümle (Casual & Academic):**
> *"Unlike traditional steganography that hides data uniformly, HUGO is content-aware. It specifically targets highly textured or complex regions in the image. Statistically, it minimizes a distortion function, making sure that the hidden data looks just like natural image noise. This makes it almost invisible to standard statistical tests."*

---

## 2. SPAM Features (Subtractive Pixel Adjacency Matrix)

**Matematiksel/Teorik Temel:** Görüntünün tamamına bakmak yerine, pikseller arasındaki farklılıklara bakılır. $\Delta X = X_{i,j} - X_{i, j+1}$ gibi işlemlerle elde edilen matrislere *Residual Matrix* (Fark Haritası) denir. Steganografi, orijinal resmin bu uyumlu fark dağılımını bozar. 

**Sunumda Söyleyebileceğin İngilizce Cümle (Casual & Academic):**
> *"To catch HUGO, we can't look at the image pixels directly. Instead, we compute the 'Residuals' – which are the differences between adjacent pixels. We calculate these residuals in four directions: horizontal, vertical, and diagonals. Steganography disrupts the natural, smooth transitions between pixels, and these residual matrices capture those tiny localized anomalies."*

---

## 3. Markov Chains (Markov Zincirleri) ve Olasılık

**Matematiksel/Teorik Temel:** SPAM, piksellerin bir noktadan diğerine geçerken nasıl değiştiğini modellemek için **Markov Chains** (Markov Zincirleri) kullanır. `spam_order=1` demek, "1. derece (first-order) geçiş olasılıklarını (transition probabilities) hesaplıyoruz" demektir. Yani; elimizde bir piksel farkı (diyelim ki +1) varken, hemen yanındaki farkın (+2) olma ihtimali nedir? Steganografi bu olasılık matrisini (transition matrix) tamamen bozar.

**Sunumda Söyleyebileceğin İngilizce Cümle (Casual & Academic):**
> *"Once we have the residuals, we model them using a First-Order Markov Chain. In simple terms, we calculate the 'transition probability' – meaning, if a pixel difference is X, what is the probability that the next adjacent difference is Y? A natural image has predictable transition patterns. However, hidden data injects randomness, which drastically alters these probability distributions."*

---

## 4. The Parameter "T" (Threshold / np.clip)

**Matematiksel/Teorik Temel:** Eğer Markov matrisini -255 ve +255 arasındaki tüm ihtimallere göre kursaydık eldeki matris $511 \times 511$ boyutunda devasa bir şey olurdu. Bunun yerine steganografinin oluşturduğu değişimin genellikle çok küçük ($\pm1, \pm2$) olduğunu biliyoruz. Bu yüzden $T=3$ gibi bir limit (Threshold) koyup büyük farkları (resimdeki gerçek objelerin kenarlarını) budarız (Truncation). `np.clip` fonksiyonu tam olarak bunu yapar.

**Sunumda Söyleyebileceğin İngilizce Cümle (Casual & Academic):**
> *"To make our model efficient and focused, we apply a truncation threshold, denoted as 'T'. During coding, we use the `np.clip` function for this. If we set T=3, we limit all pixel differences to be strictly between -3 and +3. Why? Because we want to ignore massive, natural edges in the image – like a black building against a white sky – and strictly focus on the tiny, subtle perturbations caused by steganography. This significantly reduces our feature space size while boosting accuracy."*

# Steganalysis Presentation Cheat Sheet

Bu belge, sunum sırasında HUGO ve SPAM algoritmalarını hem teorik/matematiksel hem de akıcı bir İngilizce ile anlatabilmen için bir hazırlık rehberidir.

## 1. The Concept of HUGO (Highly Undetectable steGO)

**Matematiksel/Teorik Temel:** Normal steganografi algoritmaları LSB (Least Significant Bit) yöntemiyle resmi dümdüz değiştirir. HUGO ise bir "Distortion Function" (Bozulma Fonksiyonu) kullanır. Amacı, veri gizlerken yüksek frekanslı (karmaşık/dokulu) alanları seçerek, resmin genel zıtlıklarını ve piksellerin istatistiksel bağımlılıklarını (statistical dependencies) korumaktır.

**Sunumda Söyleyebileceğin İngilizce Cümle (Casual & Academic):**
> *"Unlike traditional steganography that hides data uniformly, HUGO is content-aware. It specifically targets highly textured or complex regions in the image. Statistically, it minimizes a distortion function, making sure that the hidden data looks just like natural image noise. This makes it almost invisible to standard statistical tests."*

---

## 2. SPAM Features (Subtractive Pixel Adjacency Matrix)

**Matematiksel/Teorik Temel:** Görüntünün tamamına bakmak yerine, pikseller arasındaki farklılıklara bakılır. $\Delta X = X_{i,j} - X_{i, j+1}$ gibi işlemlerle elde edilen matrislere *Residual Matrix* (Fark Haritası) denir. Steganografi, orijinal resmin bu uyumlu fark dağılımını bozar. 

**Sunumda Söyleyebileceğin İngilizce Cümle (Casual & Academic):**
> *"To catch HUGO, we can't look at the image pixels directly. Instead, we compute the 'Residuals' – which are the differences between adjacent pixels. We calculate these residuals in four directions: horizontal, vertical, and diagonals. Steganography disrupts the natural, smooth transitions between pixels, and these residual matrices capture those tiny localized anomalies."*

---

## 3. Markov Chains (Markov Zincirleri) ve Olasılık

**Matematiksel/Teorik Temel:** SPAM, piksellerin bir noktadan diğerine geçerken nasıl değiştiğini modellemek için **Markov Chains** (Markov Zincirleri) kullanır. `spam_order=1` demek, "1. derece (first-order) geçiş olasılıklarını (transition probabilities) hesaplıyoruz" demektir. Yani; elimizde bir piksel farkı (diyelim ki +1) varken, hemen yanındaki farkın (+2) olma ihtimali nedir? Steganografi bu olasılık matrisini (transition matrix) tamamen bozar.

**Sunumda Söyleyebileceğin İngilizce Cümle (Casual & Academic):**
> *"Once we have the residuals, we model them using a First-Order Markov Chain. In simple terms, we calculate the 'transition probability' – meaning, if a pixel difference is X, what is the probability that the next adjacent difference is Y? A natural image has predictable transition patterns. However, hidden data injects randomness, which drastically alters these probability distributions."*

---

## 4. The Parameter "T" (Threshold / np.clip)

**Matematiksel/Teorik Temel:** Eğer Markov matrisini -255 ve +255 arasındaki tüm ihtimallere göre kursaydık eldeki matris $511 \times 511$ boyutunda devasa bir şey olurdu. Bunun yerine steganografinin oluşturduğu değişimin genellikle çok küçük ($\pm1, \pm2$) olduğunu biliyoruz. Bu yüzden $T=3$ gibi bir limit (Threshold) koyup büyük farkları (resimdeki gerçek objelerin kenarlarını) budarız (Truncation). `np.clip` fonksiyonu tam olarak bunu yapar.

**Sunumda Söyleyebileceğin İngilizce Cümle (Casual & Academic):**
> *"To make our model efficient and focused, we apply a truncation threshold, denoted as 'T'. During coding, we use the `np.clip` function for this. If we set T=3, we limit all pixel differences to be strictly between -3 and +3. Why? Because we want to ignore massive, natural edges in the image – like a black building against a white sky – and strictly focus on the tiny, subtle perturbations caused by steganography. This significantly reduces our feature space size while boosting accuracy."*

---

## 5. Fast Computation via Array Slicing (Vektörizasyon ve Matris Kaydırma)

**Matematiksel/Teorik Temel:** SPAM artıklarını (residuals) hesaplarken, resmi piksel piksel gezen yavaş `for` döngüleri kullanmak (özellikle devasa HD resimlerde) çok verimsizdir. Bunun yerine "Vectorized Array Slicing" (Matris Parçalama/Kaydırma) kullanılır. Resmin kendisini 1 piksel sağa, sola veya aşağı kaydırılmış kopyalarıyla üst üste koyup tek seferde çıkararak milyarlarca işlemi saliseler içinde yaparız. Programlamada bu kod `img[:, :-1] - img[:, 1:]` olarak geçer.

**Sunumda Söyleyebileceğin İngilizce Cümle (Casual & Academic):**
> *"Calculating these residuals using standard loops pixel-by-pixel is computationally expensive. To optimize this, we utilize a technique called 'Vectorized Array Slicing'. Instead of scanning the image sequentially, we virtually shift the entire image matrix by one pixel—horizontally or vertically—and subtract the shifted matrix from the original one. This mathematical trick instantly computes the differences for millions of pixels simultaneously, making our feature extraction incredibly fast."*

---

## 6. Code Execution Demo & Console Output (NumPy Slicing & np.clip)

Eğer sunum sırasında ekranda kodun pratikte ne yaptığını somut olarak göstermek istersen, yazdığımız aşağıdaki çıktı harika bir kanıttır. Matrislerin nasıl kaydırıldığını ve eşik (Threshold, T) değerinin büyük farkları nasıl zorla budadığını gösterir:

```text
==================================================
SPAM RESIDUALS (FARK) GÖRSELLEŞTİRME DEMOSU
==================================================

--- 0. ORİJİNAL RESİM MATRİSİ ---
[[10 20 30]
 [40 50 60]
 [70 80 90]]

--- 1. YATAY (HORIZONTAL) FARK ---
ADIM A) `img[:, :-1]` -> En sağ sütunu at (Bize sadece 'Sol Pikseller' kalsın):        
[[10 20]
 [40 50]
 [70 80]]

ADIM B) `img[:, 1:]`  -> En sol sütunu at (Bize sadece 'Sağ Pikseller' kalsın):        
[[20 30]
 [50 60]
 [80 90]]

ADIM C) Sol Pikseller - Sağ Pikseller (İki tabloyu birbirinden çıkar):
[[-10 -10]
 [-10 -10]
 [-10 -10]]
DİKKAT: (10-20 = -10), (20-30 = -10), (40-50 = -10) vb. tek hamlede çözüldü!

--- 2. DİKEY (VERTICAL) FARK ---
ADIM A) `img[:-1, :]` -> En alt satırı at (Bize sadece 'Üstteki Pikseller' kalsın):    
[[10 20 30]
 [40 50 60]]

ADIM B) `img[1:, :]`  -> En üst satırı at (Bize sadece 'Alttaki Pikseller' kalsın):    
[[40 50 60]
 [70 80 90]]

ADIM C) Üst Pikseller - Alt Pikseller:
[[-30 -30 -30]
 [-30 -30 -30]]
DİKKAT: (10-40 = -30), (20-50 = -30) vb. tek hamlede çözüldü!

==================================================
İşte steganografi programın bu yüzden NumPy Slicing kullanıyor.
Bunu koca bir 1000x1000 resme uyarlarsan, saniyede milyarlarca hesap yapar!
==================================================

--- 3. EŞİK(THRESHOLD) VE KIRPMA (np.clip) ---
ADIM A) Kırpılmadan Önceki Doğal Dikey Fark Matrisi (Büyük sayılar var):
[[-30 -30 -30]
 [-30 -30 -30]]

Limitlerimiz: Minimum -15, Maksimum +15 olacak
ADIM B) `np.clip(matris, -15, 15)` Uygulandıktan Sonraki Yeni Matris:
[[-15 -15 -15]
 [-15 -15 -15]]

DİKKAT:
Az önceki matristeki '-30' gibi devasa farklar, bizim limitimiz 15 olduğu için
sınırı aşamadı ve zorla '-15' e kırpıldı (Truncation / Budama).
Steganografi veri gizlerken -30 gibi devasa oynamalar yapmaz, sadece +1 / -1 yapar.    
Analiz yaparken bu devasa doğal çizgilerin (örneğin saçın bittiği yüzün başladığı siyah-beyaz zıtlık)
kafamızı karıştırmaması için onları böyle budayıp devreden çıkarırız!
```

---

## 7. The Distortion Map (Rho / $\rho$) and Cost Calculation

**Matematiksel/Teorik Temel:** HUGO algoritmasında `rho` ($\rho$), resmin o anki "gürültüsü" değil; bir pikseli değiştirmenin **Maliyet (Distortion Cost) veya Risk Faktörüdür**. Yüksek $\rho$ değerine sahip pikseller (pürüzsüz gökyüzü gibi) değiştirilirse çok belirgin bir anomali (leke) oluşturur, bu yüzden cezalandırılırlar. Düşük $\rho$ değerine sahip pikseller ise (çimen, saç, dokulu yüzeyler) gürültüyü kolayca saklayabileceği için algoritma tarafından tercih edilir. Olasılık formülü olan $p \propto \exp(-\lambda \cdot \rho)$ sayesinde, maliyeti yüksek olan bölgelerin değiştirilme ihtimali sıfıra yaklaştırılır.

**Sunumda Söyleyebileceğin İngilizce Cümle (Casual & Academic):**
> *"In the HUGO algorithm, $\rho$ (rho) represents the 'Distortion Cost' or the risk factor of altering a specific pixel. It doesn't tell us where the noise is; rather, it calculates how visible the damage would be if we manipulated that pixel. For smooth areas like a clear sky, $\rho$ is extremely high because even a tiny change creates an obvious artifact. Conversely, for highly textured areas like grass, $\rho$ is very low. By using an exponential penalty function, $e^{-\lambda \cdot \rho}$, the algorithm mathematically forces the probability of changing smooth, risky pixels to almost zero, successfully hiding the data inside the complex textures."*

---

## 8. Simulated STC Embedding vs. Real STC (Viterbi & Gibbs)

**Matematiksel/Teorik Temel:** 
Analiz programı (dedektif) yazarken, HUGO steganografisinin resme nasıl saldırdığını bulmak için gerçek bir Syndrome-Trellis Codes (STC / Viterbi) kodlayıcısı çalıştırmaya gerek yoktur. Çünkü gerçek STC şifreleyicileri veri gizlerken oluşturdukları devasa 'Trellis' ağaç yapıları yüzünden çok zaman ve işlemci gücü harcar. Fakat STC'nin "bilinen en optimum pikselleri kurban seçme dağılımı" teorik olarak Gibbs Dağılımına ($p = \exp(-\lambda \cdot \rho)$) yakındır. Bu sayede karmaşık şifreleme ve çözme algoritmaları kurmadan, piksellerin lekelenme (bozulma) olasılıklarını bilgisayarı kitlemeden saniyeler içinde mükemmel bir istatistiksel doğrulukla simüle edebiliriz.

**Sunumda Söyleyebileceğin İngilizce Cümle (Casual & Academic):**
> *"In our steganalysis framework, we don't need to run a real Syndrome-Trellis Code (STC) using the heavy Viterbi algorithm. Since our primary goal is to study the 'footprint' of the hidden data rather than actually hiding a payload, we use an STC simulation instead. According to the original HUGO researchers, an optimal STC embedding process statistically converges to a Gibbs distribution. By mathematically applying this distribution via $p = \exp(-\lambda \cdot \rho)$, we can accurately simulate the exact steganographic noise profile in mere seconds, completely bypassing the extreme computational cost of a real encoder."*

---

Edited hugo.py

`hugo.py` dosyasının içindeki metotlar aslında iki ana koldan ilerliyor: **1. Steganaliz (Tespit/Features) Kolu** ve **2. Steganografi (Gömme/Simülasyon) Kolu.** 

Öncelikle bu metotların birbirini nasıl çağırdığını ve verinin hangi yollardan geçtiğini gösteren akış diyagramına (Flow Diagram) bakalım:

### 🔄 Akış Diyagramı (Flow Diagram)

```text
[ GİRDİ: gray_image (Gri Tonlamalı Resim Matrisi) ]
   │
   ├───> 🕵️‍♂️ (YOL 1: TESPİT / SPAM FEATURE ÇIKARIMI)
   │        │
   │        ├──> 1. compute_spam_residuals()     ---> (Çıktı: "Fark/Kalıntı Matrisleri")
   │        │      │
   │        │      V
   │        ├──> 2. build_transition_matrices()  ---> (Çıktı: "Markov Geçiş Olasılıkları")
   │        │      │
   │        │      V
   │        └──> 3. compute_spam_feature_vector()---> (Çıktı: "Tek Boyutlu Öznitelik Vektörü")
   │
   │
   └───> 💉 (YOL 2: GÖMME / STC SİMÜLASYONU)
            │
            ├──> 4. compute_distortion_map()     ---> (Çıktı: "Piksel Bozulma Maliyetleri (ρ)")
            │      ^
            │      │ (Bunu içeride çağırır)
            │      │
            └──> 5. simulate_stc_embedding()     ---> (Çıktı: "Karar Haritası & Gömme Olasılıkları")
```

---

### 📝 Detaylı Mantıksal Açıklamalar

Sınıfı oluşturduğumuz an `HugoAnalyzer(spam_order=1, spam_threshold=3)` ile başlarız. Buradaki `spam_threshold (T)`, hesaplamaları sınırlandırmak (kırpmak) için kullandığımız kilit eşik değeridir.

#### 🕵️‍♂️ YOL 1: TESPİT (Steganaliz) SÜRECİ
Bu kol, görüntüde saklı veri **var mı yok mu** konusunu analiz edecek yapay zeka (veya hibrid dedektör) modeli için verileri hazırlar. Bir metot, diğerini zincirleme olarak çağırır:

**1. `compute_spam_residuals(self, gray_image)`**
* **Görevi:** Yan yana duran piksellerin birbirlerinden ne kadar farklı olduğunu ölçmek. 
* **Mantığı:** Görüntünün yatay, dikey, çapraz (diagonal) ve ters-çapraz (minor-diagonal) eksenlerindeki piksellerini birbirinden çıkartır ("fark/kalıntı" hesaplar). Çok uçuk farkları engellemek için tüm değerleri `[-T, T]` yani [-3, 3] aralığına kırpar (`np.clip`).

**2. `build_transition_matrices(self, residuals)`**
* **Görevi:** Farkların **dengesi ve geçiş istatistiği** bozulmuş mu onu anlamak.
* **Mantığı:** `compute_spam_residuals`'dan gelen sonuçları alır. Örneğin bir piksel farkı "-1" ise, bir sonraki piksel farkının "+2" olma olasılığı (Markov Zinciri) nedir onu hesaplar ve `(2T+1) x (2T+1)` (Yani 7x7 boyutunda) olasılık geçiş matrisleri oluşturur. Steganografi aracı bir veriyi gizlediğinde en sert istatistiksel bozulmalar tam olarak bu matriste kendini belli eder.

**3. `compute_spam_feature_vector(self, gray_image)`**
* **Görevi:** Önceki adımlardaki matrisleri alıp makineye "hap niyetine" tek bir array olarak yedirmek.
* **Akışı:** Önce kendi içinde `residuals()` fonksiyonunu çağırır. Ardından ondan aldığı sonuçla `matrices()` fonksiyonunu çağırır. 
* **Mantığı:** Yatay ile Dikeyin ortalamasını, Çapraz ile Ters-Çaprazın ortalamasını alıp doğada bulunması gereken simetriyi modeller. Sonra bütün bu matrisleri düzleştirerek (`ravel()`) kocaman, upuzun tek boyutlu bir "Öznitelik Vektörü" oluşturur. **Bu vektör, makine öğrenmesi algoritmaları (veya hibrid dedektörün) için en saf ipucudur.**

---

#### 💉 YOL 2: GÖMME (Steganografi/Embedder) SÜRECİ
Bu kol, veriyi "SPAM feature'larını en az bozacak şekilde" **hangi piksellere** gömsek diye düşünür.

**4. `compute_distortion_map(self, gray_image)`**
* **Görevi:** Piksellerin dokusal maliyetini (distortion cost) tespit etmek. 
* **Mantığı:** Görüntüdeki her bir piksele sırayla tek tek bakar ve ona komşu olan 8 pikselle arasındaki farkı hesaplar. Sonra kendi kendine sorar: *"Ben bu merkeze veri gömmek için bu pikselin değerini +1 artırırsam veya -1 azaltırsam, görüntü ne kadar sırıtıtır?"*. Oluşacak hatayı hesaplar ve her piksel için bir Bozulma Maliyeti (Cost veya $\rho$) değeri üretir. Düz gökyüzü gibi alanların maliyeti çok yüksek çıkarken; saç, çimen veya karmaşık dokuların maliyeti düşük çıkar.

**5. `simulate_stc_embedding(self, gray_image, payload_rate)`** (Şu an kendin yazmakta olduğun kısım)
* **Görevi:** Piksellere zar atarak gerçek (optimal) bir HUGO gömme simülasyonu yapmak.
* **Akışı:** Metot çalışır çalışmaz ilk işi `compute_distortion_map()` metodunu gizlice kendi içinde çağırarak $\rho$ (Cost) haritasını elde etmektir.
* **Mantığı:** Maliyet haritasını eline alır. Ardından "Gibbs Dağılımı" adı verilen matematiksel bir optimizasyon (`brentq` vb) uygulayarak, çok fazla iz bırakmayacak bölgelere matematiksel olarak +1 ve -1 ekleme şansını (prob_map) verir. Resmin toplamını çok fazla bozmadan gömme işlemini başarıyla atlatacak olasılık dağılımını `embedder.py` dosyasına geri döndürür.
---
Edited hugo.py

Bu iki satır steganografide (veri gizlemede) **Kapasite ve Bozulma Oranını** ayarladığımız en hayati yerlerdir. Konuyu çok basit bir matematikle açıklayayım:

### 1) `payload_rate` ne işe yarıyor?
`payload_rate`, resmin toplam kapasitesine oranla **ne kadar veri gizlemek (veya değiştirmek) istediğimizi** belirten yüzdelik bir orandır (genelde 0 ile 1 arasında - veya bpp yani bits-per-pixel cinsinden ifade edilir).
Örneğin `payload_rate = 0.4` ise, bu "Benim mesajım o kadar büyük ki, bu resmin toplam kapasitesinin/piksellerinin kabaca **%40'ı üzerinde** işlem yapmam gerekecek" demektir.

### 2) Neden fotonun piksel sayısıyla (`n_pixels`) çarpılıyor?
Elimizde sadece `0.4` (%40) gibi bir oran var. Ama kodu yazarken bilgisayarın resim üzerinde **matematiksel olarak tam kaç tane pikseli** hesaba katacağını bilmesi gerekir. Biz oranı soyut dünyadan çıkarıp **fiziksel piksel adedine** dönüştürüyoruz.

Matematiksel örnek yapalım:
Diyelim ki fotoğrafın boyutu 1000x1000 piksel. 
* `n_pixels = 1.000.000` (Resimde 1 milyon piksel var).
* Bizim gizleyeceğimiz mesajın yoğunluğu `payload_rate = 0.4` (%40).

O zaman metot bu çarpımı yapar:
`target_changes = 0.4 * 1.000.000 = 400.000`

Yani bu satır sayesinde algoritma asıl hedefini anlar: **"Benim bu resimde HUGO simülasyonunu başarıyla tamamlayabilmem için tam tamına 400.000 pikselin üzerinde oynama yapmam lazım. Birazdan bu 400.000 değişikliği en risksiz (Cost/$\rho$ değeri en düşük) yerlere dağıtacağım."** 

*(Algoritma ilerleyen satırlarda `target_changes` sayısına ulaşana kadar optimizasyon yapar. Kısacası bu satır, oransal yüzdeliği, makinenin anlayacağı somut sayılara döker.)*
---

Edited hugo.py

Bu iki satır steganografide (veri gizlemede) **Kapasite ve Bozulma Oranını** ayarladığımız en hayati yerlerdir. Konuyu çok basit bir matematikle açıklayayım:

### 1) `payload_rate` ne işe yarıyor?
`payload_rate`, resmin toplam kapasitesine oranla **ne kadar veri gizlemek (veya değiştirmek) istediğimizi** belirten yüzdelik bir orandır (genelde 0 ile 1 arasında - veya bpp yani bits-per-pixel cinsinden ifade edilir).
Örneğin `payload_rate = 0.4` ise, bu "Benim mesajım o kadar büyük ki, bu resmin toplam kapasitesinin/piksellerinin kabaca **%40'ı üzerinde** işlem yapmam gerekecek" demektir.

### 2) Neden fotonun piksel sayısıyla (`n_pixels`) çarpılıyor?
Elimizde sadece `0.4` (%40) gibi bir oran var. Ama kodu yazarken bilgisayarın resim üzerinde **matematiksel olarak tam kaç tane pikseli** hesaba katacağını bilmesi gerekir. Biz oranı soyut dünyadan çıkarıp **fiziksel piksel adedine** dönüştürüyoruz.

Matematiksel örnek yapalım:
Diyelim ki fotoğrafın boyutu 1000x1000 piksel. 
* `n_pixels = 1.000.000` (Resimde 1 milyon piksel var).
* Bizim gizleyeceğimiz mesajın yoğunluğu `payload_rate = 0.4` (%40).

O zaman metot bu çarpımı yapar:
`target_changes = 0.4 * 1.000.000 = 400.000`

Yani bu satır sayesinde algoritma asıl hedefini anlar: **"Benim bu resimde HUGO simülasyonunu başarıyla tamamlayabilmem için tam tamına 400.000 pikselin üzerinde oynama yapmam lazım. Birazdan bu 400.000 değişikliği en risksiz (Cost/$\rho$ değeri en düşük) yerlere dağıtacağım."** 

*(Algoritma ilerleyen satırlarda `target_changes` sayısına ulaşana kadar optimizasyon yapar. Kısacası bu satır, oransal yüzdeliği, makinenin anlayacağı somut sayılara döker.)*
---
Edited hugo.py

Bu kısım, HUGO'nun **Gibbs Dağılımı ve Lagrange Çarpanı ($\lambda$)** kullanarak yaptığı optimizasyonun kalbidir. 

İç içe bir fonksiyon (`def _expected_changes(lam)`) tanımlıyoruz. Matematiksel mantığını adım adım basitleştirerek anlatayım:

### `lam` ($\lambda$) Nedir?
HUGO'nun bir "Zorlama / Agresiflik katsayısı" vardır, buna matematikte $\lambda$ (Lambda - kodda `lam`) denir.
* Eğer $\lambda$ çok yüksek olursa, formül gereği piksel değiştirme olasılıkları sıfıra yaklaşır (hiç veri gömemeyiz).
* Eğer $\lambda$ sıfıra çok yakın olursa, olasılıklar artar ve önüne gelen her pikseli değiştirir (fotoğraf çok bozulur).

Tıpkı bir musluğun vanası gibidir. Suyu (veri miktarını) ne kadar açacağımızı bu $\lambda$ değeri belirler.

### Bu Fonksiyonun Görevi Nedir?
Daha önceki satırda, kaç pikseli değiştirmemiz gerektiğini bildiren `target_changes=400.000` (örnek hesaplamadan) değerini bulmuştuk. Ancak bu 400.000 rakamına ulaşmak için **vanayı ($\lambda$'yı) ne kadar çevirmemiz gerektiğini** henüz bilmiyoruz.

İşte `_expected_changes(lam)` tam olarak "Vanayı x kadar çevirirsek tahminen kaç piksel değişir?" sorusuna yanıt veren bir deneme yanılma (matematiksel tahmin) fonksiyonudur.

**İşleyişi:**
1. Dışarıdan tahmini bir `lam` alır.
2. Bu tahmini `lam` değerini ve piksel bozulma maliyetlerini (`rho_flat`) kullanarak, **fizik (termodinamik) kurallarındaki Gibbs Dağılımı formülü ile** matristeki her bir pikselin değişme olasılığını hesaplar. Eşitlik genelde $p = e^{-\lambda \times \rho}$ şeklindedir (kodda `exponents` kısmında bunu yapıyorsun).
3. Matristeki tüm piksellerin değişme olasılıklarını toplar (`probs.sum()`). Bu, **"Bu $\lambda$ ile yaparsam tahminen bu neticede şu kadar piksel değiştirmiş olurum"** rakamıdır.
4. Çıkan bu tahmini rakamdan bizim asıl hedefimizi çıkartır (`- target_changes`).

Bir sonraki adımda yazacağın kodda (algoritmanın geri kalanında), bilgisayara diyeceğiz ki: *"Bana öyle bir $\lambda$ bul ki, bu `_expected_changes` fonksiyonunun sonucu tam olarak **SIFIR (0)** çıksın"*. 

İşte sonuç sıfır çıktığında, "Vanayı tam olarak hedefimizdeki veriyi gizleyecek kadar açmış" olacağız ve optimizasyon tamamlanacak.

---
Edited hugo.py

Bu satır, doğrudan bilgi teorisinden ve fizikten ödünç alınmış **Gibbs Dağılımı (Gibbs Distribution)** formülünün koda dökülmüş halidir.

Adım adım açıklayalım:

### 1) Ne Anlama Geliyor?
`np.exp(...)` fonksiyonu, NumPy kütüphanesinin **Euler sayısı ($e \approx 2.718$)** üzerinden üs alma işlemidir. Yani matematikteki $e^x$ işlemini yapar.
Senin yazdığın `exponents` değişkeninin içinde $-\lambda \times \rho$ bulunuyor.
Dolayısıyla `np.exp(exponents)` kodu, her bir piksel için şu işlemi yapıyor: 
$$P = e^{-\lambda \times \rho}$$

### 2) Neden Euler Sayısı ($e$) veya Gibbs Dağılımı Kullanılıyor?
Steganografideki STC (Syndrome-Trellis Codes) algoritmaları optimizasyon yaparken bu formülü kullanmaya **mecburdur**. Çünkü bu denklem, doğada (istatistiksel fizikte) bir sistemin minimum enerjiyle (minimum bozulmayla) nasıl davranacağını açıklayan **en ideal ve kanıtlanmış matematik formülüdür**.

Fizikte, bir parçacığın $E$ enerjisine sahip olma olasılığı şöyledir: $P \propto e^{-E / T}$
Steganografide ise:
* **Enerji ($E$)**, bizim pikselimizin bozulma maliyeti ($\rho$) olur.
* **Sıcaklık ($T$)**, bizim vanamız yani $\lambda$'dır.

**Özetle:** Bir pikselin bozulma maliyeti ($\rho$) ne kadar **yüksekse**, formül gereği o pikselde değişiklik yapma olasılığımız ($P$) **üstel olarak (eksponansiyel)** o kadar **düşer**. `np.exp` fonksiyonu, maliyeti yüksek piksellerden "hızlıca ve yumuşak bir eğriyle" kaçmamızı sağlayan o ünlü çan eğrisini ve olasılıkları yaratır. Tüm olasılıkların ($P$) matematiksel dökümü oradan gelmektedir.

---
Edited hugo.py: `_expected_changes(lam)` Kapsamlı Analizi

Bu kod parçası, HUGO algoritmalarında **optimum bir $\lambda$ (lambda) değerini bulmak için kullanılan bir hedefe ulaşma (root-finding)** fonksiyonudur. Amacı, resme gizlemek istediğimiz hedef veri miktarına ulaşabilmemiz için sisteme hangi $\lambda$ değerini vermemiz gerektiğini hesaplayabilmektir.

Satır satır analiz:

1. **`exponents = -lam * rho_flat`**
   Steganografide (özellikle STC simülasyonlarında) bir pikseli değiştirme ihtimali o pikselin maliyetine (`rho`) göre belirlenir. Bu, fizikteki Gibbs dağılımına benzer: $e^{-\lambda \cdot \rho}$. Burada eksi değerin alınması ve $\lambda$ ile çarpılması bu hesaba hazırlıktır.
2. **`exponents = np.clip(exponents, -500, 0)`**
   Sayısal bir stabilitedir. `e` üzeri çok negatif bir sayı almak bilgisayarda "underflow" (hataya düşme) sorunlarına yol açabilir. Sonuç çok düşük çıkarsa onu `-500`'e sabitler ($e^{-500}$ pratik olarak sıfırdır).
3. **`probs = np.exp(exponents)`**
   Her bir pikselin değiştirilme (üzerine veri yazılma) olasılığını hesaplıyor. Maliyeti (`rho`) yüksek olan piksellerin değiştirilme olasılığı sıfıra yaklaşırken, dokulu bölgelerde daha yüksek olur.
4. **`probs.sum()`**
   Tüm piksellerin değiştirilme olasılıklarının toplamı bize **beklenen toplam değişim miktarını (expected total changes)** verir. Yani bu $\lambda$ ile toplam kaç piksel değiştireceğimizi gösterir.
5. **`return probs.sum() - target_changes`**
   Algoritma `target_changes` kadar piksel değiştirmeyi hedeflemektedir. Kök bulma fonksiyonları (örn. `brentq`) bu fonksiyon **0** döndürene kadar tahminde bulunur. Fonksiyon sıfır döndürdüğünde, tam hedeflediğimiz noktada (optimum $\lambda$ değerinde) olduğumuz anlaşılır.