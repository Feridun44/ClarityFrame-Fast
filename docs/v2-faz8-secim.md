# Faz 8 · Otomatik seçim deneyi

Aynı altı kaynak ve 24 kısa kesitte korumalı V2 ile maskeli yarım güç karşılaştırıldı. İlk kural, maske alanı %25'i aşmadığında ve yeniden küçültülen adayın girdiye göre hatası azalırken kareler arası hata değişimi artmadığında yarım gücü seçti. İkinci kural %5'in üzerinde alan kaplayan maskelerde etkin piksellerin yarıdan fazlası 0,9'u aşıyorsa önceki V2'yi korudu. Bu ayar ilk ölçümler görüldükten sonra yapıldı. Seçim sırasında yüksek çözünürlüklü hedef kullanılmadı. Sonuçlar bağımsız doğrulama değildir.

| Altı kesit ortalaması | Korumalı V2 | İlk seçim | İkinci seçim |
|---|---:|---:|---:|
| Gerçek hareket | 0,80907 | 0,81101 | 0,81101 |
| Normal | 0,77403 | 0,77427 | 0,77427 |
| Bölgesel ek pozlama | 0,79021 | 0,78197 | 0,78973 |
| Yoğun ek pozlama | 0,62908 | 0,62908 | 0,62908 |

İkinci seçim beş kesitte yarım gücü kullandı. Dördünde SSIM arttı, V06 bölgesel testinde 0,002907 düştü. Diğer 19 kesitte korumalı V2 değişmedi. Bu deney yeni bir model eğitmedi. Uygulamaya bağlanmadı. Ekranda görülebilir tutarlı iyileşme gösterilmedi.

Önceki deneyin yerel önbelleğiyle python -m hizli.v2_f8_select çalıştırılır. Ardından python -m hizli.v2_f8_selection_view Faz8 çalıştırılır. Faz8/Karsilastirma/real.html önceki karşılaştırmanın atıflarını içerir. Görsellerde soldan sağa korumalı V2, otomatik seçim ve hedef var. Görüntüleyicide fark sekiz kat büyütülebilir. Kaynaklar CC0 ve CC BY 3.0/4.0. Müzik eklenmedi, sistem yazı tipi kullanıldı.

## Viyana uzun klip kontrolü

Bu kontrol ayrı bir deneydir. V3 ve V3.1 videoları Claude'un veri klasöründen okunur. python -m hizli.v31_view boş_bir_klasör komutu iki çıktıyı kontrol eder ve karşılaştırmayı oluşturur. SSIM, FFmpeg ile 1280×576 boyutuna Lanczos ölçekleme sonrasında hedefin Y kanalıyla hesaplanır. Yan yana sunum yeniden kodlandığı için ölçümler sunumdan önce alınır. Bölümler V3.1 günlüğündeki sahne başlangıçlarıyla belirlenir. Kaynak V03, DSTNet+ eğitiminde ve eşik seçiminde kullanıldığından bu kontrol genelleme ölçümü sayılmaz.

Amazing Vienna – Austria 2017 – 4K, Seezo Production, CC BY 3.0. Kaynağın 36–96. saniyeleri kırpılıp ölçeklendi, restore edildi ve sessiz karşılaştırma olarak düzenlendi. Kaynak bağlantısı yerel oynatıcıdadır.

1.500 karede V3 ortalaması 0,845757, V3.1 ortalaması 0,846375. 1.198 karede artış, 83 karede ölçüm hassasiyeti içinde eşitlik, 219 karede düşüş görüldü. 26 sahneden 23'ünde ortalama arttı. En büyük artış 6,20 saniyede başlayan sahnede +0,001377, en büyük düşüş 43,20 saniyede başlayan sahnede −0,000269 oldu. Bu farklar gözle görülür bir iyileşme iddiasını desteklemek için yetersiz.
