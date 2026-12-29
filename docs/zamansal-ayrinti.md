# Zamansal ayrıntı modeli

**Deneysel model varsayılan olarak kapalıdır.** Tek düğmeli uygulama, kaynak renklerini koruyarak hareket telafisi kullanır. Python ile karşılaştırmada `hizli.maximum.maximum(images, texture=True)` ve `models/texture.pt` gerekir. Sahne raporu ağın etkin olup olmadığını gösterir.

Deneyde her sahnenin önceki, geçerli ve sonraki karesi hizalanır. Ağ, merkez karenin aydınlık değerini ve hizalı komşulardaki farkları kullanarak iki kat çözünürlükte ince ayrıntı tahmin eder. Büyütücünün renkleri ve geniş aydınlık alanları korunur. İki tahminin yerel çizgileri uyuşmadığında ağın etkisi azalır. Sahne değiştiğinde geçmiş sıfırlanır.

Üretilen ayrıntı, gerçekte orada olan içeriğin kanıtı değildir. Özellikle yazı, yüz, örtülme ve hızlı kamera hareketlerinde hatalar oluşabilir. Tamamen silinmiş bilgi güvenilir biçimde geri getirilemez.

## Veriler

[Kaynak videolar, sahipler ve lisanslar](egitim-videolari.md) yerel arşivde kayıtlıdır. 25 videonun 457 eğitim klibi ile 6 farklı videonun 45 doğrulama klibi kullanıldı. Kaynak kimlikleri ve adları ayrıdır. İki klasör aynı videodan farklı kırpmalar içerebilir. Her iki klasör de aynı kimlik düzenini kullanmalıdır.

Girdi dört ardışık 128 × 128 RGB kare, hedef bunlara karşılık gelen 384 × 384 RGB görüntülerdir. Altı rastgele örnekten üçüne kamera kayması ve pozlama benzetimi eklenir. Sahne kesmeleri elenir. Önbellekte 2.685 eğitim çifti ve 262 doğrulama çifti vardır. Her çift iki komşu merkez kareyi, hizalama bilgisini ve iki temiz hedefi içerir. Kişisel test videoları bu eğitime katılmadı.

## Tekrarlama

Apple Silicon model ortamında, depo kökünden çalıştırın. Klip dizinlerinde egitim ve dogrulama alt klasörleri, her klipte lr.npy ve hr.npy gerekir. Önbellek ve ağırlıklar için yeni yollar seçin.

```sh
python -m hizli.train_texture veri/deney-onbellek veri/temel.pt --roots veri/klip veri/klip-4k --steps 4000 --temporal-weight 5
python -m hizli.texture_gan veri/deney-onbellek veri/temel.pt veri/uretken.pt --steps 1200 --temporal-weight 15
```

İlk aşama parlaklık, ince ayrıntı, zamansal tutarlılık ve kare hata ölçülerini izler. 200 adımda bir doğrulama yapar. Dört kontrolde iyileşme yoksa durur. Temel ağ 3.400 adımda durdu ve 2.600. adım seçildi. 0,8 zamansal ağırlıklı ilk deneme ve devam eğitimi kabul koşullarını sağlamadı.

İkinci aşamada küçük bir ayırt edici, gerçek ve üretilen yüksek frekanslı dokuları ayırmayı öğrenir. Doku enerjisi hatası azalırken diğer dört ölçünün temel ağdan %3'ten fazla sapmaması gerekir. Zamansal ağırlık 5 ve 9 denemeleri elendi. 15 ile eğitilen ağın 800. adımı seçildi. Ayırt edici yalnızca eğitimde kullanılır. Çıktı otomatik olarak uygulama ağırlıklarının üzerine yazılmaz.

| Doğrulama hatası ↓ | Temel ağ | Karşıt eğitim |
|---|---:|---:|
| Parlaklık MAE | 0,057975 | 0,058154 |
| Bant MAE | 0,046448 | 0,046614 |
| Hareket telafili hata | 0,016320 | 0,016662 |
| MSE | 0,008521 | 0,008513 |
| Yerel doku enerjisi | 0,041795 | 0,038592 |

Karşıt eğitimde doku enerjisi hatası azaldı, zamansal hata arttı. Bu yüzden uygulama çıktısındaki titreşim ayrıca ölçüldü. Claude'un önceki ağda saptadığı yumuşama ve renk sapması üzerine otomatik renk kazancı kapatıldı ve yerel doku enerjisine göre karışım sınırlandı. Model dosyası yoksa temel işleme devam edilir.

## Uygulamadaki karşılaştırma

İlk ölçümde v05, v06, v15, v20, v25 ve v30 doğrulama videolarının ilk klibinden yirmişer kare kullanıldı. Her çıktı temiz referansın 384 × 384 boyutuna indirildi. SSIM parlaklık kanalında ölçüldü. İnce ayrıntı hatası, 1,5 piksel standart sapmalı Gauss filtresinden kalan bileşenin temiz referansa göre ortalama mutlak hatasıdır. Titreşim ölçümü, kaynak üzerinden seçilen geçerli kare çiftlerinde hizalama sonrası yüksek frekans farkıdır. Doku değeri yüksek frekans bileşeninin standart sapmasıdır. Gürültü de bu değeri artırabilir.

| Akış | SSIM ↑ | Ayrıntı hatası ↓ | Titreşim ↓ | Doku |
|---|---:|---:|---:|---:|
| Önceki sürüm bbdcbb5 | 0,76860 | 7,413 | 0,30348 | 15,795 |
| Renk artışı kapalı, geçmiş katkısı 0,69, ağ kapalı | 0,77312 | 7,209 | 0,29403 | 14,828 |
| Aynı ayarlar, ağ açık | 0,77309 | 7,166 | 0,28253 | 14,784 |
| Temiz kaynak | 1 | 0 | 0,38544 | 16,303 |

Ağın tek başına etkisi, ikinci ve üçüncü satır arasındaki farktır. Titreşim yaklaşık %3,9, ince ayrıntı hatası %0,59 geriledi. SSIM neredeyse aynı kaldı. Doku miktarı %0,29 azaldı. Önceki sürüme göre kazanımların tamamını ağa atfetmek doğru olmaz. Temiz kaynağın kendisi hareketli doku içerdiğinden düşük titreşim tek başına yeterli bir kalite ölçüsü değildir.

Altı klip model seçimi sırasında da incelendi. Bu yüzden bunlar geliştirme ölçümleridir. Tam çözünürlük, farklı sıkıştırma koşulları ve hızlı hareket farklı sonuç verebilir.

## Ek görüntüler

Üç ayrı 360p/1080p dosya çiftinden aynı zamana ait 24'er kare alındı. Bunlar yeni ağın eğitimine katılmadı. Bazı dosyalar geçmiş proje deneylerinde kullanıldığı için tamamen bağımsız bir sistem testi sayılmazlar. İlk çiftte farklı sıkıştırma veya hizalama nedeniyle piksel farkı daha büyüktü. Son çiftte kod çözücü uyarısı görüldü. Tüm diziler 24 kare üretti.

| Akış | SSIM ↑ | Ayrıntı hatası ↓ | Titreşim ↓ | Doku |
|---|---:|---:|---:|---:|
| Önceki sürüm | 0,85858 | 3,634 | 0,27674 | 9,824 |
| Renk artışı kapalı, geçmiş katkısı 0,69, ağ kapalı | 0,86153 | 3,602 | 0,27394 | 9,664 |
| Aynı ayarlar, ağ açık | 0,85984 | 3,610 | 0,26835 | 9,676 |
| Referans | 1 | 0 | 0,28529 | 9,749 |

Tam uzunluktaki 481 karelik videoda, önceki sürümle ağ açık deney karşılaştırıldı. 321 geçerli çiftte titreşim 0,39249'dan 0,39230'a geriledi. 370 hareketli karede kenar kontrastı 15,856'dan 14,924'e düştü. Patlama karesinde 12,496'dan 12,417'ye düştü. Ses akışlarının özeti eşleşti. Net orijinal olmadığı için bu video için gerçek ayrıntı kazanımı hesaplanamaz. Deney videosu, uygulamanın ağ kapalı varsayılan çıktısı değildir.

## Düşük çözünürlük deneyi

Aynı kaynak arşivinin 16 videosundan 495 eğitim klibi ve dört ayrı videodan 32 doğrulama klibi kullanıldı. Eğitimdeki bozulmalar 233 adet 144p, 218 adet 240p ve 44 adet 288p benzetimi içerir. Sıfır başlangıçlı iki ek artık blok, önceki ağırlıkların başlangıç çıktısını korur. İkinci adayın eğitim komutu aşağıdadır. Önbellek aynı hazırlama koduyla yalnızca düşük çözünürlüklü kliplerden oluşturulmalıdır.

```sh
python -c "from pathlib import Path; from hizli.train_texture import prepare; prepare([Path('veri/klip-dusuk')], Path('veri/low-cache'))"
python -m hizli.texture_gan veri/low-cache models/texture.pt veri/low2.pt --extra 2 --steps 1000 --temporal-weight 8 --texture-weight 2.5
```

Claude'un önerdiği kontrol için temel çıktı, adayla eşit doku enerjisi verecek şekilde basitçe keskinleştirildi. CPU üzerinde aynı temel büyütücüyle dört videodan 12 klip, her biri 12 kare, ayrıca 144p bir videonun 20 karesi incelendi. Korelasyon, parlaklık kanalından Gauss bulanıklığı çıkarıldığında kalan ayrıntıların referansla ne kadar örtüştüğünü gösterir.

| 12 klip | SSIM ↑ | Referansa göre doku | Titreşim ↓ | Ayrıntı korelasyonu ↑ |
|---|---:|---:|---:|---:|
| Ağ kapalı | 0,55127 | 0,5750 | 0,34454 | 0,24151 |
| Düşük çözünürlük adayı | 0,54986 | 0,5889 | 0,34176 | 0,23899 |
| Eş doku keskinleştirmesi | 0,55090 | 0,5893 | 0,34783 | 0,24054 |

Gerçek 144p örnekte aday, ağ kapalı sürüme göre dokuyu %3,31 artırdı ve titreşimi %3,94 azalttı. SSIM değeri 0,56524 ile eş doku kontrolünün 0,56555 değerinden düşük kaldı. 12 klip ortalamasında da referansla ayrıntı korelasyonu geriledi. Düşük çözünürlük adayı bu nedenle uygulamaya eklenmedi.

Ölçümü tekrarlamak için aşağıdaki komutu çalıştırın. Satırlar temel akış, aday ve eş doku kontrolüdür. Dört sütun SSIM, referansa göre doku miktarı, hareket telafili titreşim ve yüksek frekans korelasyonudur. Bu denetim, temel büyütücüyü sabit tutar.

```sh
python -m hizli.evaluate_texture veri/klip-dusuk/dogrulama veri/low2.pt
```

Son denemede üretim kaybına doğrudan yüksek frekans korelasyonu eklendi. 1.600 adım, iki ek blok, zamansal ağırlık 10, doku ağırlığı 2 ve korelasyon ağırlığı 0,35 kullanıldı. Hedefle örtüşme artarken doku enerjisi hatası arttı. Hiçbir kontrol noktası tüm koşulları birlikte sağlamadı. Bu nedenle yeni ağırlık kaydedilmedi.
