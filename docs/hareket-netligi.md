# Hareket netliği deneyi

Bu çalışma [tek kalite akışını](tek-kalite.md) sürdürür. Uygulamada yeni bir mod yoktur. Kişisel test videosu eğitime, model seçimine ve depoya dahil edilmez.

## Eğitim

[Kaynaklar ve lisanslar](animasyon2.md) aynı kaldı. Eğitim tarafında 17.561 parça ve doğrulamada 721 parça var. Aşağıdaki komutlar model ortamında ve depo kökünde çalıştırılır. İlk komut, yeni bir klip klasöründe eğitim önbelleğini hazırlar. Diğer komutlar yeni çıktı dosyaları bekler.

```sh
python -m hizli.train_anim2 clips --draws 18
python -m hizli.train_motion_edges clips aday.pt --steps 1800
python -m hizli.exposure_fit clips exposure.json
```

### Sinir ağı

Her adımda 12 örnek seçilir. İki piksel aralıklı işaretli parlaklık türevlerindeki hata hareket hızına göre ağırlıklandırılır. Hızlı alanlardaki kare hata da eğitim hedefine girer. 150 adımda bir doğrulama yapılır. Kenar hatası düşmeli ve diğer üç hata başlangıca göre %0,5'ten fazla artmamalıdır. Eşiği geçen deneme yoksa aday dosyası oluşturulmaz.

| Ölçüm | Başlangıç | En düşük kenar hatası, adım 1650 |
|---|---:|---:|
| Kenar hatası | 0,158615 | 0,158398 |
| Yeniden oluşturma kaybı | 0,295398 | 0,297004 |
| Ortalama karesel hata | 0,028720 | 0,028837 |
| Hareketle ağırlıklandırılmış kare hata | 0,016425 | 0,016518 |

Hiçbir aday koşulların tamamını sağlamadı. Uygulama önceki models/tek.pt dosyasını kullanır.

### Hareket hızına göre düzeltme

İkinci öğrenme işlemi optik akış yönündeki beş örnekle kısa pozlamayı yaklaşık olarak hesaplar. Net orta kareden bilinen farkı tahmin etmek için dört hız aralığında ağırlıklı doğrusal regresyon uygular. Uç değerlerin etkisi azaltılır. Sonuç models/exposure.json dosyasında saklanır.

Hızın 5 piksel/kareyi aştığı doğrulama noktalarında bu işlemin tek başına parlaklık MSE değeri 496,15'ten 494,70'e düştü. Bu ölçüm tüm video zincirinin başarısını göstermez. Çalışma anında eşleşmeye güven azsa, metin benzeri ince çizgiler varsa veya hareket azsa katkı azaltılır. Katkı en fazla 10 parlaklık seviyesidir.

## Sahne geçişleri

Claude'un ortak incelemede önerdiği yerel değişim ölçümü, önceki sert kesme denetimini tamamlar. Dört önceki ve dört sonraki farkın ortancasına göre sıra dışı değişim optik akışla denetlenir. Hızlı geçişler, ön plandan geçen nesneler ve ışık patlamaları hatalı kesme üretebilir. Ek tampon en fazla dört kare gecikme getirir.

## Karşılaştırma

Önceki sürüm 2cccf29 ve yeni akış aynı kaynaktan 1080p üretilerek karşılaştırılır. Hareketli kenar kontrastındaki artış, özgün ayrıntının geri geldiğini kanıtlamaz. Titreşim ölçümü geçerli kare çiftlerinde hareket telafisi sonrası yüksek frekans farkıdır. Temiz gerçek referansı olmayan kaynak için PSNR iddiasında bulunulmaz.

## Çok hızlı harekette sınır

32 yön ve dört hızda, çizgilerden oluşan 128 sentetik görüntüyle yalnızca yönlü düzeltmeyi sınadık. Pozlama oranı 0,6, hareket alanı biliniyor. İlk sürüm 29 piksel/kare hızda hatayı %0,30 artırdı. Örnekleme mesafesinin üst sınırı 4'ten 7,2 piksele çıkarıldı. 24 ile 32 piksel/kare arasında katkı doğrusal olarak sıfıra iner. 32 ve üzerinde bu ek düzeltme yapılmaz. Yeniden eğitimden sonra aynı geliştirme örneklerinde hata değişimi aşağıdaki gibidir.

| Piksel/kare | MSE azalması |
|---:|---:|
| 4 | %3,55 |
| 9 | %5,50 |
| 15 | %4,27 |
| 29 | %0,60 |

Bu örneklerle ayar yapıldığı için tablo bağımsız bir test sonucu değildir. Gerçek hareket alanı hatalı olabilir.

Claude'un önceki sürümdeki 10 kliplik karşılaştırmasında otomatik renk artışı kapatılınca ortalama SSIM 0,7759'dan 0,7823'e çıktı. Hareket deneyinde karşılaştırmayı kolaylaştırmak için renk algoritması korunmuştur. Bu ölçüm yeni videonun sonucu değildir.

## Aynı video üzerinde sonuçlar

Önceki Tek Kalite solda, hareket düzeltmeli sürüm sağda. 481 kare, 24 fps, 1080 × 1908, 20,04 saniye. Ses akışı kaynakla birebir eşleşti.

| Ölçüm | Önceki | Yeni | Değişim |
|---|---:|---:|---:|
| Hareketli kenar kontrastı, 370 kare | 15,213 | 15,856 | +%4,23 |
| Patlama karesinde hareketli kenar kontrastı, kare 144 | 11,925 | 12,496 | +%4,79 |
| Hareket telafili titreşim, 321 çift | 0,39097 | 0,39249 | +%0,39 |
| Algılanan bölüm | 26 | 30 | +4 |

Kaynakta 5–80 piksel/kare akış ölçülen alanlar görüntünün %5'inden fazlasını kaplıyorsa çıktıdaki Sobel büyüklüğünün bu alanlardaki ortalaması alındı. Titreşim için 480 × 848 boyutunda en fazla 24 çiftlik gruplar kullanıldı. Geçerli çift sayısıyla ağırlıklandırıldı. Kontrast arttı, titreşim biraz kötüleşti. Patlamadaki ağır bulanıklık sürüyor. Sonuç üretken görselin ayrıntı düzeyinde değil.
