# V2 · Hareketli pozlama deneyi

Çalışan sürüm sabit. Model dosyası yalnız yerel deney için üretildi. İlk turdaki 6 doğrulama kaynağının 12'şer karesinde normal ve yapay pozlamalı örnekler yeniden kullanıldı. 128×128 girdi ve 384×384 hedef. İlk V2'nin birleşik çıkışı L, sabit Maksimum Kalite A. Bu tur L üzerine eklenmedi. Aynı A'dan başlayan ayrı bir V2 adayıdır.

## Eğitim ve ölçüm

- V01–04, 08–14 ve 16'dan 36 dizi ve 432 Maksimum Kalite çıktısı oluşturuldu. 144 normal kareden spektrum referansı çıkarıldı. 288 bulanık karede yüksek çözünürlüklü hedef ile gerçek ClarityFrame çıktısı arasındaki parlaklık farkına sekiz katsayılı düzenlileştirilmiş regresyon uyduruldu. Yeni bir derin ağ eğitilmedi.
- Sabit hız ve doğrusal pozlama boyunca 81 örnek, iki doğrusal eksende ağırlıklandırılarak birleştirildi. Dört düzenlileştirme seviyesinde ters filtre ve farklı ölçeklerdeki ayrıntı bantları kullanıldı. Her test kesitinin yönü ve uzunluğu sadece düşük çözünürlüklü karelerin spektrumundan tahmin edildi. Düşük güvende A korundu. B için ±2 komşu kare optik akışla hizalandı ve yerel uyuşmazlığa göre ağırlıklandırıldı.
- Testin altı bulanık kesitinde aynı yapay hareket kullanılmıştı. Bu deney gerçek kameraların tüm pozlamalarını temsil etmiyor. Ek denemede V17 ve V18'e üç ayrı hareket uygulandı. Altı durumun üçünde hareket vektörü hatası 1 pikselin altındaydı, ikisinde hareket algılanmadı. İki normal ek örnek de olduğu gibi bırakıldı. Sonraki adım nesne bazında değişen hareketi gerçek videolarda sınamak.

## Bulanık kesitlerin ortalaması

| Yöntem | SSIM ↑ | PSNR dB ↑ | Doku hatası ↓ | Titreme ↓ | Hareket telafili hata değişimi ↓ |
|---|---:|---:|---:|---:|---:|
| Mevcut A | 0,57326 | 22,56 | 8,154 | 0,219 | 4,894 |
| İlk V2 L | 0,57843 | 22,59 | 8,141 | 0,218 | 4,887 |
| Pozlama P | 0,62856 | 23,62 | 8,014 | 0,416 | 5,510 |
| Tek yön S | 0,62913 | 23,62 | 7,990 | 0,339 | 5,270 |
| İki yön B | 0,62938 | 23,62 | 7,957 | 0,197 | 5,022 |

B ile L arasında SSIM +0,05095. Doku hatası %2,27 ve titreme %9,45 azaldı. Hareket telafili hata değişimi ise %2,75 arttı. V15'te titreme yükseldi. Normal kesitlerin 72 karesinin tamamında B ile A piksel düzeyinde aynı.

| Görsel sıra | İlk V2 SSIM | İki yön SSIM |
|---|---:|---:|
| V05 | 0,36402 | 0,41756 |
| V06 | 0,44754 | 0,52926 |
| V15 | 0,66548 | 0,75110 |
| V20 | 0,69682 | 0,71899 |
| V25 | 0,58247 | 0,64545 |
| V30 | 0,71425 | 0,71389 |

Pozlama.png her dizinin yedinci karesini soldan sağa ilk V2, iki yön, hedef sırasıyla gösterir. Kale.png ikinci satırdır. Yerel HTML'de orijinal lisans ve eser bağlantıları var. V05 ve V15 CC0, V06, V20 ve V25 CC BY 3.0, V30 CC BY 4.0. Kırpma, bulanıklaştırma ve restorasyon uygulandı. Müzik eklenmedi. Sistem yazı tipi kullanıldı.

## Tekrar çalıştırma

Aynı proje ortamı ve ilk tur önbelleğiyle aşağıdaki komutları kullanın. Eğitim ve ölçüm veri dosyaları repoya eklenmez.

```sh
python -m hizli.v2_exposure
python -m hizli.v2_shutter_eval
python -m hizli.v2_shutter_view Pozlama.html
```
