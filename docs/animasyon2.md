# Animasyon 2

ClarityFrame'in üç karelik modeli, büyütmeden önce hareket bulanıklığını azaltmayı öğrenir. Mevcut Doğal ve Keskin ağırlıklarını kullanmaz. Animasyon 1 ve 2 aynı AnimeVideo v3 büyütücüsünü kullanır.

Merkez karenin parlaklığı, hizalı komşu farkları ve DIS optik akışı modele girer. İki ayrıntı bandı ve yönlü türevler eklenir. Beş artık blok, parlaklık düzeltmesini tahmin eder. Modelin katkısı hareketsiz alanlarda ve geçersiz eşleşmelerde azalır. Ayrıntıları tamamen kaybolmuş kareler, örtülmeler ve hızlı kamera kesmeleri sorunlu kalabilir.

## Kaynaklar

- [Big Buck Bunny 4K](https://commons.wikimedia.org/wiki/File:Big_Buck_Bunny_4K.webm), Blender Foundation, [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/).
- [Elephants Dream](https://commons.wikimedia.org/wiki/File:Elephants_Dream_(2006).webm), Orange Open Movie Team, [CC BY 2.5](https://creativecommons.org/licenses/by/2.5/).
- Proje için üretilen altı sessiz 2D geometrik sahne. Beşi eğitimde, biri doğrulamada.

Wikimedia Commons üzerinden yalnızca görüntü kanalı kullanıldı. Her filmden 24 eğitim parçası ve üç ayrı doğrulama parçası seçildi. Ses, test videosu ve başka modellerin test çıktıları eğitimde kullanılmadı. Görüntüler küçültüldü, kırpıldı ve gri tonlara dönüştürüldü. Hareket yönü, pozlama ve sıkıştırma çeşitlendirildi. Hedef, aynı parçanın bu işlemlerden önceki net orta karesi. Bu deney gerçek hareket bulanıklığının tamamını temsil etmez.

## Yerel eğitim

Ayrı bir veri dizininde yalnızca izinli eğitim ve doğrulama klipleri kullanın. Program dizinin üst seviyesindeki MP4 ve AVI dosyalarını okur. Dosya kökü -140, -143, -146 veya -5 ile bitenler doğrulama kümesine gider. Eğitim için yeni ve boş bir önbellek kullanın. Kaynak klipler repoya dahil edilmez.

```sh
python -m hizli.train_anim2 /path/to/clips --out animasyon2.pt --steps 8000
```

En düşük doğrulama kaybı olan ve işlenmemiş girdiyi geçen kayıt saklanır. Modeli uygulamada denemek için dosyayı models/animasyon2.pt olarak yerleştirin. Önceki modelin dosyasını ayrıca saklayın.

## Ölçüm

95.393 parametreli model M2 üzerinde sıfırdan 8.000 adım eğitildi. 5.836 eğitim ve 721 doğrulama örneği kullanıldı. Eğitimde kullanılmayan 59 ve 95 numaralı video parçalarından dört kısa dizi ayrıldı. Yatay ve çapraz kamera hareketi ile sentetik pozlama uygulandı. Model seçiminde bu dört dizinin sonuçları kullanılmadı. Büyütmeden önce net orta karelere göre ölçülen ortalamalar aşağıdadır.

| Yöntem | PSNR (dB) | SSIM | Titreme ↓ |
| --- | ---: | ---: | ---: |
| Bulanık girdi | 33,12 | 0,9162 | 0,230 |
| Animasyon 1 | 33,51 | 0,9200 | 0,250 |
| Animasyon 2 | 33,96 | 0,9241 | 0,245 |

Titreme için geçerli kare çifti bulunmayan bir dizi ortalamaya dahil edilmedi. Dört dizinin birinde SSIM çok az geriledi. Bu kontrollü testler, başka içeriklerde aynı iyileşmeyi garanti etmez.
