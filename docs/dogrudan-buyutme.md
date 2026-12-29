# Üç kareden doğrudan büyütme

Bu deney tek düğmeli uygulamanın varsayılanını değiştirmez. Yeni ağ, önceki ve sonraki kareyi merkez kareye hizalar. Görüntü dışındaki ve sahne geçişlerindeki komşu örnekleri devre dışı bırakır. Eşleşme hatası yüksek olduğunda komşu katkısını azaltır. Merkez parlaklığından öğrenilen dört alt piksel ile üç artık bloğunun çıktısını toplar. PixelShuffle bu değerleri iki kat çözünürlüğe taşır. Önceki %52 karışım sınırı kaldırıldı. Renkler merkez kareden alınır. Dışa aktarıcının beklediği dört kat boyuta geçiş Lanczos ile yapılır. Bu son adım öğrenilmiş ayrıntı eklemez.

## Eğitim

[Kaynak videolar](egitim-videolari.md) arasından eğitimde 25, doğrulamada 6 video kullanıldı. Aynı 2.685 eğitim ve 262 doğrulama çiftiyle iki tur çalıştırıldı. Hazır önbellekteki kamera hareketi benzetimine ek olarak her dört adımın birinde hizalanmış giriş bantlarına yatay ya da dikey bulanıklık uygulandı. İlk tur 2.400 adım sürdü. Doğrulama puanıyla seçilen 1.800. adımdan başlayan ikinci turda yerel doku enerjisi ve referansla ayrıntı korelasyonu da kayba eklendi. 1.200 adım içinde 800. adım seçildi. Bu iki seçim farklı kayıp işlevleriyle yapıldı.

## Tekrarlama

Projenin Python ortamında, daha önce oluşturulan hareketli kırpma önbelleğiyle çalıştırın. İlk iki komut yeni dosya adı gerektirir. Ölçümde ve dışa aktarmada kayıtlı ağırlıklar kullanılır.

```sh
python -m hizli.direct veri/ayrinti/cache veri/ilk.pt
python -m hizli.direct veri/ayrinti/cache veri/ikinci.pt --initial veri/ilk.pt --steps 1200
python -m hizli.evaluate_direct models/direct.pt models/direct-fine.pt --roots veri/klip veri/klip-4k
python -m hizli.evaluate_direct models/direct.pt models/direct-fine.pt --roots veri/klip veri/klip-4k --simulate --count 10
python -m hizli.direct_render kaynak.mp4 cikti.mp4 models/direct-fine.pt
```

Ölçüm sırası varsayılan, ilk ağ, ikinci ağ ve ikinci ağın doku enerjisine eşlenen keskinleştirme kontrolüdür. Sütunlar SSIM, yüksek frekans hatası, hareket telafili titreşim, doku miktarı ve yüksek frekans korelasyonudur. Düşük hata ve titreşim tercih edilir. Doku miktarının artması tek başına doğru ayrıntı üretildiğini göstermez.

## Sonuçlar

Altı doğrulama videosunun her birinden 20 kare kullanıldı. Bu videolar model seçiminde de kullanıldığı için sonuçlar bağımsız test sayılmaz.

| Sürüm | SSIM | Ayrıntı hatası | Titreşim | Doku |
|---|---:|---:|---:|---:|
| Tek düğme | 0,77312 | 7,209 | 0,29403 | 14,83 |
| Önceki deneysel ağ | 0,77309 | 7,166 | 0,28253 | 14,78 |
| İlk doğrudan ağ | 0,73406 | 7,249 | 0,28100 | 8,23 |
| Doku eğitimli ağ | 0,74776 | 7,348 | 0,32563 | 11,42 |

İkinci karşılaştırmada aynı altı videonun ilk 10 karesine yaklaşık 4,36 piksel uzunluğunda çapraz hareket bulanıklığı uygulandı. Temiz hedefler sabit kaldı. Bu benzetim gerçek çekimdeki tüm hareket türlerini kapsamaz.

| Sürüm | SSIM | Ayrıntı hatası | Titreşim | Doku | Ayrıntı korelasyonu |
|---|---:|---:|---:|---:|---:|
| Tek düğme | 0,57545 | 8,103 | 0,22398 | 4,74 | 0,36782 |
| İlk doğrudan ağ | 0,56049 | 8,164 | 0,25958 | 3,49 | 0,36297 |
| Doku eğitimli ağ | 0,58074 | 8,134 | 0,23867 | 5,05 | 0,36380 |
| Eş dokulu keskinleştirme | 0,57886 | 8,102 | 0,23306 | 5,05 | 0,36755 |

Yapay bulanıklıkta ikinci ağ altı videonun tamamında varsayılandan daha yüksek SSIM aldı. Ancak titreşim ortalama %6,6 arttı. Yüksek frekans korelasyonu eş dokulu keskinleştirmeyi yalnızca üç videoda geçti. Bu nedenle kayıp ayrıntıların doğru geri üretildiği doğrulanmadı. İki ağırlık da deneysel tutuldu.
