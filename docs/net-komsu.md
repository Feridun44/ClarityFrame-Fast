# En net komşu kareden ayrıntı aktarımı

Bu deney aktarım kapalıyken ölçülen sonuçları temel alır. [Sonraki karşılaştırma](hareket-secimi.md) sonucunda bölgesel aktarım uygulamanın tek düğmeli akışına eklendi. Önceki doğrudan büyütme ağı bu deneyde kullanılmadı.

## Uygulama

Claude'un denediği yöntem, aynı sahnede her yönde en fazla 12 kare tarayıp netlik ve uzaklığa göre birer kare seçer. En yakın iki komşu da adaydır. İleri ve geri optik akış tutarsızsa, örnek görüntü dışındaysa veya hizalanmış geniş renk alanları uyuşmuyorsa katkı azaltılır. Adaylardan yalnızca parlaklık ayrıntısı taşınır. Değişim kanal başına en fazla 14 seviyedir. Sahne değişiminde pencere ve akış önbelleği sıfırlanır.

Claude'un sabit 0,8 katsayılı denemesinde dört ayrı videonun 240p ve 360p sürümlerinde titreşim sekiz durumun tamamında düştü. Tek düğmeli akışta ortalama değerler 240p için 0,370 → 0,355 ve 360p için 0,252 → 0,224 oldu. Aşağıdaki ölçümler farklı deneylerdir.

## Eğitim

[Kaynaklar ve lisanslar](egitim-videolari.md) kapsamındaki 25 videodan 457 klip kullanıldı. Her klipten bir merkez kare seçildi. Eğitim ve doğrulama kaynak kimlikleri ayrıdır. Bu turda büyütücü sabit tutuldu. Eğitim, aktarım katsayılarını düzenlileştirilmiş en küçük kareler yöntemiyle öğrendi.

- İlk model, özgün ve yönlü bulanıklaştırılmış 914 merkez örneğinden iki katsayı öğrendi. Yerel çizgilerle uyuma göre katkı 0,319 ile 1 arasında değişir.
- Bölgesel model, aynı girdilere komşu karelerin ortalamasını da ekler. 1.371 örnek üzerinden değişim büyüklüğüne ve yerel çizgilerle uyuma göre 64 katsayı öğrenir. Net bölgelerde değişime daha yüksek ceza verir.

## Altı doğrulama videosu

v05, v06, v15, v20, v25, v30 kaynaklarının ilk 20 karesi kullanıldı. Temiz hedefler 384 × 384 boyutundadır. Titreşim, geçerli kare çiftlerinde hareket telafisinden sonra ölçüldü. SSIM ve ayrıntı korelasyonu yüksek, titreşim ve ayrıntı hatası düşük olduğunda daha iyi sonuç elde edilir. Doku miktarına gürültü de dahildir.

| Yöntem | SSIM | Ayrıntı hatası | Titreşim | Doku | Ayrıntı korelasyonu |
|---|---:|---:|---:|---:|---:|
| Aktarım kapalı | 0,77312 | 7,209 | 0,29403 | 14,83 | 0,68956 |
| İlk model | 0,76564 | 7,133 | 0,23781 | 13,75 | 0,67969 |
| Bölgesel | 0,77222 | 7,186 | 0,28161 | 14,63 | 0,68833 |

İlk model titreşimi %19,1, bölgesel model %4,2 azalttı. Doku miktarı sırasıyla %7,3 ve %1,3 azaldı. İki model de altı videonun tamamında titreşimi düşürdü.

## Aralıklı bulanıklık

Her üç kareden birine yönlü bulanıklık veya çevredeki en fazla beş karenin ortalaması uygulandı. Giriş çözünürlüğünde, büyütmeden önce özgün kareyle SSIM ölçüldü. Her sütun yalnızca ilgili kareler üzerinden hesaplandı. Bu ölçüm 60 fps kamera çekimi değildir.

| Yöntem | Yönlü bulanık | Değiştirilmemiş komşu | Kare ortalaması | Değiştirilmemiş komşu |
|---|---:|---:|---:|---:|
| Aktarım kapalı | 0,79508 | 1 | 0,85682 | 1 |
| Sabit 0,8 | 0,91565 | 0,98178 | 0,88655 | 0,98244 |
| İlk model | 0,92036 | 0,99353 | 0,88336 | 0,99372 |
| Bölgesel | 0,92951 | 0,99949 | 0,88960 | 0,99947 |

## Sürekli bulanıklık

Her klibin ilk 10 karesinin tamamına yaklaşık 4,36 piksellik çapraz bulanıklık eklendi. Büyütme sonrasında temiz hedefle karşılaştırıldı.

| Yöntem | SSIM | Titreşim | Ayrıntı korelasyonu |
|---|---:|---:|---:|
| Aktarım kapalı | 0,57545 | 0,22398 | 0,36782 |
| İlk model | 0,57406 | 0,21182 | 0,36451 |
| Bölgesel | 0,57543 | 0,21966 | 0,36729 |

Komşular da bulanık olduğunda doğru ayrıntı geri kazanımı doğrulanmadı. Titreşimdeki düşüş tek başına hareket bulanıklığının giderildiğini göstermez.

## Tekrarlama

Projenin yerel Python ortamında eğitim çıktısı için yeni dosya adı kullanın. Ölçüm ve video komutları depodaki models/peak.json ile models/peak-local.json dosyalarını okur. Son iki komut ayrı hedef dosyaları gerektirir. Tam video akışı Apple MPS kullanır.

```sh
python -m hizli.train_peak veri/ilk-kazanc.json veri/klip veri/klip-4k
python -m hizli.train_peak_local veri/yerel-kazanc.json veri/klip veri/klip-4k
python -m hizli.check_peak veri/klip veri/klip-4k
python -m hizli.check_peak --average veri/klip veri/klip-4k
python -m hizli.evaluate_peak veri/klip veri/klip-4k
python -m hizli.evaluate_peak --local veri/klip veri/klip-4k
python -m hizli.evaluate_peak --simulate veri/klip veri/klip-4k
python -m hizli.evaluate_peak --simulate --local veri/klip veri/klip-4k
python -m hizli.peak kaynak.mp4 komsu.mp4
python -m hizli.peak --local kaynak.mp4 bolgesel.mp4
```
