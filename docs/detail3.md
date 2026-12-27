# Detay 3

Detay 2’nin son düzeltme katmanları 1.500 adım eğitildi. Doğal ve Keskin
modeli, hareket katmanları ve büyütme katmanları değişmedi. Düz renklerdeki
düzenli ızgarayı sınırlamak için sabit renkli bir dizideki piksel sapması
kayıp fonksiyonuna eklendi.

[Portre kaynakları ve lisanslar](detail3-sources.md) · [Çevre kaynakları](detail.md)

## Yerel eğitim

`python -m hizli.train_portrait KLASÖR` komutu Detay 2 ağırlıklarını ve
`veri/klip`, `veri/klip-doku`, `veri/klip-internet` klasörlerindeki eşlenmiş
klipleri kullanır. En iyi doğrulama ortalamasına sahip aday
`models/detay3.pt` olarak kaydedilir. Önceki sürümleri koruyun.

KLASÖR içinde yüz kutusunun iki katı genişlikte, yansıtmalı kenar dolgulu,
576 × 576 piksel PNG portreler bulunur. `split.json` dosyası uzantısız
dosya adlarını `train` ya da `val` grubuna eşler. Sakallı portrelerin
dosya adı b ile başlar. Klasördeki görseller depoya dahil edilmez.

56 eğitim portresinin 9’u sakallı yüzlerdir. 12 ayrı doğrulama portresinin
2’si sakallıdır. Ayrım fotoğraf bazındadır. Aynı kişinin başka bir fotoğrafta
bulunmadığı garanti edilmez. Her adımda dört fotoğraf parçası ve iki hareketli
çevre parçası kullanılır. Fotoğraf parçaları küçültülür, bulanıklaştırılır ve
JPEG ile sıkıştırılır. Her biri üç kare boyunca sabit tutulur. Bu yöntem gerçek
yüz hareketlerini temsil etmez. Çevre örnekleri 750 kliplik havuzdan seçilir.

## Doğrulama

Sabit 16 grupta ölçülen ortalama kayıp 0,047448’den 0,047277’ye indi.
En iyi adım 1.300 oldu. Saç çizgisi ve yanak grubunda hata yaklaşık %1,07,
çene ve karışık portre grubunda %0,55 azaldı. Çevre grubunda %0,12 arttı.
Bunlar eğitim kaybı ölçümleridir. Algılanan görüntü kalitesini doğrudan ölçmez.
