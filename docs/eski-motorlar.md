# Eski komut satırı motorları

Bu sayfa `core.sh` ile çalışan, yapay zekâ modundan önceki deneysel motorları anlatır. Komutları deponun kök klasöründe çalıştırın.

## Deneysel 1080p motoru

macOS veya Linux üzerinde bir C derleyicisi, FFmpeg ve FFprobe ile çalıştırın.

```bash
bash core.sh input.mp4 output.mp4 82
```

Son sayı 0–100 arası keskinliktir. Yatay, döndürülmemiş, sabit kare hızlı, kare pikselli SDR BT.709 ve MP4 uyumlu ses içeren dosyalar için tasarlandı. Girdi boyutları çift olmalı. Ortadan 16:9 kırpar. İlk ses akışını kopyalar.

clarity.c, kübik örnekleme ve yerel parlaklık aralığıyla sınırlı kenar iyileştirmesini doğrudan YUV düzlemlerinde uygular. Eğitimli model kullanmaz. Hareket düzeltmesi kapalıyken kareleri bağımsız işler. Bu sürüm komut satırında çalışır. Uygulama içindeki Hızlı mod önceki FFmpeg filtrelerini kullanır. Yeni testler cc veya clang gerektirir.

### Core v2

Kenar yönünü belirlerken yatay ve dikey değişimler birlikte değerlendirilir. 4×4 komşuluğun ton aralığı netleştirme eğrisini belirler. Nihai parlaklık 2×2 hücrenin sınırları içinde kalır. Kazanç üst sınırı, ton geçişinin tersine dönmesini önler.

`python3 -m unittest test_native` komutu 2,25× büyütmede ve 82 keskinlikte sentetik eğik kenarları sınar. %50 parlaklık geçişinin ideal konumdan RMS sapması aşağıda çıktı pikseli cinsindendir. Düşük değer daha iyi konum doğruluğunu gösterir. Bu ölçüm gerçek videonun genel kalite puanı değildir.

| Açı | Core v1 | Core v2 |
| --- | ---: | ---: |
| 5° | 0,254 | 0,138 |
| 15° | 0,230 | 0,142 |
| 30° | 0,182 | 0,129 |
| 45° | 0,183 | 0,127 |

### Hareket bulanıklığı azaltma

Komut satırında dördüncü sayı hareket düzeltme gücüdür. Varsayılan 0 kapalı, 60 dengeli, 100 güçlüdür. Beşinci parametre isteğe bağlıdır. Yalnızca 848×480 karanlık SDR klipler için hazırlanan `dusk` renk eğrisini etkinleştirir. Test klibinde kullanılan ayarlar aşağıdadır.

```bash
CF_CRF=15 bash core.sh input.mp4 output.mp4 78 100 dusk
```

Hareket düzeltmesi tek başına da çalışır. Başka boyutlar için son parametreyi kaldırın. Yatay, sabit hızlı ve en az 18×18 çift piksel boyutlu giriş kullanın. Bu aşama masaüstü arayüzüne henüz bağlanmadı.

Motor, önceki ve sonraki karelerde 16 piksel aralıklarla benzer bölgeleri arar. Tek yönlü kenarlarda yalnızca kenara dik hareketi kullanır. Eşleşme kalitesi, hareket tutarlılığı ve yerel kontrast ile düzeltmeyi sınırlar. Motion v2, eşleşen komşu karelerin parlaklık ayrıntısını da kullanır. İlk ve son kare, tespit edilen kesmeler ve flaşlar hareket düzeltmesinden geçmez. Hızlı hareket, tekrar eden doku ve örtülmelerde detay kaybı veya ince haleler kalabilir.

`python3 -m unittest test_motion` ile durağan sahne, flaş, eksik veri, renk kanalları ve bilinen yatay bulanıklık sınanır. Sentetik sonuç gerçek video kalitesini ölçmez.

### Motion v2 ve büyük ekran ayarı

Test çıktısını üretmek için kaynak 848×480 kliple çalıştırın.

```bash
CF_CRF=14 bash core.sh input.mp4 output.mp4 78 100 dusk display
```

Farklı boyutlarda veya renk düzenlemesi gerekmeyen SDR kliplerde `dusk` yerine `0` kullanın. Son parametre olan `display` isteğe bağlıdır. Kaynak parlaklık kanalında iki adım sınırlı ters bulanıklaştırma uygular. Düzeltme haritası yumuşatılır, ardından 1920×1080 boyutuna geçilir. Bu mod yeni bir yapay zekâ modeli içermez.

Motion v2 her komşunun hareketini ters eşleştirmeyle kontrol eder ve konumu yarım piksele kadar düzeltir. Benzer yön ve parlaklığa sahip daha net kenarlardan yüksek frekans farklarını ağırlıklı olarak aktarır. Sahne kesmelerinde ve düşük güvenli alanlarda aktarım yapmaz. Üç karenin tamamında kaybolmuş doku geri getirilemez. Güçlü ayarda parıltı ve tırtık görülebilir.

`CF_STATS=1` ile standart hata akışına işlenen kare indeksi, hareket aşamasında değişen piksel sayısı ve komşu ayrıntı katkısı en az yarım parlaklık birimi olan piksel sayısı yazılır. İlk ve son kare ile kesmeler bu listeye girmez.

### Motion v3 • yedi kare

Aynı kaynağı iki pencereyle işlemek için aşağıdaki komutları kullanın. İçerik 848×480 değilse dusk yerine 0 verin.

```bash
CF_WINDOW=3 CF_CRF=14 bash core.sh input.mp4 v2.mp4 78 100 dusk display
CF_WINDOW=7 CF_CRF=14 bash core.sh input.mp4 v3.mp4 78 100 dusk display
```

Hareket düzeltmesi açıkken varsayılan pencere 7 karedir. Merkezin iki yanındaki en fazla üçer kare incelenir. Klip sınırında ve algılanan kesmelerde pencere kısalır. İlk ve son kare hareket düzeltmesinden geçmez. Komut satırı sürümünde çalışır.

Yakın iki komşudan alınan v2 düzeltmesi korunur. Daha uzak karelerde tahmini hareket çevresinde yeni eşleşme aranır. Ters eşleşme, yön ve parlaklık denetimlerinden geçen daha güçlü adayın yalnızca ek katkısı alınır. Her blokta bu katkı en fazla 8 parlaklık seviyesidir. Bloklar örtüşen üçgen ağırlıklarla birleştirilir. Aşırı hızlı hareketlerde ve örtülmelerde sonuç v2 ile aynı kalabilir. Yanlış eşleşme, titreşim ve hale riski tamamen giderilmemiştir.

CF_STATS artık dördüncü sütunda uzak kare katkısı en az yarım parlaklık birimi olan piksel sayısını da verir. Bu değer kalite puanı değildir. Testler ikinci ve üçüncü komşuları ayrı ayrı, altı kesme konumunu, kısa klipleri ve hareketli şekilleri kapsar.

### v4 • Referanstan öğrenen büyütme

Bu deneysel komut satırı modu 848×480 SDR yatay klipler içindir. Ses ilk akıştan kopyalanır. Model hesaplamaları için C11 derleyicisi ve video için FFmpeg gerekir. Aşağıdaki komut önce yedi kareli hareket düzeltmesini, ardından renk ayarını ve öğrenilmiş büyütmeyi uygular.

```bash
CF_MODEL=custom.bin CF_DETAIL=1 CF_WINDOW=7 CF_CRF=14 bash core.sh input.mp4 output.mp4 78 100 dusk reference
```

Bu modda ayrıntı miktarını üçüncü argüman yerine CF_DETAIL belirler. 0 kübik tabanı, 1 varsayılan tahmini seçer. Üst sınır 3. Aşırı değerler ince çizgilerde titreme, taşlarda pütür ve parlak kenarlarda hale oluşturabilir. Son aşamada hafif kontrast ve doygunluk artışı vardır.

Model, 5×5 parlaklık bölgelerini kenar yönüne ve dokuya göre dokuz sınıfta değerlendirir. Her sınıf için dört çıkış konumuna ait doğrusal filtreleri düzenlileştirilmiş en küçük karelerle öğrenir. Parlaklık farkını yerel aralıkla sınırlar. 1696×960 ara çıktı orantılı biçimde büyütülüp merkezden 1920×1080 boyutuna kırpılır. Kaybolmuş gerçek ayrıntıların geri kazanımı garanti edilmez.

Bu modun modeli pakete dahil değildir, önce kendi modelinizi eğitin. Model 900 adet float32 katsayıdan oluşur ve eğitildiği makinenin işlemci bayt sıralamasını kullanır.

Eğitim için kullanma hakkınız olan temiz, tercihen 640×384 görüntüler verin. Çeşitli kenarlar gereklidir. Çok az örnek içeren bir sınıf olursa eğitim hata verir.

```bash
bash train-reference.sh custom.bin clean1.png clean2.png
CF_MODEL=custom.bin bash core.sh input.mp4 output.mp4 78 100 dusk reference
```
