# ClarityFrame V2 · İlk deney turu

**Karar** — 3cf359d sürümünün yerel aktarım açık Maksimum Kalite akışı korunuyor. Birleşik L normal videoda doku hatasını %1,96 artırdı. Sürekli bulanık 6/6 örnekte SSIM yükseldi ama fark görsel olarak küçük. En iyi ortalama zamansal kararlılığı T verdi. T bulanık örneklerin hepsinde küçük bir SSIM kaybına neden oldu. Otomatik geçiş için henüz yeterli kanıt yok.

## Deney

V05, 06, 15, 20, 25 ve 30 kaynaklarının ilk doğrulama kırpımlarından 12'şer kare, 128×128 → 384×384. Aynı içeriğin normal ve ek yönlü pozlamalı sürümleri. Toplam 72 farklı hedef kare ve 144 giriş. A'nın 4× çıktısı alan ortalamasıyla 3× boyuta indirilip sabitlendi. Normal, ek pozlama uygulanmadığı anlamına gelir. Bu altı kaynak yeni birleştirme eğitiminden ayrı tutuldu. Önceki geliştirmelerde kullanıldıkları için nihai kör test sayılmazlar.

SSIM yükseldikçe yapısal benzerlik artar. Doku sütunu yüksek frekanslı parlaklık bandında ortalama mutlak hata, titreme sütunu projenin geçerli kare çiftlerindeki zamansal ölçüsüdür. İkisinde de küçük değer iyi. Her hücre altı kesitin eşit ağırlıklı ortalamasıdır.

### Sürekli bulanık

|Deney|SSIM|PSNR dB|Doku|Titreme|Hareket telafili hata değişimi|
|---|---:|---:|---:|---:|---:|
|A|0.57326|22.56434|8.15352|0.21868|4.89394|
|B|0.57850|22.61073|8.15270|0.22201|4.88840|
|C|0.57314|22.56276|8.15424|0.21907|4.89861|
|D|0.57324|22.56411|8.15358|0.21872|4.89453|
|E|0.57215|22.55265|8.15478|0.22679|4.88712|
|F|0.56753|22.48262|8.16788|0.26900|4.87712|
|G|0.57990|22.59882|8.15259|0.24456|4.96351|
|H|0.57325|22.56412|8.15357|0.21869|4.89451|
|I|0.57413|22.57147|8.15255|0.22386|4.90105|
|J|0.57324|22.56411|8.15358|0.21872|4.89453|
|K|0.57495|22.57858|8.14977|0.22769|4.90815|
|L|0.57843|22.59093|8.14146|0.21756|4.88723|
|T|0.57238|22.55591|8.15757|0.19518|4.88293|

### Normal

|Deney|SSIM|PSNR dB|Doku|Titreme|Hareket telafili hata değişimi|
|---|---:|---:|---:|---:|---:|
|A|0.77414|25.19268|7.10893|0.28906|4.95804|
|B|0.76757|24.08848|7.32159|0.29164|5.19978|
|C|0.77368|25.18228|7.11231|0.28804|4.96756|
|D|0.77413|25.19210|7.10911|0.28907|4.95832|
|E|0.77532|25.30285|7.07889|0.29181|4.93134|
|F|0.77887|25.74725|6.96471|0.30741|4.84516|
|G|0.76457|24.47090|7.48359|0.29240|5.28765|
|H|0.77413|25.19210|7.10911|0.28907|4.95831|
|I|0.77377|25.08757|7.13428|0.29119|5.00012|
|J|0.77413|25.19210|7.10911|0.28907|4.95832|
|K|0.77304|25.03048|7.17718|0.29101|5.02496|
|L|0.77280|24.96899|7.24797|0.26479|4.93653|
|T|0.77440|25.28560|7.03083|0.25621|4.76714|

## On aşamanın durumu

1. **Temel A.** Aynı çıktıyı bütün adaylara verdik. HR hedef yalnız ölçümde kullanıldı. Aşağıdaki aşamalar birbirine eklenerek ilerlemiyor. E–K ve T ayrı ayrı D üzerinden ölçüldü.
2. **Bölgesel seçim B/C.** B merkez karedeki netlik haritasını kullanır. C tam piksel hizalanmış komşulardan ayrıntı taşır. 8–128 piksel aralığında beş ölçek, 3–49 kare arasında yedi pencere ve 1/2/3/5 referans seçimi denendi. V17 ve V18 üzerinde sentetik harekette ortalama PSNR 3 karede 32,69, 15 ve 49 karede 33,31 dB oldu. Daha fazla kare yararı garanti etmiyor.
3. **Alt piksel D.** Claude’un hizalama kodu ve çift yönlü DIS akışı kullanıldı. Bilinen 36 ötelemede sürekli ECC ortalama hatası 0,0225 piksel, gürültü standart sapması 3 iken 0,0263 piksel. Bunlar kamera ötelemesi sonuçları. Yerel nesne hareketinde aynı doğruluk kanıtlanmadı.
4. **Geri projeksiyon E/F.** Bir ve beş adımlı gözlem düzeltmesi. Tam bilinen dokuz kaymada 15 adımda çizgi hedefi 11,96 → 13,93 dB. F normal örneklerde en yüksek ortalama SSIM'i verdi ama bulanık 6/6 örnekte A'nın gerisine düştü. Hareketli pozlamayı hesaba katmayan gözlem modeli olası bir neden.
5. **Bulanıklık I.** Hareket yönü ve destek miktarıyla sınırlı düzeltme. Önceki 8000 adımlık DSTNet+ deneyi ayrı tutuldu. Normal kesitlerde o model de kayıp verdi. I içinde DSTNet+ yok.
6. **Öğrenilmiş birleştirme G ve dikkat H.** 12 ayrı kaynaktan üçer merkez karede beş katsayı ridge regresyonu ile öğrenildi. Eğitimde kübik taban, ölçümde A kullanılması bir sınırlama. H elle tanımlı göreli ağırlıklandırma. Yeni bir derin dikkat ağı eğitilmedi.
7. **Bellek J.** Sekiz kare aralıklı en fazla üç kayıt. 12 karelik deneyde D ile sonuç aynı. V17 ve V18'de 16 kare önceki aynı temiz görüntüyü yapay olarak geri çağırınca düşük çözünürlükte 36,45 → 39,47 ve 23,60 → 27,67 dB görüldü. Gerçek uzun sahne testi açık.
8. **Doku K.** Girdiyle işareti uyuşan yüksek frekanslar sınırlı güçlendirildi. Yazı veya yüz doğruluğu ayrıca ölçülmedi.
9. **Zamansal T.** D üzerine hareket telafili bant düzeltmesi normal titremeyi %11,4, bulanık titremeyi %10,7 düşürdü. V15 bulanık kesitinde L akış testi önbellekteki A üzerine 12 karede 5,42 saniye, süreç tepe belleği yaklaşık 447 MiB. Toplu L ile piksel farkı sıfır. Pencere sırası 1000 girdiyle sınandı. Tam boy video, 4K bellek ve sahne kesmelerinin tamamı doğrulanmadı.
10. **Birleşik L.** D, dikkat, bellek, beş adım, öğrenilmiş düzeltme, yönlü düzeltme, doku ve zamansal filtre. Normal SSIM kaybı 0,00134 ile ortalama sınır içinde olsa da V25 tek başına 0,00968 kaybetti. Bulanık SSIM artışı 0,00517 ile 0,015 hedefinin altında. Doku hatası %0,15 ve titreme %0,51 azaldı. Hedefler %5 ve %10. Bir sonraki deneyde gözlem modeline pozlama eklenmeli, G doğrudan A çıktılarında eğitilmeli ve yeni kaynaklarla doğrulanmalı.

## Yöntem seçimi ve kaynaklar

- [BasicVSR](https://arxiv.org/abs/2012.02181) ve [BasicVSR++](https://arxiv.org/abs/2104.13371) komşu özelliklerini taşımak için hizalama kullanır. [RealBasicVSR](https://arxiv.org/abs/2111.12704) bozulmaların yayılmasına odaklanır. Bu deneyde sınırlı tampon ve güven maskeleri seçildi.
- [EDVR](https://openaccess.thecvf.com/content_CVPRW_2019/papers/NTIRE/Wang_EDVR_Video_Restoration_With_Enhanced_Deformable_Convolutional_Networks_CVPRW_2019_paper.pdf), [VRT](https://arxiv.org/abs/2201.12288) ve [RVRT](https://arxiv.org/abs/2206.02146) öğrenilmiş hizalama ve dikkat için adaylar. Uzun dizilerde özellik belleği ve özel operatörlerin M2 uyumluluğu ayrıca ölçülmeli.
- [Çok kareli fotoğraf birleştirme](https://arxiv.org/abs/1905.03277) ve [Deep Burst SR](https://arxiv.org/abs/2101.10997) farklı alt piksel örneklerinin değerini gösteriyor. [Irani ve Peleg](https://www.cs.huji.ac.il/~peleg/papers/icpr90-SuperResolutionSequences.pdf) gözlem hatasını geri yansıtma yaklaşımına temel sağlıyor.
- [RAFT](https://arxiv.org/abs/2003.12039) ve [GMFlow](https://arxiv.org/abs/2111.13680) hareket tahmini adayları. Yoğun eşleştirme maliyeti nedeniyle ilk turda CPU üzerinde DIS ve seyrek LK ölçüldü. [DSTNet+](https://github.com/sunny2109/DSTNet-plus) önceki deneyde kullanıldı. [VideoGigaGAN](https://arxiv.org/abs/2404.12388) gibi üretici yöntemlerde yazı ve yüz sadakati ayrıca sınanmalı.

Bağlantılar araştırma kaynaklarıdır. Yeni harici model ağırlığı dağıtılmadı. Görüntüleyicide V05 ve V15 CC0, V06, V20 ve V25 CC BY 3.0, V30 CC BY 4.0. Eser, sahibi ve bağlantısı görüntüleyicide bulunur. Sistem yazı tipi kullanıldı. Müzik yok.

## Yerel tekrar

Proje sanal ortamında, mevcut veri ve model dizinleriyle boş bir deney klasörü kullanın.

```sh
mkdir -p veri/v2-yeni
python -m hizli.v2_bench veri/v2-yeni
python -m hizli.v2_probe veri/v2-yeni
python -m hizli.v2_eval veri/v2-yeni
python -m hizli.v2_report veri/v2-yeni V2.html
```
