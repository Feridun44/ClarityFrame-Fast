# Akışlı modele doku eğitimi

**Neden:** Akışlı model doğrulamada daha iyi, ama yaprak gibi ince dokuları yumuşak bırakıyor.
Charbonnier kaybı belirsiz yerlerde ortalamayı öğretir. Eğitim bozması da tek sıkıştırmalı.

**Yaklaşımlar**
1. Ağı büyütmek: hız hedefi zaten aşıldı, ortalama sorunu çözülmez.
2. Tek kareli modele GAN: denendi, titreme sınırı aştı.
3. Akışlı modeli GAN, algı ve titreme kaybıyla sürdürmek (seçilen).

**Tasarım**
- Veri: aynı klipler, aynı HR, ikinci bir LR. HR önce H.264 ile sıkıştırılır (yükleme), küçültülür,
  sonra düşük bit hızıyla yeniden sıkıştırılır (0,02-0,1 bit/piksel). Eski klipler de kullanılır.
- Kayıp: Charbonnier + 0,05 VGG + uyarlanan ağırlıklı GAN + titreme.
- Titreme kaybı: hata (çıktı - orijinal) akışla taşındığında kareden kareye değişmemeli.
- VGG ve GAN her adımda dizinin rastgele 3 karesine uygulanır, titreme hepsine.
- Ayırt edici: spektral normlu küçük U-Net, piksel piksel puanlar. Son modele girmez.
- Ara kayıtlar saklanır. En iyisi doğrulama kliplerinde seçilir.

**Kabul ölçütü (doğrulama klipleri):** doku orijinale `akisli` modelinden yakın, titreme orijinalin
en çok 1,5 katı, ızgara veya renk bozulması yok, gözle daha net. SSIM'in biraz düşmesi beklenir.
Hız değişmez. İsviçre çifti yalnızca son testte kullanılır, ayar seçiminde kullanılmaz.

**Değişiklik (kısa deneme sonrası):** 1.500 adımda 3 piksellik ızgara güçlendi. Ağın çıktısı
PixelShuffle'dan sonra hiç birleştirilmiyordu. Çıktı boyutunda 8 kanallı bir düzeltme eklendi
(kare başına yaklaşık 21 ms) ve `izgara` ölçümü karşılaştırmaya girdi.

**Değişiklik (kayıp deneyi sonrası):** Düzeltme katmanı ızgarayı tek başına gidermedi. 300 adımlık
kollarda VGG kaybı ızgarayı artırdı (0,117 -> 0,196) ve dokuyu azalttı (6,3 -> 5,1). Yalnız GAN
dokuyu artırdı (7,4), ızgarayı az değiştirdi (0,137). VGG kaybı çıkarıldı.
Eğitime altı videonun gerçek YouTube 480p/144p ve 1080p/4K çiftleri eklendi. Yedinci video (y02)
yalnızca doğrulamadadır.
