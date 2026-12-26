# Komşu kareleri kullanan model

**Neden:** Tek kareli pilot (32 kanal, 8 katman) girişten net, fakat yaprak gibi ince
dokularda gerçek ayrıntı üretemiyor. VGG ve GAN kayıpları titremeyi sınırın üstüne çıkardı.
Eksik ayrıntının bir kısmı komşu karelerde var.

**Yaklaşımlar**
1. Beş kareyi yan yana vermek: basit, ama büyük harekette hizalama yapamaz.
2. Akışla hizalanan özyinelemeli durum (seçilen): önceki karelerin bilgisi optik akışla
   yeni kareye taşınır. Kare başına tek geçiş yapılır, birikim titremeyi de azaltabilir.
3. İki yönlü özyineleme: daha iyi olabilir, ama videonun tamamını bellekte ister.

**Tasarım**
- Akış: DIS, düşük çözünürlüklü gri karelerde, geçerli kareden öncekine.
- İlk karede ve sahne kesmesinde akış kare dışını gösterir, durum böylece sıfırlanır.
- Ağ: [kare, hizalanmış durum] -> evrişim -> artık bloklar -> durum -> 3x PixelShuffle + bikübik.
- Kayıp: Charbonnier. Algısal kayıp ve GAN yok.
- Ağırlıkların hareketli ortalaması kaydedilir, eğitim kesilirse kaldığı yerden sürer.
- Veri: mevcut 16 eğitim videosundan daha fazla klip. Doğrulama klipleri değişmez.

**Kabul ölçütü (doğrulama klipleri):** SSIM ve algı farkı `l1devam` modelinden iyi,
titreme orijinalin en çok 1,5 katı, uçtan uca en çok 100 ms/kare. Uzun videoda birikim
bozulması olmamalı. İsviçre çifti yalnızca son testte kullanılır.
