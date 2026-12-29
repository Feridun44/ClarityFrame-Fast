# Detay 7

Detay 6'nın hareket belleği sabit tutuldu. Çıkış, ince doku, iki ölçekli keskinleştirme, yüz, çevre, yazı ve bölgesel ağırlık katmanları yeniden eğitildi. Çıktıdaki yerel kontrast, referansla karşılaştırılır. Düz alanlarda yapay ayrıntı üretmek ve harflerin çevresinde iz bırakmak da hatayı artırır. Yazı tanınıp yeniden çizilmez.

Her örnek art arda beş kareden oluşur. Optik akış, önceki karelerdeki bilgiyi sonraki kareye taşır. Son iki karede görüntü hatası, yerel doku ve hareketle hizalanmış tahmin hatasının değişimi ölçülür. Sahne geçişleri ve güvenilmez hareketler son ölçümde bastırılır. Core ML yolu aynı katmanları kullanır. Detay 7 çıktısında BT.709 renk etiketleri FFmpeg filtresinde de belirtilir.

## Kaynaklar

- [25 çevre videosu ve 6 doğrulama kaynağı](egitim-videolari.md). Temiz, bulanık, gürültülü, düşük çözünürlüklü ve tekrar sıkıştırılmış 1.649 eğitim dizisi. Ayrı sıkıştırmalar farklı videolar olarak sayılmadı.
- [7 yüz videosu ve 2 doğrulama kaynağı](detail4.md). Eğitimde 168 hareketli yüz dizisi.
- [236 yazı ve sembol dizisi](detail5.md). Noto Sans, SIL OFL 1.1. Kullanıcının karşılaştırma videosu ve yüksek çözünürlüklü kopyası eğitim ve model seçiminde kullanılmadı.

## Tekrar çalıştırma

Mevcut ClarityFrame eğitim verileri, PyTorch, Pillow, NumPy, OpenCV ve FFmpeg gerekir. Önce veri dizininde klip, klip-4k, klip-dusuk, klip-internet, klip-temiz ve klip-doku havuzlarını hazırlayın.

```sh
python -m hizli.prepare_motion veri/v4/raw veri/v7
python -m hizli.prepare_signs veri/v4/NotoSans.ttf veri/v7
python -m hizli.prepare_letters veri/v4/NotoSans.ttf veri/v7
python -m hizli.train_restore
```

3.000 adımda 18.000 beş karelik örnek seçildi. Her 150 adımda 120 sabit doğrulama örneği kullanıldı. En kötü göreli hatada %0,3'ten fazla artışa izin verilmedi. 1.500. adım seçildi. Detay 6'ya göre yüzde %1,02, çevrede %0,28 ve yazıda %5,40 daha düşük görüntü hatası, %0,10 daha yüksek zamansal hata ölçüldü. Bu oranlar algılanan kalite artışını ifade etmez.

## Detay 6 ile karşılaştırma

Doğrulama kaynaklarından yeniden seçilen 360 dizide yüz, çevre, yazı ve zamansal hata sırasıyla %0,64, %0,25, %4,57 ve %0,06 azaldı. İki yönlü deney için hazırlanan 45 hareket ve 16 yüz doğrulama kesitinin merkezinde ise görüntü hatası sırasıyla %0,40 ve %0,16 arttı. Bu kesitlerde zamansal hata da %0,53 ve %0,24 arttı. Tüm hareket türlerinde ilerleme gözlenmedi.

240 yapay kodda doğru okunan kod sayısı 157'den 158'e, toplam karakter düzenleme mesafesi 183'ten 193'e çıktı. Yazı doğruluğunda tutarlı kazanım yok.

Aynı 1.602 karede gerçek 1080p ile SSIM 0,932690'dan 0,932927'ye, PSNR 30,7075 dB'den 30,6621 dB'ye geçti. Her iki sürümde Core ML açıktı. 30 fps çıktının her karesi, 60 fps referansın aynı zamandaki karesiyle eşleştirildi. Tekil yol ve altyazı kesitlerinde benzerlik artarken saç, yanak ve sakalda azaldı. Detay 7 isteğe bağlıdır. Varsayılan Detay 5'tir.
