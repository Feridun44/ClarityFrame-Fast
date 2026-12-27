# Detay 6

[Detay 5](detail5.md) ağırlıklarından başlar. Yüz, çevre ve yazı uzmanları ile bölgesel ağırlıkları hesaplayan ağ, son görüntüdeki hataya göre birlikte güncellenir. Hareket belleği ve önceki katmanlar sabittir. Yeni bir keskinlik filtresi eklenmez.

## Yerel eğitim

Detay 5'in aynı kaynakları ve eğitim/doğrulama ayrımı kullanıldı. Kaynak ve lisans kayıtları [yüz](detail4.md), [çevre](detail.md) ve [yazı ile ek çevre verileri](detail5.md) belgelerindedir. Test videosu ve yüksek çözünürlüklü karşılığı eğitime veya adım seçimine katılmadı.

Mevcut çevre dizileri, ham yüz videoları ve Noto Sans ile modelin Python ortamında çalıştırın.

```sh
python -m hizli.prepare_motion veri/v4/raw veri/v6
python -m hizli.prepare_signs veri/v4/NotoSans.ttf veri/v6
python -m hizli.prepare_letters veri/v4/NotoSans.ttf veri/v6
python -m hizli.train_joint
```

Her adımda her gruptan iki adet dört karelik dizi kullanılır. Parlaklık ve doku hatasına yatay ve dikey fark hatası eklenir. 1.600 adım boyunca her 100 adımda sabit 192 doğrulama parçası değerlendirilir. Seçim puanında ortalama göreli hatanın ağırlığı %75, en yüksek göreli hatanın ağırlığı %25'tir. Herhangi bir grupta %0,2'den fazla gerileme kabul edilmez. Seçilen 900. adımda hata Detay 5'e göre yüzlerde %0,028, çevrede %0,029 ve yazıda %0,136 azaldı.

## Sınırlamalar

Hızlandırma açık 1.602 karelik bir 360p → 1080p denemesinde Detay 5 ve 6 sırasıyla 0,932753 ve 0,932690 SSIM, 30,6919 ve 30,7075 dB PSNR verdi. Aynı zaman damgasındaki 60 fps referans kareleri kullanıldı. Sonuçlar tutarlı bir üstünlük göstermediği için Detay 5 varsayılan kaldı. Küçük yazılarda karakter hataları olabilir.

Ayrı bir seçimle doğrulama havuzundan 300 parçada eski görüntü hatası ölçütü yüzlerde %0,012, çevrede %0,045 ve yazıda %0,229 azaldı. Bunlar bağımsız yeni videolar değildir. Tesseract ile 240 hareketli yapay kodun tam okuma sayısı 150'den 157'ye çıktı. Toplam karakter düzenleme mesafesi 185'ten 183'e indi. Gerçek videodaki altyazı kesitinde benzerlik azaldı. Yapay kod testi gerçek yazı doğruluğunu garanti etmez.

```sh
python -c "from hizli.eval_codes import evaluate; evaluate('veri/v4/NotoSans.ttf', (5,6), seed=6062, count=240)"
```
