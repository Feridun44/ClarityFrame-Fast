# Detay 8

Yapay zekâ → Detay → Detay 8 üzerinden 1080p veya 4K seçilir. Aynı ağırlıklar komut satırında aşağıdaki gibi kullanılır. 1080p için `--uhd` seçeneğini çıkarın.

```sh
python -m hizli.infer input.mp4 output.mp4 --model models/detay7.pt --detay --detay8 models/detay8.pt --uhd
```

## İşleme

[Detay 7](detail7.md) sabit kalır. Önceki ve sonraki karenin parlaklık bilgisi optik akışla güncel kareye taşınır. Sahne değiştiğinde komşunun katkısı sıfırlanır. Renk veya parlaklık farkı büyükse katkı azaltılır. Üç kareden hesaplanan çizgi ve fark bilgisi ayrı bir evrişimli ağda birleştirilir. Düz alanlarda etki azaltılır. Sistem yazıları okuyup görüntüye tekrar basmaz. Bozuk harfler ve rakamlar güvenilir birer kayıt olarak kabul edilmemelidir.

360p girdide 3× taban modeli 1080p üretir. 4K seçildiğinde ikinci ağ parlaklığı 2× büyütür, renkler bikübik büyütülür. Kaynak boyutuna göre son görüntü hedef boyuta indirilir. 720p girdide taban zaten 2160p üretir. Önizleme ve dışa aktarma aynı seçenekleri kullanır. Core ML desteklenen cihazlarda taban modeline uygulanır. Komut satırında `--cipsiz` ile kapatılabilir.

## Eğitim

[Çevre](egitim-videolari.md) ve [yüz](detail4.md) kayıtları CC BY 3.0, CC BY 4.0 veya CC0 koşullarındadır. Harf, sayı ve işaret dizilerinde [Noto Sans](detail5.md) (SIL OFL 1.1) kullanıldı. Kullanıcı videosu ve gerçek 1080p kopyası eğitim ve adım seçimi dışında kaldı.

Yerel eğitim ortamında Detay 7, klip ve klip-4k havuzları, Noto Sans ve hareket/yuz alt dizinlerini içeren iki yönlü deneyin klip-yeni havuzu gereklidir. Harici dizin yalnız okunur.

```sh
mkdir -p veri/v8
python -m hizli.prepare_eight /path/to/experiment/veri
python -m hizli.train_eight
python -m hizli.eval_eight
```

1.545 eğitim örneği ve 189 ayrı doğrulama örneği kullanıldı. Hareketli 560 ek eğitim örneği Türkçe harf, sayı, ok ve sembolleri farklı yüksekliklere ve kenarlara yerleştirir. Her iki katman için 2.400 adım arasından her 150 adımda doğrulama yapıldı. Her grupta en fazla %1 gerileme koşuluyla ortalama ve en kötü göreli hata birlikte değerlendirildi. İki katmanda da son adım seçildi. 2× katmanın doğrulaması temiz hedefin yarıya indirildiği yapay çiftler üzerindedir. Gerçek 4K doğruluğunu kanıtlamaz.

## Görüntü ve yazı denetimi

İlk sürümün soluklaştırdığı ince çizgiler için 7 × 7 komşuluklardaki kontrastı karşılaştıran, piksel başına değişimi sınırlı bir düzeltme eklendi. Düz renk alanları değiştirmez. İlk tam video karşılaştırmasından sonra bu değişiklik yapıldığı için aşağıdaki video geliştirme örneğidir. Eğitim verisi veya bağımsız başarı kanıtı değildir.

- Doğrulama parçalarının dıştaki 24 pikselinde ortalama parlaklık hatası Detay 7'ye göre yazı ve sembollerde %1,88, çevrede %0,15 azaldı. Yüzde %0,12 arttı.
- 240 hareketli yapay kodun üçüncü karesinde tam okuma sayısı Detay 7, Detay 8 ve Detay 8 4K sırasıyla 145, 147, 143. Karakter düzenleme mesafesi 202, 186, 184. Bu test önceki sürümlerin son kare testinden farklıdır. Sonraki kare katkısını da kullanmak için ortadaki karelerden biri seçildi.
- 1.602 kare, 360 × 640, 30 fps. 1080 × 1920 referansın aynı zamandaki 60 fps karelerine göre SSIM / PSNR değerleri Detay 7 için 0,932927 / 30,662 dB, Detay 8 için 0,932501 / 30,607 dB, Detay 8 4K için 0,932247 / 30,585 dB. 4K ölçümden önce alan ortalamasıyla 1080p'ye indirildi.
- Aynı yol kesitinde gri tonlu SSIM 0,7416 → 0,7461 → 0,7450. Aynı altyazıda 0,8517 → 0,8494 → 0,8519. Altyazı parlaklığında 95. ve 5. yüzdelik arası fark 228 → 229 → 228, referans 255.

Bu uygulama özgün bir üç kareli düzeltmedir. BasicVSR++ ve NCAP ağırlıkları kullanılmaz. Detay 8 isteğe bağlıdır.

107 karede sol, orta ve sağ şeritteki ince çizgilerin referansla kosinüs benzerliği Detay 7'de 0,4838 / 0,5642 / 0,5211, Detay 8'de 0,4828 / 0,5641 / 0,5189, 1080p'ye indirilen 4K'da 0,4829 / 0,5640 / 0,5184 ölçüldü. Detay 8'de ince doku kontrastı artsa da kenarlarda konumsal doğruluk artmadı.
