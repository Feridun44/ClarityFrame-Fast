# Faz 8 ve koruma maskesi

Claude'un 3.322 adımlık son EMA ağırlığı kullanıldı. Eğitim günlüğünde 488 eğitim ve 40 doğrulama kesiti bildirildi. Hazırlanan 540 kesitin tamamı eğitimde kullanılmadı. Deney dalı üretim akışını değiştirmez.

## Deney düzeni

Önceki koruma deneyinin V05, V06, V15, V20, V25 ve V30 kaynakları ve aynı kareleri kullanıldı. Her kaynaktan normal, gerçek hareket, hareketli bölgeye ek pozlama ve tüm kareye ek pozlama koşulları ölçüldü. Her kesitte 12 kare var. Dört koşulun bazıları aynı hedef görüntüyü paylaşıyor. Bunlar geliştirme sonuçlarıdır. Tam uzunlukta 1080p veya 4K testi yapılmadı.

128×128 BGR giriş ve sabit 384×384 Maksimum Kalite çıktısı kullanıldı. Claude'un yerel ozellik işlevi ve Uretken ağı en çok yedi kareyle çalıştırıldı. Sınırlarda yalnız mevcut kareler kullanıldı. CPU'da hazırlanan özellikler ve son ağırlıkla parlaklık farkı üç renk kanalına eklendi. Claude'un ayrı testinde ara çıktı 4×, buradaki karşılaştırmada önceki turla aynı 3× taban kullanıldı. İki ölçüm dizisinin sayıları doğrudan karşılaştırılamaz.

- Korumalı V2 önceki deneyin kayıtlı sonucudur.
- Faz 8 üretken çıkışın tamamını kullanır. Maskeli Faz 8 bu sonucu Maksimum Kalite ile karıştırır.
- Maskeli yarım güç Claude'un taban ve üretken parlaklık tahminlerinin ortalamasını alıp aynı maskeyi uygular.
- V2 + sınırlı doku, üretken tahmin ile ağ tabanının yüksek frekans farkını önceki korumalı V2 üzerine ekler. Yalnız yerel doku yönüyle uyumlu farklar kullanılır. Düzeltme en çok beş parlaklık seviyesidir.
- Eş dokulu V2 kontrolü önceki korumalı çıktının yüksek frekans düzeyini maskeli tam güç sonucuna yaklaştırır. Bu kontrol yarım güç veya sınırlı aktarım için yeniden ayarlanmadı.

Siyah maske bölgelerinde korumalı deneyler, kodlama öncesinde Maksimum Kalite ile piksel piksel aynı kaldı. Kontrollü dairenin dışı ile siyah maske aynı şey değildir. Maske tahmininde hata olabilir.

## Tekrarlanabilirlik

24 kesitte yeniden hesaplanan koruma maskesiyle çıktılar ayrıca ölçüldü. 21 kesit önceki maskeyle aynı sonucu verdi. Üç hareketli daire kesitinde fark görüldü. Değişen piksel oranı en çok %1,12 ve mutlak SSIM farkı en çok 0,000116 oldu. Önceki turdan gelen ara çıktılar arasındaki farkın kesin nedeni saptanmadı. Karşılaştırmanın ana tablosunda maske sabit tutuldu. V15 hareketli daire kesiti sabit maskeyle ve aynı işlem ayarlarıyla yeniden üretildiğinde en büyük piksel farkı sıfırdı.

## Yerel tekrar

Projenin sanal ortamı, önceki koruma veri dosyaları, Claude'un ClarityFrame-v2 çalışma ağacı ve ClarityFrame-deneme/hareket altındaki yerel kod, son ağırlık ve eğitim günlüğü gerekir. Eğitim videosu veya model ağırlığı Git'e yüklenmedi. Özellik önbelleği aynı deney girdileri içindir.

```sh
python -m hizli.v2_f8
python -m hizli.v2_f8_eval
python -m hizli.v2_f8_replay
python -m hizli.v2_f8_blend
python -m hizli.v2_f8_view Faz8
python -m hizli.v2_f8_summary Faz8
```

Görsel sütunları soldan sağa korumalı V2, Faz 8, maskeli Faz 8 ve hedef. PNG'lerde her kesitin yedinci karesi yer alır. Örnek görselde üstten alta gerçek V15, hareketli daire V05 ve tam kare ek pozlama V06 gösterilir. HTML sayfalarında her sütundan diğer adaylar da seçilebilir.

Kaynaklar V05 ve V15 CC0, V06, V20 ve V25 CC BY 3.0, V30 CC BY 4.0. Eser bilgileri ve bağlantıları yerel görüntüleyicilerde bulunur. Görüntüler kırpıldı, ölçeklendi ve deney koşuluna göre hareket bulanıklığı veya restorasyon uygulandı. Müzik eklenmedi. Görüntüleyici sistem yazı tipini kullanır.

## Sonuç

Gerçek hareket grubunda yarım güçte küçük bir SSIM artışı görüldü. Doku korelasyonu yükselmedi. Tam kare ek pozlamada yarım güçle titreme 0,2115'ten 0,4773'e çıktı. Hareketli daire içinde önceki korumalı V2'nin mutlak hatası 8,430 iken maskeli Faz 8'de 9,292, yarım güçte 9,182 oldu. Dairenin dışında maskeli adayın hatası 7,198'den 7,087'ye indi. Sınırlı aktarım tam kare bulanıklık grubunda önceki korumalı V2 piksellerinin yalnız %0,92'sini değiştirdi. Net ve tutarlı bir kazanım bulunamadı. Üretim sürümüne ekleme önerilmiyor.
