# Tek kalite akışı

Apple Silicon üzerinde README'deki Python ortamını kurun. Real-ESRGAN NCNN Vulkan paketini `~/tools/realesrgan` altına açın veya `CF_REAL_ESRGAN` ile dizinini belirtin. Çalıştırılabilir dosyanın yanında models altında realesr-animevideov3-x4.param ve .bin bulunmalı. Kurulumdan sonra uygulama çevrimdışı çalışır.

1. Kısa kenar en fazla 720 pikselse ve tüm modeller varsa 1080p ya da 4K seçilir. Varsayılan 1080p. Gerçek ayrıntı düzeyi kaynakla sınırlıdır.
2. Her kesmede geçmiş sıfırlanır. İlk 12 kareden örneklerle ince çizgi ve düz alan gürültüsü ölçülür. Kontrast ve doygunluk kazancı sabit 1,0 düzeyindedir. Yerel ağ ve AnimeVideo aynı kesitte karşılaştırılır.
3. En fazla üçer önceki ve sonraki kare optik akışla hizalanır. Güvenilir komşulardan gelen parlaklık değişimi ±5 seviyede sınırlanır. Hareket ağı bu temizlenmiş diziden üç kare kullanır.
4. Büyütmeden sonra keskinleştirme yerel renk aralığında tutulur. Hareketle hizalanmış ayrıntı geçmişi titreşimi azaltmayı amaçlar. Önizleme daha az örnek kullandığından dışa aktarımdan farklı olabilir.

Bu akış kameranın kadrajını değiştirmez ve yüz kimliğini yeniden üretmez. Ağır bulanıklık, kapanan nesneler, yazılar ve hızlı sahne değişimleri hatalı ayrıntılara yol açabilir. AI koşulları sağlanmazsa arayüz kullanılan yedek işlemi gösterir. Eski istemciler için API parametreleri korunur.

## Eğitim ve ölçüm

[Kaynak klipler, lisanslar ve doğrulama ayrımı](animasyon2.md). Eğitim için yalnızca bu kliplerin bulunduğu ayrı bir dizin kullanın. Girdi değiştiğinde önbelleği yeniden oluşturun. Test videosunu bu dizine koymayın.

```sh
python -m hizli.train_anim2 clips --initial models/animasyon2.pt --out aday.pt --steps 1200
python -m hizli.train_anim2 clips --initial models/tek.pt --out ikinci.pt --steps 800 --draws 18
```

İlk çalışmada 5.836 eğitim ve 721 doğrulama örneği kullanıldı. 12 örneklik gruplarda yansıma ve eksen değişimiyle birlikte hız vektörleri de dönüştürüldü. Yalnızca başlangıç modelinden hem ağırlıklı kayıp hem ortalama karesel hata açısından daha iyi bir aday kaydedilir. Çıktı dosyası önceden mevcut olmamalıdır.

| Doğrulama | Başlangıç | Seçilen 800. adım |
|---|---:|---:|
| Ağırlıklı kayıp | 0,29556 | 0,29540 |
| Bulanık girdiye göre PSNR kazancı | 0,488 dB | 0,495 dB |

Bu değerler sentetik bulanıklık eklenmiş doğrulama parçalarına aittir. Aynı filmlerden farklı klipler kullanılır. Sonuçlar bağımsız gerçek video başarısını ölçmez. İkinci komut daha fazla kırpma dener, doğrulama verisini aynı tutar. Adaylar otomatik olarak uygulamadaki ağırlıkların üzerine yazılmaz.

İkinci eğitim havuzunda 17.561 eğitim parçası vardır. Bu parçalara sekiz yön dönüşümü uygulanabilir. 140.488 olası görünüm birbirinden bağımsız kaynaklar değildir. 800 adımda yerine koyarak 9.600 örnek çekilir. Tüm olası dönüşümlerin işlendiği varsayılmamalıdır.

### Aday seçimi

İkinci turda 600. adımda doğrulama kaybı 0,29537 ve PSNR kazancı 0,498 dB oldu. Ayrı bir stres testinde 128 yeni çizgi ve daire deseni, 409 rastgelelik tohumu ve eğitimdeki pozlama simülatörü kullanıldı. Aşağıdaki kazançlar bu testteki bozuk girdiye göredir.

| Ağırlık | Kayıp ↓ | PSNR kazancı ↑ |
|---|---:|---:|
| Animasyon 2 | 0,140003 | 1,244 dB |
| İlk tur, adım 800 | 0,139408 | 1,261 dB |
| İkinci tur, adım 600 | 0,140068 | 1,241 dB |

İkinci adayın bu testteki kaybı arttığı için uygulama ilk turdaki ağırlıkları kullanır. Bu sentetik kontrol gerçek kamera hareketini veya yüz ayrıntılarını temsil etmez.

[Hareket netliği eğitimi ve seçim ölçütleri](hareket-netligi.md)

[Üretken ayrıntı ağı ve karşılaştırmalar](zamansal-ayrinti.md)
