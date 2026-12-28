# Hareketli görüntülerde model seçimi

Uygulamanın tek düğmeli dışa aktarımı artık komşu karelerden bölgesel ayrıntı aktarımını kullanıyor. Uygulama her sahne için `peak=local` bilgisini kaydediyor. Yüksek çözünürlükteki ayrıntıyı komşu karelerden tahmin etmek için yeni bir dış bağımlılık gerekmiyor. Hızlı harekette her komşunun bulanık olduğu yerler hâlâ sorunlu.

## Claude'un üç model testi

- ESTRNN-BSD2 ve DSTNet+ base-BSD2 için Claude'un parlaklık kanalı ve yarım kontrast denemesinde giriş SSIM'i 0,7418, çıktılar sırasıyla 0,7367 ve 0,7345 oldu. Renkli girişte DSTNet+ iki videoda geçersiz sayılar üretti.
- RealBasicVSR aynı dört klip düzeninde 0,6339 SSIM, 0,428 titreşim ve 4,452 hata titreşimi verdi. ClarityFrame'in önceki tek düğmeli sürümü 0,6577 SSIM ve 0,302 titreşim verdi.
- İlk iki ağın testleri farklı ölçekte yapıldı. Sayılar doğrudan RealBasicVSR sıralaması için kullanılamaz. Üç dış ağın değerleri Claude'un deney notlarından alındı. ClarityFrame yöntemleri ayrıca yeniden ölçüldü.
- ESTRNN ağırlığının yerel lisans belgesi MIT, DSTNet+ ağırlığının belgesi Apache 2.0, RealBasicVSR kodu Apache 2.0 lisansı taşıyor. RealBasicVSR ağırlığının yeniden dağıtım hakkı ayrıca doğrulanmadı. Üç ağın kodları ve ağırlıkları bu değişiklikle dağıtılmıyor.

## Eğitim ve ölçüm

Yeni aday 24 videonun 439 klibiyle bölgesel aktarımın 64 katsayısını yeniden öğrendi. Merkez kareye ek olarak aralıklı ve sürekli bulanıklık örnekleri kullanıldı. Sürekli pozlama benzetiminde her konum için en çok beş karenin doğrusal ışıkta ortalaması alındı. Aktarımın sabit 0,8 katsayısından aşırı uzaklaşması cezalandırıldı. Ana büyütücü ve dış ağlar değişmedi. Dört klipten v07, önceki bölgesel eğitime girdiği için bu turda çıkarıldı. Dört kliplik karşılaştırma eski modeller için tamamen bağımsız sayılmaz.

Balık, sabah, bir ve v07 kaynaklarından 60 fps girişte beş kare ortalamasıyla bulanıklık oluşturuldu. Her klipten 14 kare, 320 × 320 H.264 giriş ve 960 × 960 hedef kullanıldı. SSIM her klipte dört karede ölçüldü. Doku, temiz hedefe oranla verildi. Hata titreşimi, hizalanmış çıktı ile temiz hedef arasındaki farkın kareler boyunca değişimidir. Düşük değer daha iyi.

| Yöntem | SSIM | Doku oranı | Titreşim | Hata titreşimi |
|---|---:|---:|---:|---:|
| Önceki varsayılan | 0,65769 | 0,521 | 0,30250 | 4,051 |
| Sabit aktarım | 0,65858 | 0,503 | 0,27955 | 3,959 |
| Entegre bölgesel | 0,65791 | 0,521 | 0,29471 | 4,030 |
| Yeni pozlama eğitimi | 0,65852 | 0,509 | 0,28255 | 3,975 |

Önceki altı doğrulama videosunda her kaynaktan 20 kare, sürekli bulanıklık benzetiminde 10 kare kullanıldı. İkinci durumda bütün karelere aynı çapraz hareket bulanıklığı eklendi. Bu küçük örneklerdeki farklar diğer videolara genellenemez.

| Yöntem | Altı çekim SSIM | Titreşim | Doku | Sürekli bulanıklık SSIM | Titreşim |
|---|---:|---:|---:|---:|---:|
| Önceki varsayılan | 0,77312 | 0,29403 | 14,83 | 0,57545 | 0,22398 |
| Sabit aktarım | 0,75829 | 0,22065 | 13,35 | 0,57334 | 0,20950 |
| Entegre bölgesel | 0,77222 | 0,28161 | 14,63 | 0,57543 | 0,21966 |
| Yeni pozlama eğitimi | 0,76509 | 0,23670 | 13,76 | 0,57398 | 0,21148 |

Sabit aktarım ve yeni aday titreşimi daha fazla düşürdü. Ancak her ikisi de altı çekimin tamamında SSIM kaybetti. Aralıklı bulanıklık testinde bölgesel modelin SSIM'i bulanık karelerde 0,92951 ve dokunulmamış komşularda 0,99949 oldu. Yeni adayda bu değerler 0,92922 ve 0,99256 oldu. Bu yüzden net bölgeleri daha iyi koruyan bölgesel model seçildi.

## Yerel tekrar

[Veri kaynakları](egitim-videolari.md) ve [önceki ölçüm komutları](net-komsu.md) aynı. Yeni eğitim için mevcut dosyaların üzerine yazılmaması gerekir. Test komutları depoya dahil edilmiş ağırlıkları okur. Dört kliplik deneye kendi yerel dosya yollarınızı ve saniye cinsinden başlangıçları verin.

```sh
python -m hizli.train_peak_local --sustained veri/deneme.json veri/klip veri/klip-4k
python -m hizli.evaluate_peak --mode motion veri/klip veri/klip-4k
python -m hizli.evaluate_peak --mode motion --simulate veri/klip veri/klip-4k
python -m hizli.evaluate_peak --mode fixed veri/klip veri/klip-4k
python -m hizli.evaluate_exposure --clip balık-1080p.mp4 3 --clip sabah-1080p.mp4 4 --clip bir-4k.mp4 3 --clip veri/ham4k/v07.webm 20
python -m hizli.maximum kaynak.mp4 entegre.mp4 1080
python -m hizli.peak --motion kaynak.mp4 aday.mp4
```

## DSTNet+ yeniden eğitimi ve son kontrol

Claude'un yerel eğitiminde 1.153 örnekle 2.000 adım tamamlandı. Doğrulama kümesinin bulanık yarısında PSNR 23,654 dB'den 25,221 dB'ye yükseldi. Tam doğrulama kümesinde giriş 31,155 dB, model 30,744 dB aldı. Sayısal sorun nedeniyle atlanan eğitim adımı olmadı.

Son ağırlıkları yarım kontrastlı parlaklık kanalında bölgesel modelden önce çalıştırdık. Bu testlerde geçersiz sayıya rastlanmadı. İlk renkli giriş denemesindeki kararsızlığın giderildiği doğrulanmadı. Altı küçük çekimde 128 × 128 karelerin kenarlarını yansıtarak girdiyi 320 × 320 boyutuna tamamladık ve işlem sonrası kırptık.

| Test | Bölgesel SSIM | DSTNet+ ile SSIM | Bölgesel titreşim | DSTNet+ ile titreşim |
|---|---:|---:|---:|---:|
| Dört hareket klibi | 0,65791 | 0,65982 | 0,29471 | 0,27740 |
| Altı çekim | 0,77222 | 0,75993 | 0,28161 | 0,25042 |
| Aynı altı çekim, sürekli bulanıklık | 0,57543 | 0,59473 | 0,21966 | 0,20189 |

Dört hareket klibinde hata titreşimi 4,030'dan 4,076'ya çıktı. Kullanıcı videosunun 24 karelik bina kırpımında 15 geçerli kare çiftinde titreşim 0,44428'den 0,46941'e yükseldi. Bu nedenle DSTNet+ deneysel kaldı. Ağırlıklar ve yerel deneme betikleri depoya dahil edilmedi. Eğitimde kullanılan yerel indirmelerin yeniden dağıtım izinleri doğrulanmadı.
