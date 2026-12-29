# ClarityFrame V3.1 · Sürekli bulanıklık ve ayrıntı koruma (deneysel)

Durum: `feat/v31-bulanik` dalında, taban V3 `6347765`. Uygulamanın ve V3'ün varsayılan davranışı değişmedi. Yeni özelliklerin hepsi seçenektir. Donanım MacBook Air M2, 16 GB.

```sh
export CLARITY_DEBLUR=/yol/deblur        # dbis/ paketi ve v31-deblur.pt, depoda yok
python -m hizli.v31 girdi.mp4 cikti.mp4 --height 1080 [--detail 0.15]
```

Zincir: `exposure_map` hareket bulanıklığı olan bölgeyi bulur, DSTNet+ yalnız orada parlaklığı düzeltir, ardından bugünkü Maksimum Kalite, V3 ve iki komşuyla dengeleme çalışır. Bulanıklık yoksa ağ hiç çalışmaz. Dosyalar eksikse uyarı verilir ve V3 kullanılır.

## Ölçek hatası

Çift ölçeklerde katlanan frekans kümesi f'nin işaretine bağlıdır. Eski kod x ekseninde yalnız f > 0 kullandığı için ölçek 2'de bant dışındaki f+1 frekansını seçiyordu. Artık f+k değeri [-s/2, s/2) aralığına sarılır.

| Ölçek | (0,4, 0) ve (0, 0,4) önce | sonra |
|---:|---:|---:|
| 2 | 0,249 ve 0,519 | 0,384 ve 0,384 |
| 3 | 0,236 ve 0,236 | aynı, bit düzeyinde |
| 4 | | 0,187 ve 0,187 |

Üç ayrı ölçek vardır. Hedef çıktı ölçeği 4'tür. Geri çatma `work=2` kullanır, çünkü V3 ölçümlerinde daha hızlıydı. Çeşitlilik ölçüsü 3'te kalır, çünkü yalnız bu ölçekte ölçülen dB kazancıyla karşılaştırıldı. V3 ölçek 2 ile hiç ölçüm yapmadığı için eski sonuçlar geçerlidir.

## Güven kalibrasyonu

Eski formül, iki yönde tutarlı ama yanlış akışı göremez. Dokuz yerel özellikten P(hata < 0,10 / 0,25 / 0,50 piksel) veren küçük bir lojistik model kuruldu. Eğitim 12, sınav 7 ayrı kaynak, hareket bilinen yapay kamera ve nesne hareketi.

| CRF | ECE eski → yeni | Brier eski → yeni | 0,5 pikselden büyük hatada güven | En güvenilen %50'de hata |
|---|---:|---:|---:|---:|
| yok | 0,030 → 0,032 | 0,032 → 0,022 | 0,77 → 0,35 | 0,032 → 0,023 |
| 18 | 0,038 → 0,040 | 0,043 → 0,030 | 0,80 → 0,36 | 0,062 → 0,033 |
| 23 | 0,056 → 0,044 | 0,061 → 0,042 | 0,82 → 0,40 | 0,093 → 0,060 |
| 28 | 0,147 → 0,024 | 0,152 → 0,104 | 0,88 → 0,47 | 0,179 → 0,117 |
| 33 | 0,344 → 0,160 | 0,342 → 0,219 | 0,92 → 0,59 | 0,360 → 0,250 |

İki yönde tutarlı yanlış akışta güven 0,84'ten 0,07–0,18'e indi. Reddedilen görüntü payı ayrıca sınandı: CRF 23 yaklaşık %5, CRF 33 yaklaşık %15 (eşik 0,5, son ölçekleme adımından önce). Hedef 0,10 pikselde olasılık hâlâ iyi kalibre değil (ECE 0,10–0,30) ve CRF 33'te model fazla iyimser.

**Güven daha doğru, görüntü daha kötü.** Kalibre güven ağırlık olarak kullanılınca CC CRF 18 SSIM 0,7844 → 0,7773, gerçek çiftlerde de düştü. Yalnız veto olarak kullanıldığında da kazanç yok (0,7844 → 0,7837). Olası neden: geri çatma zaten aykırı değerlere dayanıklı, güveni düşük kareler de gürültüyü azaltıyor. Bu yüzden `calibrated` varsayılan olarak kapalı.

## Bilgi ölçüsü

`aligned`, `recoverable` ve `uncertain` (kalibre belirsizlikle) ölçüleri `diversity` ile karşılaştırıldı. Hiçbiri hiçbir grupta anlamlı kazanç vermedi (CC CRF 18: 0,7837, 0,7836, 0,7743; `diversity` 0,7844). Varsayılan `diversity` kaldı.

## Bulanıklık haritası

Pozlama ayrıntıyı tek yönde, yumuşak odak her yönde keser. Harita iki koşul arar: en zayıf yöndeki ince ayrıntı oranı 0,78'in altında ve yönler arasındaki fark belirgin. Eşikler 12 eğitim kaynağında seçildi.

| Yöntem | Bulanığı yakalama | Net karede yanlış | Yumuşak odakta yanlış |
|---|---:|---:|---:|
| Yalnız en zayıf yön | %95 | %15 | %92 |
| Yön farkı da (kullanılan) | %92 | %2 | %10 |

Yön farkı eklenmeden önce, ayar için kullanılmayan bir klip 0,024 SSIM kaybetti. Bedeli: net sahnedeki küçük bulanık nesneler kaçar. Dört `bolge` klibinde harita boş kaldı. Aynı haritayı V3'ün kapısı olarak kullanmak gerçek bir çifte zarar verdi (−0,005), V3'ün kapısı bütün kareye bakmaya devam eder.

## Sürekli bulanıklık

Bulanıklık 1080p karede, doğrusal ışıkta ve karelere göre değişen yönde üretildi, sonra 1/3 küçültme ve H.264 CRF 20. Bu, V3'te kullanılan küçük karedeki sabit bulanıklıktan daha gerçekçi ve daha zor. 7 geliştirme klibi:

| Düzen | SSIM | Titreme |
|---|---:|---:|
| Bugünkü | 0,5631 | 0,274 |
| A · V3 | 0,5621 | 0,246 |
| B · iki yönlü pozlama, sonra V3 | 0,5634 | 0,249 |
| V3, sonra iki yönlü pozlama | 0,5633 | 0,251 |
| C · DSTNet+ her yerde, sonra V3 | 0,5914 | 0,209 |
| D · DSTNet+ haritaya göre, sonra V3 | 0,5880 | 0,224 |
| D + dengeleme (**V3.1**) | 0,5882 | 0,202 |
| D + pozlama + dengeleme | 0,5865 | 0,219 |

Pozlama modelinin eski yapay testte +0,041 olan kazancı gerçekçi bulanıklıkta 0,001'e indi. DSTNet+ her yerde çalışırsa net kliplere zarar verir (CC CRF 18: 0,7844 → 0,7705), harita bunu önler.

## Dondurulmuş karşılaştırma

`yeni` haritanın yön koşulunu eklememize yol açtı, tam bağımsız değildir. `son` ve `sonb` ayarlar dondurulduktan sonra üretildi. Eş doku, bugünkü çıktının V3.1 ile aynı doku düzeyine getirilmiş halidir.

| Grup | Klip | SSIM bugün / eş doku / V3 / V3.1 | Titreme V3 → V3.1 | En kötü klip, V3'e göre |
|---|---:|---:|---:|---:|
| **sonb**, bulanık | 6 | 0,6256 / 0,6228 / 0,6254 / **0,6474** | 0,268 → 0,218 | −0,0126 |
| **son**, normal | 8 | 0,7611 / 0,7627 / 0,7717 / **0,7720** | 0,302 → 0,273 | −0,0049 |
| yeni, normal | 6 | 0,7626 / 0,7643 / 0,7687 / 0,7689 | 0,235 → 0,216 | −0,0030 |
| bulanık, geliştirme | 7 | 0,5631 / 0,5595 / 0,5621 / 0,5882 | 0,246 → 0,202 | +0,0041 |
| bölgesel bulanık | 4 | 0,8098 / 0,8103 / 0,8188 / 0,8195 | 0,309 → 0,275 | 0 |
| gerçek 360p çift | 7 | 0,7798 / 0,7853 / 0,7902 / 0,7908 | 0,188 → 0,170 | −0,0009 |
| CC, CRF 18 | 6 | 0,7679 / 0,7725 / 0,7844 / 0,7851 | 0,326 → 0,307 | 0 |
| CC, CRF 26 | 6 | 0,6883 / 0,6914 / 0,6965 / 0,6974 | 0,291 → 0,269 | 0 |

Sınavdaki bulanık klipler: v15 +0,042, v20 +0,043, v07 +0,038, v06 +0,021, v30 0, v05 **−0,013**. Başarısız örnek hızlı hareket eden siyah kedi: kenar keskinleşiyor, tüy dokusu geri gelmiyor. Videolar (v05–v30) DSTNet+ ince ayarında kullanılmadı; geliştirme klipleriyle aynı videoların başka anlarıdır.

Dengeleme Codex'in fikridir (`feat/v31-exposure`). Özyineli değildir, bu yüzden hata birikmez ve kesmelerde karışma olmaz. Bütün gruplarda titremeyi azalttı ve doku oranını değiştirmedi.

## Doku kaybı gerçek mi

Çıktının ince bandı gerçek ayrıntı ve kalan yanlış ayrıntı olarak ikiye ayrıldı. V3.1'de ikisi de azalıyor, yanlış olan daha çok. CC CRF 18'de gerçek 0,649 → 0,593 (−%9), yanlış 0,724 → 0,635 (−%12). Yani kaybın bir kısmı gerçek. Kontrast geri verildiğinde (`--detail 0.15`):

| Grup | Gerçek ayrıntı bugün / V3.1 / +0,15 | Yanlış ayrıntı | SSIM |
|---|---:|---:|---:|
| CC, CRF 18 | 0,649 / 0,593 / 0,659 | 0,724 / 0,635 / 0,708 | 0,7679 / 0,7851 / 0,7814 |
| CC, CRF 26 | 0,464 / 0,421 / 0,465 | 0,696 / 0,613 / 0,680 | 0,6883 / 0,6974 / 0,6953 |
| son | 0,613 / 0,575 / 0,635 | 0,782 / 0,711 / 0,791 | 0,7611 / 0,7720 / 0,7694 |
| gerçek 360p çift | 0,810 / 0,774 / 0,851 | 0,925 / 0,861 / 0,957 | 0,7798 / 0,7908 / 0,7814 |

Seçenek, gerçek ayrıntı kaybını kapatır ve çoğu grupta SSIM bugünkünün üstünde kalır. V3.1'e göre SSIM 0,002–0,009 düşer, gerçek çiftlerde doku zaten 1'in üstündedir. Bu yüzden varsayılan kapalı. Malzeme türüne göre ayrı ölçüm yapılmadı.

## Yüksek sıkıştırma

Codex yalnız akış girdisini temizleyerek nesne hatasını ölçtü (CRF 28 / 33, piksel): V3 0,446 / 0,795, Gauss 0,423 / 0,786, bilateral 0,456 / 0,800, güçlü bilateral 0,453 / 0,793, ortanca karışımı 0,445 / 0,797. En iyi kazanç %5, hedef %20. **Başarısız, eklenmedi.**

## Hız

640×360 girdi, M2 GPU, kare başına saniye, iki turda aynı sonuç:

| Bölüm | Süre |
|---|---:|
| Maksimum Kalite | 0,364 |
| V3 aşaması | 0,482 |
| V3 aşaması, `--quick` | 0,452 |
| Dengeleme | 0,144 |
| Bulanıklık haritası | en fazla 0,046 |
| DSTNet+, yalnız bulanık bölümde | 0,219 |

İşlemcide geri çatma V3'ün %61'idir. `--quick` beş yerine üç adım atar, 8 klipte SSIM 0,7560 → 0,7557 (en kötü −0,0006). İşlemci süresi %24 düştü, ama GPU'da kazanç yalnız %6. **−%30 hedefi tutmadı.** V3.1, eklediği aşamalar yüzünden V3'ten daha yavaştır.

## 60 saniyelik koşu

426×192'den 1278×576'ya, 1500 kare, sessiz. "Amazing Vienna - Austria 2017 - 4K", CC BY 3.0, Wikimedia Commons, 36–96. saniye. **Bu video DSTNet+ eğitiminde kullanıldı, bağımsız kanıt değildir.** Amaç kesme, iz ve zamanla kayma denetimidir.

| | V3 | V3.1 |
|---|---:|---:|
| SSIM (her 10. kare) | 0,8165 | 0,8173 |
| Doku oranı, ilk / son 15 sn | 0,84 / 0,84 | 0,83 / 0,84 |
| Süre | 15 dk 29 sn | 18 dk 4 sn |

Titreme ölçülebilen 25 sahnenin 24'ünde azaldı, birinde aynı kaldı. V3 koşusu sırasında işlemcide başka işler de vardı, süreler kesin karşılaştırma değildir. Yüzlere, taşa ve yapraklara yakından bakıldığında V3 ile V3.1 gözle neredeyse ayırt edilemez. Küçük yüzlerde ikisi de gerçek görüntüden belirgin biçimde yumuşaktır.

İlk koşu çöktü: harita, eni veya boyu 4'e bölünmeyen karelerde OpenCV'nin kanal sınırına takılıyordu. Ölçüm kliplerinin hepsi bölünebildiği için hata görülmemişti. Düzeltildi ve 426×192 testi eklendi.
