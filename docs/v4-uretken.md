# V4: üretken anahtar kare ve hareketle doku taşıma (deneysel)

Durum: geliştirme videosunun tamamında uygulandı ve ölçüldü. **Uygulamaya bağlı değildir, varsayılan mod değişmedi.** Üretilen ince ayrıntı tahmindir, kayıttaki gerçek ayrıntı değildir. Eğitilmiş SparkVSR veya VideoGigaGAN kullanılmadı. Bu, aynı fikri optik akışla deneyen küçük bir prototiptir.

## Yöntem

1. 144p kare bütün olarak SeedVR2 3B (Q4) ile 360p yapılır.
2. Her 16 karede bir anahtar kare, 360p'den 1080p'ye 6 bindirmeli karoda yeniden üretilir (`hizli/v4_tiles.py`).
3. Bütün kareler 33'lük gruplarla 360p'ye üretilir ve kübik büyütülür. Bu, temel görüntüdür.
4. Anahtar karelerin ince dokusu ara karelere DIS optik akışıyla taşınır (`hizli/v4_carry.py`). Akış tutmazsa temel görüntüye dönülür. Sahne kesmesinden doku geçmez.

Dondurulmuş ayar: [v4-ayar.json](v4-ayar.json) (son sürüm v4-c; v4-b'den tek farkı `anahtar_girdisi`). Ayar yalnız inek sahnesinde, gerçek video ve ücretli araç çıktısı okunmadan seçildi.

## Tam video sonucu

144×256, 30 fps, 421 kare. Çıktı 1080×1920, 421 kare, özgün ses paketleri (607). Doku ve titreme bütün karelerde (titremede gerçek videonun 333 geçerli kare çifti), SSIM her sahnede 6 karede bir ölçüldü.

| | SSIM (parlaklık) | Doku (gerçek = 1) | Titreme |
|---|---:|---:|---:|
| Önceki sonuç (iki geçiş) | **.551** | .308 | .398 |
| V4 | .500 | .533 | **.349** |
| Ücretli araç | .487 | **.655** | .486 |
| Gerçek video | 1 | 1 | .263 |

Sahne sahne (SSIM / doku / titreme):

| Sahne | Önceki | V4 | Ücretli araç |
|---|---|---|---|
| Çeşme 0–113 | .484 / .307 / .446 | .442 / .461 / .435 | .435 / .556 / .530 |
| Tren 114–200 | .528 / .293 / .352 | .463 / .598 / .282 | .449 / .748 / .368 |
| İnek 201–320 | .559 / .169 / .494 | .508 / .463 / .339 | .496 / .577 / .531 |
| Yol 321–420 | .637 / .489 / .317 | .587 / .645 / .370 | .570 / .781 / .522 |

Ön eleme hedefleri: titreme ≤ .55 tuttu. Doku ≥ .55 (.533) ve SSIM ≥ .53 (.500) **tutmadı**. Eşikler değiştirilmedi. Doku oranı doğruluğu ölçmez, uydurma çizgi de oranı artırır. LPIPS ölçülmedi. İnsan tercihi toplanmadı.

## Gözle görülen kusurlar

- **Nesne biçim değiştiriyor (en önemli kusur):** Çeşme borusu 76. karede düz, 88. karede yivli. Her anahtar kare ayrı üretildiği için aynı nesne farklı uyduruluyor. Titreme ölçüsü bunu göstermiyor.
- Doku anahtar karede yüksek, arada düşük (çeşmede .38–.63).
- Okunmayan yazı uyduruluyor: taştaki "2011" yok, filigran başka harflere dönüyor.
- Yol sahnesinde titreme önceki sonuçtan yüksek (.370, önceki .317).
- Tren çatısındaki parçalar ve inek tasması gerçeğe benzemiyor.

## Başarısız denemeler

- 144p'den 1080p'ye doğrudan karolu üretim (7,5 kat) kürkü sildi. İki basamak bu yüzden gerekli.
- Codex'in CPU son işlemi (`feat/v31-exposure`, `docs/v4-cpu.md`) dört kısa planda dokuyu .551'den .601'e çıkardı, SSIM'i .482'den .478'e düşürdü. Bu tabloda kullanılmadı.

## Süre ve komutlar

MacBook Air M2, 16 GB, fansız. Kısa klip (33 kare): 14–16 dk. Tam videoda kare üretimi 55 dk, 14 yeni anahtar kare ile birlikte yaklaşık 1 sa 45 dk (12 anahtar kare önceki denemeden alındı). Bu hız günlük kullanım için uygun değildir.

SeedVR2 çağrısı: `--resolution 360 --seed 42 --batch_size 1` (anahtar), `--resolution 720 --batch_size 1` (karolar), `--resolution 360 --batch_size 33 --temporal_overlap 4` (bütün kareler), VAE karo 256, bindirme 32. Taşıma: `carry(base, base, keys, Motion(old), slack=2, tolerance=14, decide=True)`. Deney betikleri yereldir ve depoda değildir.

## Kaynak ve lisans

- SeedVR2 kodu: numz/ComfyUI-SeedVR2_VideoUpscaler f7362118, Apache-2.0. Ağırlıklar bu depoda dağıtılmaz.
- Ağırlık sha256: model `e665e3909de1a8c88a69c609bca9d43ff5a134647face2ce4497640cc3597f0e`, VAE `20678548f420d98d26f11442d3528f8b8c94e57ee046ef93dbb7633da8612ca1`.
- Fikir kaynakları: SparkVSR (arXiv 2603.16864), VideoGigaGAN (arXiv 2404.12388). Kodları ve ağırlıkları kullanılmadı.
- Test videoları kişiseldir, depoda yoktur ve dışarı gönderilmedi.

## Ayarda kullanılmayan iki klip

Aynı dondurulmuş ayar, 33'er kare, 144×256 girdi. Gerçek 4K kaynak yalnız ölçümde okundu.

| Klip (SSIM / doku / titreme) | Önceki | V4 | Gerçek titreme |
|---|---|---|---:|
| Seul 590–622 | .610 / .57 / .138 | .549 / .58 / .176 | .099 |
| Galata 335–367 | .764 / .43 / .292 | .706 / .71 / .342 | .322 |

Gözle iki klipte de belirgin netlik kazancı var: binalar ve kule erimiş görünmüyor. Ama titreme ikisinde de önceki sonuçtan yüksek, SSIM ikisinde de düşük. Geliştirme videosundaki titreme kazancı bu iki klipte tekrarlanmadı. Seul'de renkler biraz kaydı, Galata'da pencere biçimleri kareler arasında değişti.

## Biçim değişiminin nedeni

Çeşme borusu 1. basamakta bozuluyor: 92. kare tek başına 360p'ye üretilince yivli çıkıyor, aynı karenin 33'lük video grubundan gelen 360p hâli düz kalıyor. 2. basamak yalnız bu hatayı büyütüyor.

## v4-c: anahtar kareler video grubundan

Tek fark, 2. basamağın girdisi: tek kare yerine video grubunun 360p karesi. Diğer bütün ayarlar aynı. "Biçim", 16 kare arayla gerçek videonun hareketiyle hizalanmış orta bant farkıdır (düşük iyi). Bu ölçü kusur görüldükten sonra tanımlandı.

| Çeşme, 114 kare | SSIM | Doku | Titreme | Biçim |
|---|---:|---:|---:|---:|
| Önceki | .482 | .307 | .444 | .402 |
| V4-b | .441 | .461 | .434 | .658 |
| V4-c | .453 | .428 | .445 | .569 |
| Ücretli araç | .433 | .556 | .528 | .461 |
| Gerçek | 1 | 1 | .378 | .264 |

| Galata, 33 kare | SSIM | Doku | Titreme | Biçim |
|---|---:|---:|---:|---:|
| Önceki | .762 | .432 | .292 | .463 |
| V4-b | .706 | .714 | .342 | .730 |
| V4-c | .726 | .616 | .335 | .564 |
| Gerçek | 1 | 1 | .322 | .290 |

Çeşme borusu artık bütün sahnede düz kalıyor. Bedeli daha az doku. Biçim tutarlılığında ücretli araç hâlâ önde (.461). SSIM bu tabloda farklı kare örneklemesiyle ölçüldü, önceki tablolarla üçüncü basamakta ayrılabilir.

## v4-c, tam video

421 kare, 1080×1920, 607 özgün ses paketi. Ölçüm yöntemi yukarıdaki tam video tablosuyla aynı. Biçim, sahnelerin kare sayısıyla ağırlıklı ortalamasıdır.

| | SSIM | Doku | Titreme | Biçim |
|---|---:|---:|---:|---:|
| Önceki sonuç | **.551** | .308 | .398 | **.405** |
| V4-b | .500 | .533 | **.349** | .750 |
| V4-c | .514 | .481 | .356 | .641 |
| Ücretli araç | .487 | **.655** | .486 | .470 |
| Gerçek video | 1 | 1 | .263 | .265 |

V4-c sahne sahne:

| Sahne | SSIM | Doku | Titreme | Biçim (V4-b → V4-c, ücretli araç) |
|---|---:|---:|---:|---|
| Çeşme | .455 | .428 | .448 | .658 → .569, .461 |
| Tren | .477 | .541 | .280 | .810 → .695, .370 |
| İnek | .529 | .399 | .352 | .814 → .677, .554 |
| Yol | .597 | .587 | .374 | .724 → .634, .465 |

- Biçim hatası dört sahnenin dördünde de azaldı, SSIM dördünde de arttı. Titreme neredeyse aynı kaldı.
- Bedel: doku dört sahnede de düştü. İnek kürkü V4-b'den daha düz.
- Ön eleme hedefleri: titreme tuttu; doku (.481) ve SSIM (.514) **tutmadı**.
- Ücretli araç doku ve biçim tutarlılığında açık farkla önde. V4-c, SSIM ve titremede önde.
- "2011" yazısı hâlâ yok, filigran hâlâ yanlış okunuyor, tren çatısı hâlâ gerçeğe benzemiyor.
- Seul klibi v4-c ile yeniden üretilmedi. V4-c'nin görülmemiş tek sınavı Galata'dır.

Kalan üç sahnenin 19 anahtar karesi (114 karo) için üretim 07:59–09:14 arasında sürdü.

## V4-D: tren sahnesinde iki deney (ikisi de kabul edilmedi)

87 kare (114–200). Biçim burada 8 kare adımla 9 kare çiftinde ölçüldü, yukarıdaki tablolarla karşılaştırılamaz. "İlinti", 16 kare arayla hizalanmış ince bandın (σ 0,7–1,5 / 1,5–3) ilintisidir. Kayıt türü titremeyi etkiliyor: aynı C karesi PNG'de .247, CRF 14 MP4'te .279.

| Aday | Kayıt | SSIM | Doku (en az–en çok) | Titreme | Biçim | İlinti |
|---|---|---:|---:|---:|---:|---:|
| V4-c | PNG | .476 | .549 (.44–.66) | .247 | .627 | .30 / .54 |
| D1 bölgesel güven | PNG | .476 | .547 (.44–.66) | .248 | .627 | .30 / .53 |
| Zincir anahtar | PNG | .461 | .892 (.56–**1.32**) | .181 | .403 | .65 / .82 |
| V4-c | MP4 | .477 | .541 (.44–.65) | .279 | .624 | .31 / .54 |
| Zincir anahtar | MP4 | .462 | .883 (.56–1.31) | .206 | .404 | .66 / .82 |
| Yalnız 360p video grubu | PNG | .494 | .325 | .476 | .659 | .28 / .50 |
| Ücretli araç | MP4 | .449 | .748 (.69–.83) | .370 | .390 | .41 / .80 |
| Gerçek | MP4 | 1 | 1 | .202 | .212 | .92 / .96 |

**D1** (`hizli/v4_region.py`): taşınan anahtarın yerel kontrastı ve kenar yönü 360p video grubuyla karşılaştırılır. Fayda yok. C anahtarları zaten bu gruptan üretildiği için onunla uyuşuyor (ortalama .94–.96). Ayrışma, kılavuzun göremediği en ince dokuda. 360p grubun kendisi de biçim olarak tutarsız (.659), ona dönmek çözüm değil. Denetim, 360p'de seçilemeyen (1080p'de yaklaşık 8 piksel ve altı) çizgileri yargılayamaz.

**Zincir anahtar:** Her anahtarın 2. basamak girdisi, önceki yeni anahtarın harekete göre taşınmış hâlidir. **Gözle başarısız.** Doku, titreme ve biçim puanları C'den iyi, ama görüntü bozuluyor: her halkada keskinlik birikiyor, ağaçlar 3. halkadan sonra yapay çapraz çizgilere dönüşüyor. Anahtar dokusu .66, .66, .79, .99, 1.09, 1.32 diye büyüyor. Bu örnek, doku, titreme ve biçim ölçülerinin birlikte bile yanlış ama sabit dokuyu ödüllendirdiğini gösteriyor; SSIM düşüşü (.476 → .461) tek uyarıydı. Beş anahtarın üretimi 1058 sn sürdü.

`carry` içinde bir hata bulundu: güvenilen anahtar, güvenilmeyen anahtarın dokusunu da tam güçle geçiriyordu. Yalnız `check` verildiğinde düzeltildi, V4-c'nin çıktısı değişmedi.

## V4-E adayı: tek ortak anahtar (tren, 87 kare)

Bütün anahtarların 2. basamak girdisi, sahne ortasındaki tek C anahtarının (yerel 34. kare) harekete göre taşınmış hâlidir. Üretilen anahtar yeniden girdi yapılmaz. Güvensiz bölgede 360p video grubu kullanılır. Taşıma V4-c ile aynıdır. Ölçüm yöntemi V4-D tablosuyla aynı.

| Aday | Kayıt | SSIM | Doku (en az–en çok) | Titreme | Biçim | İlinti |
|---|---|---:|---:|---:|---:|---:|
| V4-c | PNG | .476 | .549 (.44–.66) | .247 | .627 | .30 / .54 |
| Ortak anahtar | PNG | .476 | .594 (.50–.67) | .222 | .409 | .56 / .79 |
| V4-c | MP4 | .477 | .541 (.44–.65) | .279 | .624 | .31 / .54 |
| Ortak anahtar | MP4 | .477 | .587 (.51–.66) | .252 | .409 | .57 / .79 |
| Ücretli araç | MP4 | .449 | .748 (.69–.83) | .370 | .390 | .41 / .80 |

- Biçim hatası üçte bir azaldı, SSIM düşmedi, doku ve titreme de iyileşti. Zincirdeki keskinlik birikmesi yok: yeni anahtar dokusu aynı karenin C anahtarının 1,01–1,11 katı. Durma sınırı 1,35 idi ve referans okumadan hesaplandı.
- **Bedel:** Büyütünce ağaçlarda hafif tekrar eden desen görülüyor. Bir ağaç bölgesinde spektrum tepesi / medyan oranı C'de 18–28, ortak anahtarda 42–86 (kök kare hariç; zincirde 9070'e kadar çıkmıştı). Kayada kontrast biraz daha sert. Ortak anahtardaki yanlış ayrıntı, örneğin ağaçların önündeki kısa kablo parçası, bütün sahneye yayılıyor.
- Taşıma güveni uzaklıkla düşüyor: 16 karede .87–.88, 32 karede .72–.83, 48 karede .65. Uzun sahnede tek kök yetmeyebilir.
- Yalnız bir sahnede sınandı, bu sahne geliştirme setindedir. Genel kazanç kanıtlanmadı. Beş anahtar 867 sn sürdü.

## Yüz ve yazı içeren video: üretken yol kullanılamaz

480×854, 639 karelik hızlı dövüş videosunun ilk sahnesinde (44 kare) ortak anahtar yöntemi denendi. Görüntü bandı 480×366 olduğundan 360p basamağı yerine aynı boyutta video grubu üretildi, anahtarlar tek parça işlendi. Diğer taşıma ayarları aynı.

- **Kimlik değişti:** Oyuncunun yüzü daha genç, başka bir kişiye dönüştü.
- **Yazı bozuldu:** Okunaklı sabit yazı okunmaz şekillere döndü.
- İki hata da 1. basamakta (33'lük video grubu) oluşuyor. Anahtar seçimi veya taşıma ayarı bunu düzeltemez.
- Hızlı harekette ortak anahtarın taşıma güveni .02 ve .13'e düştü, sahne ortalaması .36 oldu.

Bu yüzden videonun kalanı bu yolla işlenmedi. Tamamı, yüzü ve yazıyı koruyan dengeli modla (`feat/dengeli-kalite`, 451 sn) üretildi. Gerçek yüksek çözünürlüklü sürüm olmadığı için puan verilmedi. Üretken yol, yüz ve yazı koruması eklenmeden genel mod yapılmamalıdır.

## Yüz ve yazı koruması

`hizli/v4_detect.swift` macOS Vision ile kişi, yüz ve yazıyı yerel olarak bulur. Model indirmez, veri göndermez. Arama yalnız dengeli mod karelerinde yapılır. `hizli/v4_protect.py` renk ve yapıyı dengeli moddan alır, üretilmiş ince ayrıntıyı yalnız arka plana ekler. Kişi içeren sahnede kişi güvenle bulunamazsa o kare bütünüyle dengeli modda kalır.

İlk sahne, 44 kare:

- Yazı 44 karenin 44'ünde, yüz 36'sında bulundu. Parlama ve hızlı bulanıklıkta kişi kaçtığı için 16 kare kapatıldı, komşuları kademeli açıldı.
- Kapalı bölge dengeli modla piksel piksel aynı. Yüz ve yazı bozulması gözle de kayboldu.
- **Net kazanç yok:** Açık alan ortalama %15. İnce doku dengeli modun .96 katı. Açık arka planda hareketle hizalanmış kareler arası bağıl değişim .397'den .510'a çıktı (düşük iyi, referanssız ölçü, 21 çift), yani görüntü daha oynak.
- Merdiven ve korkulukta sıkıştırma izi azaldı, ama fenerin deseni değişti. Uzaktaki çok küçük insanlar kişi olarak bulunmuyor.

Karar: koruma işini yapıyor, fakat bu videoda kaliteyi artırmıyor. Videonun tamamına uygulanmadı.

## Sıradaki adım

Aynı ayarı değiştirmeden çeşme, inek ve yol sahnelerine, ayrıca Galata klibine uygulamak.
