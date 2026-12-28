# ClarityFrame

[English](README.md) | Türkçe

ClarityFrame, düşük kaliteli videoyu kendi Mac'inizde 1080p'ye, 720p videoyu ise 4K'ya büyütür. Bu proje için eğitilmiş küçük bir model kullanır. Videonuz bilgisayarınızdan çıkmaz.

![240p, 360p, 480p ve 720p girdi için soldan sağa: büyütülmüş kaynak, ClarityFrame doğal, ClarityFrame keskin ve orijinal](docs/comparison.jpg)

*Kaynaklar önce soldaki boyuta küçültüldü ve sıkıştırıldı, sonra büyütüldü. Hepsi doğrulama kümesinden: model seçilirken kullanıldılar, eğitimde kullanılmadılar.*

## Sonuçlar

Gerçek 1080p videoya benzerlik, eğitim ve doğrulama kümelerinde olmayan, indirilmiş dört 360p videoda SSIM ile ölçüldü. Yüksek olan daha yakındır, 1.000 birebir aynı demektir. ClarityFrame burada **Doğal** görünümü kullanır.

| Video | ClarityFrame | realesrgan-x4plus | realesr-animevideov3 | Bikübik |
|---|---|---|---|---|
| Galata | **.708** | .684 | .682 | .680 |
| İnsanlar | **.849** | .792 | .815 | .831 |
| Ortaköy | **.847** | .841 | .839 | .835 |
| İsviçre | **.845** | .822 | .837 | .836 |
| **Ortalama** | **.812** | .785 | .793 | .795 |

ClarityFrame, Apple M2'de 360p videoda kare başına yaklaşık 0,2 saniye sürer. realesrgan-x4plus aynı bilgisayarda kare başına yaklaşık 7 saniye sürdü.

**Ne beklemelisiniz**

- Sıkıştırmanın sildiği ayrıntı geri gelmez. Yüzler, taşlar ve küçük yazılar orijinalden yumuşak kalır.
- **Keskin** görünüm kenarları sertleştirir ama gerçek ayrıntı eklemez. Aynı dört videoda ortalaması .791'dir, bikübiğin biraz altındadır.
- 144p ve 240p kaynaklar bulanık kalır. Bikübiğe göre kazanç orada küçüktür.
- realesrgan-x4plus çoğu zaman daha keskin görünür. Ancak ayrıntı uydurur veya siler, bu yüzden buradaki puanı daha düşüktür.
- Ölçüm küçüktür: dört video, her birinden sekiz kare ve iki ücretsiz araç. Ölçüm videoları bu depoda yoktur.

## Kurulum

Yapay zekâ modu için Apple işlemcili bir Mac gerekir. [Homebrew](https://brew.sh) da kurulu olmalıdır.

1. Araçları kurun:

   ```bash
   brew install ffmpeg node python@3.12
   ```

2. Projeyi indirin ve arayüzü derleyin:

   ```bash
   git clone https://github.com/Feridun44/ClarityFrame-Fast.git
   cd ClarityFrame-Fast
   npm ci
   npm run build
   ```

3. Yapay zekâ modu için Python ortamını oluşturun:

   ```bash
   python3.12 -m venv ~/tools/clarity-env
   ~/tools/clarity-env/bin/pip install torch numpy opencv-python-headless
   ```

4. Uygulamayı başlatın:

   ```bash
   python3 server.py
   ```

Depodaki modeller (`models/hizli.pt`, `models/detay5.pt`, `models/detay6.pt`, `models/detay7.pt`, `models/detay8.pt`).

## Kullanım

1. Tarayıcıda açılan sayfaya bir MP4, MOV, MKV veya AVI dosyası bırakın.
2. Desteklenen videolarda **Yapay zekâ → Detay** seçilir. **Doğal** veya **Keskin** görünümüne geçebilirsiniz. 720p üzeri videolarda **Hızlı** mod kaynak boyutunu korur.
3. Dışa aktarın, ardından MP4'ü indirin. İndirme bitene kadar terminali açık tutun.

Yapay zekâ modunun çıktı boyutu, videonuzun kısa kenarına bağlıdır. Süreler Apple M2 içindir.

| Kaynak | Çıktı | Kare başına süre | 30 fps'lik bir dakika |
|---|---|---|---|
| 360p'ye kadar | 1080p | 0,2 sn | 6 dakika |
| 480p | 1080p | 0,3 sn | 10 dakika |
| 720p | 4K (2160p) | 0,9 sn | 27 dakika |

480p ile 720p arasındaki boyutlar üç katına çıkar. Yapay zekâ modu 720p'den büyük videoları kabul etmez.

Kaynak boyutuna göre SSIM. Ölçüm için küçültülüp sıkıştırılmış dört doğrulama videosu kullanıldı (her birinden üç kare):

| Kaynak | Bikübik | Doğal | Keskin |
|---|---|---|---|
| 144p | .693 | .694 | .694 |
| 240p | .726 | .728 | .732 |
| 360p | .779 | .793 | .795 |
| 480p | .833 | .848 | .850 |
| 720p | .872 | .887 | .885 |

Bu kaynaklar indirilen videoların çoğundan temizdir, gerçek videolarda kazanç daha az olur. İndirilmiş 720p video ölçülmedi.

**Hızlı** mod her boyuttaki videoda gürültüyü azaltır ve keskinleştirir. Modeli kullanmadığı için kurulumun 3. adımını ve Mac gerektirmez. `Start.bat` bu modu Windows'ta başlatır, ancak Windows denenmedi.

Çıktıda ilk video ve ses akışı H.264 ve AAC olarak kalır. Altyazılar, ek ses akışları ve HDR korunmaz.

Komut satırından büyütmek için:

```bash
PYTHONPATH=. ~/tools/clarity-env/bin/python -m hizli.infer girdi.mp4 cikti.mp4 --model models/hizli.pt
```

**Detay 5** için komutta `--model models/hizli.pt` yerine `--model models/detay5.pt --detay` kullanın. Uygulamada özel Detay modeli için `CF_DETAIL_MODEL` ayarlanabilir. [Eğitim ve kaynaklar](docs/detail5.md).

[Detay 7](docs/detail7.md) için Yapay zekâ → Detay → Detay 7 seçin veya `--model models/detay7.pt --detay` kullanın. Desteklenen cihazlarda Core ML varsayılan olarak açıktır.

[Detay 8](docs/detail8.md) komşu karelerden yararlanır. Yapay zekâ → Detay → Detay 8 altında 1080p veya 4K seçin. Detay 7 ve 8 ağırlıkları birlikte gereklidir.

**Detay 6** için Yapay zekâ → Detay → Detay 6 seçin. Detay 5 varsayılan kalır. İki sürüm de varsa Core ML kullanır. Komut satırında `--model models/detay6.pt --detay` kullanın. [Eğitim ve sınırlamalar](docs/detail6.md).

Detay 5 dışa aktarımında Core ML kutusu hızlandırmayı açar. macOS 14+ ve MPS üzerinde en az 60 kare için isteğe bağlı `coremltools==9.0` paketini modelin Python ortamına kurun. Paket yoksa veya dönüştürme başarısızsa GPU kullanılır. Komut satırında kapatmak için `--cipsiz` ekleyin. Hız donanıma göre değişir.

Keskin görünüm için `--keskin 0.4` ekleyin. 0 ile 1 arasını kabul eder.

İki değişken varsayılan konumları değiştirir: PyTorch kurulu Python için `CF_FAST_PYTHON`, model dosyası için `CF_FAST_MODEL`.

## Nasıl çalışır

Model kareleri sırayla okur ve önceki karelerden öğrendiğini sonrakilere taşır. Optik akış önceki kareleri şimdiki kareyle hizalar. Böylece bir karede görünen ayrıntı sonrakine yardım edebilir. Kod `hizli/` klasöründedir.

Eğitimde yalnızca Wikimedia Commons'taki açık lisanslı videolar kullanıldı: 25'i eğitim, 6'sı doğrulama için. Düşük kaliteli eşleri, orijinaller küçültülüp bulanıklaştırılarak ve sıkıştırılarak üretildi.

## Geliştirme

```bash
npm test
npm run lint
PYTHONPATH=. ~/tools/clarity-env/bin/python -m unittest discover -s hizli/tests -t .
```

Eski komut satırı motorları [docs/eski-motorlar.md](docs/eski-motorlar.md) sayfasında anlatılır.

## Lisans

Kod ve `models/hizli.pt` [MIT lisanslıdır](LICENSE). React, React DOM ve Scheduler da MIT lisanslıdır ([THIRD_PARTY.txt](THIRD_PARTY.txt)). FFmpeg pakete dahil değildir.

Eğitim videoları CC BY veya CC0 lisanslıdır. Sahipleri [docs/egitim-videolari.md](docs/egitim-videolari.md) dosyasında listelenir.

Kıyas görseli şu videolardan kırpılıp boyutlandırılarak, sıkıştırılarak ve büyütülerek üretildi:

- 240p ve 360p satırları: [蒲台島天后廟20201019](https://commons.wikimedia.org/wiki/File%3A%E8%92%B2%E5%8F%B0%E5%B3%B6%E5%A4%A9%E5%90%8E%E5%BB%9F20201019.webm), Bert Brothers, [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/)
- 480p satırı: [Naturschutzgebiet Riedensee lub 2025-02-14 mov01](https://commons.wikimedia.org/wiki/File%3ANaturschutzgebiet_Riedensee_lub_2025-02-14_mov01.webm), Lukas Beck, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
- 720p satırı: [Crimea Mountains Russia - 4K Video](https://commons.wikimedia.org/wiki/File%3ACrimea_Mountains_Russia_-_4K_Video.webm), The View, [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/)

### Animasyon

Yapay zekâ bölümünde **Animasyon** seçeneğini açıp 1080p veya 4K seçin. Mac için [Real-ESRGAN NCNN Vulkan](https://github.com/xinntao/Real-ESRGAN-ncnn-vulkan) paketini `~/tools/realesrgan` içine açın veya `CF_REAL_ESRGAN` ile paket klasörünü belirtin. Çalıştırılabilir `realesrgan-ncnn-vulkan` ve `models/realesr-animevideov3-x4.bin` ile aynı adlı .param dosyası gerekir. Model uygulamayla dağıtılmaz.

ClarityFrame, önceki ve sonraki kareye doğru hareketi ölçer. İleri ve geri eşleşmeler tutarlıysa hareket yönündeki bulanıklığı azaltır ve komşudaki daha net çizgilerin bir bölümünü aktarır. Sahne geçişlerinde ve örtülen bölgelerde katkıyı sınırlar. AnimeVideo v3 ile 4× büyütülen görüntüyü %14 kaynakla birleştirir ve çıkış boyutuna ölçekler. Hareket bulanıklığı tamamen giderilemeyebilir. Üretilen ince ayrıntılar değişebilir.

[Animasyon 2 eğitimi ve veri lisansları](docs/animasyon2.md)

### Maksimum Kalite

Yapay zekâ bölümünde Maksimum Kalite'yi seçin. Animasyon 2 ve AnimeVideo v3 kurulumu ile Doğal modelinin ağırlıkları gerekir. İşlem 720p ve altındaki kaynaklarda yerel çalışır. 1080p veya 4K kısa kenar hedefidir.

Her kare renk ve görüntü değişimine göre kesme denetiminden geçer. Bölümün ilk 12 karesinden en fazla üçünde, aynı ayrıntılı alanda Doğal ve AnimeVideo karşılaştırılır. Puanlama çizgi karşılığı, gürültü, durağan alan değişimi ve kaynakla uyuma dayanır. En yüksek puanlı model ve renk ayarları bölüm boyunca korunur. Hareket düzeltmesi üç kare kullanır. Dar çizgiler yerel kontrastla belirginleştirilir. Büyütme sonrasında hareket eşleşmesine göre önceki karedeki ayrıntıdan yararlanılır.

Sahne raporu dışa aktarmadan sonra görüntülenir. Kısa önizleme farklı bir örnekten karar verebilir. Kesme algısı hızlı kamera hareketlerini veya ışık patlamalarını sahne geçişi sayabilir. Maksimum Kalite bir otomatik seçim modudur. Yazı tanıma yapmaz, eksik karakterleri doğrulayamaz ve tüm hareket izlerini gideremez.
