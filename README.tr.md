# ClarityFrame

[English](README.md) | Türkçe

ClarityFrame, düşük kaliteli videoyu kendi bilgisayarınızda 1080p'ye, 720p videoyu ise 4K'ya büyütür. Bu proje için eğitilmiş küçük bir model kullanır. Videonuz bilgisayarınızdan çıkmaz.

![240p, 360p, 480p ve 720p girdi için soldan sağa: büyütülmüş kaynak, ClarityFrame doğal, ClarityFrame keskin ve orijinal](docs/comparison.jpg)

*Kaynaklar önce soldaki boyuta küçültüldü ve sıkıştırıldı, sonra büyütüldü. Hepsi doğrulama kümesinden: model seçilirken kullanıldılar, eğitimde kullanılmadılar.*

## Sonuçlar

Gerçek 1080p videoya benzerlik, eğitim ve doğrulama kümelerinde olmayan, indirilmiş dört 360p videoda SSIM ile ölçüldü. Yüksek olan daha yakındır, 1.000 birebir aynı demektir. ClarityFrame burada varsayılan **Doğal** görünümü kullanır.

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

### NVIDIA CUDA (deneysel)

Linux üzerinde NVIDIA sürücüsü, FFmpeg, Node ve CUDA destekli PyTorch, NumPy ve opencv-python-headless içeren bir Python ortamı gerekir. Proje klasöründe bu ortamı etkinleştirin. İlk iki komut donanımı kontrol eder. NVIDIA kartı yoksa model testi atlanır.

```bash
python -c "from hizli.infer import cihaz_tipi; print(cihaz_tipi('cuda'))"
python -m unittest discover -s hizli/tests -p test_cuda.py -v
npm ci && npm run build
CF_FAST_DEVICE=cuda CF_FAST_PYTHON="$(command -v python)" python server.py
```

Tek kart seçmek için örneğin `CF_FAST_DEVICE=cuda:0` kullanın. NVIDIA'da varsayılan FP32'dir. FP16 denemek için sunucuyu aynı ortam değişkenlerine `CF_FAST_FP16=1` ekleyerek yeniden başlatın. NVIDIA desteği fiziksel kartta henüz doğrulanmadı. Model GPU'da çalışır. Hareket analizi ve video kodlama CPU'da kalır. Kıyas komutunu önce normal, sonra `--fp16` ekleyerek çalıştırın. Her çalıştırma kendi içinde seri ve paralel işlemi karşılaştırır. İki hassasiyet arasında çıktı eşitliği beklenmez.

```bash
python -m hizli.kiyas input.mp4 --cihaz cuda --tekrar 3
```

### Mac (Apple Silicon)

[Homebrew](https://brew.sh) gerekir.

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

   İsteğe bağlı, macOS 14 ve sonrası yüklü Apple Silicon Mac'lerde: bu paketle Core ML modelin büyük kısmını Neural Engine'de çalıştırabilir ve dışa aktarma hızlanır. Paket yoksa bütün işi ekran kartı yapar.

   ```bash
   ~/tools/clarity-env/bin/pip install coremltools
   ```

4. Uygulamayı başlatın:

   ```bash
   python3 server.py
   ```

Model zaten depodadır (`models/hizli.pt`, 3 MB).

## Kullanım

1. Tarayıcıda açılan sayfaya bir MP4, MOV, MKV veya AVI dosyası bırakın.
2. **Yapay zekâ** modunu, ardından görünümü seçin: **Doğal** (varsayılan) orijinale en yakın kalır, **Keskin** kenarları sertleştirir. Çizgiyi sürükleyerek karenin önceki ve sonraki halini karşılaştırın.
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

## Önizleme ve hız testi

AI önizlemesi önceki karelerden hareket bilgisini alır. Yalnız gösterilecek son kareyi büyütür ve ara dosyaya kayıpsız H.264 olarak yazar. Tam videoda farklı sıkıştırma ve daha uzun kare geçmişi nedeniyle küçük farklar görülebilir.

Hareket hesabını ayrı bir iş parçacığına taşıyan deneysel seçeneği ölçmek için proje klasöründe, kısa bir SDR videoyla çalıştırın. Mac için örnek komut aşağıda.

```bash
~/tools/clarity-env/bin/python -m hizli.kiyas ornek.mp4 --tekrar 3
```

Her tekrar aynı videoyu iki kez işler. Ölçüme modelin diskten yüklenmesi ve çıktı doğrulaması dahil değildir. Ara videolar otomatik silinir. Program, çözülen kareler, ses veya zamanlar farklıysa durur. Eşleşme yalnız iki yöntemin aynı çıktıyı verdiğini gösterir. Görsel iyileşmeyi ölçmez.

Hız oranı 1'den büyükse paralel yöntem daha hızlıdır. Neural Engine yolunu denemek için en az 60 kare kullanın. Karşılaştırma için `--cipsiz` seçeneğiyle de çalıştırabilirsiniz. Daha hızlı sonuç alırsanız dışa aktarırken `python -m hizli.infer` komutuna `--paralel` ekleyin. Uygulamanın varsayılanı seri işlem olarak kalır.

## Deneysel çift yönlü gürültü azaltma

Mac'te proje dizininden sunucuyu aşağıdaki komutla başlatın. Normal başlatmada özellik kapalıdır.

```bash
CF_FAST_BIDIRECTIONAL=1 python3 server.py
```

AI önizlemesi ve dışa aktarma için geçerlidir. Komut satırında `python -m hizli.infer` komutuna `--cift-yon` ekleyin. `--paralel` ile birlikte kullanılamaz.

Her kare için bir önceki ve bir sonraki ham kare hizalanır. İleri ve geri hareket birbirini doğrulamıyorsa, renk farkı büyükse veya görüntü sınırı aşılırsa ilgili komşu katkısı sıfırlanır. Algılanan sahne değişimlerinde ağın geçmişi sıfırlanır. İlk ve son karede yalnız mevcut komşu kullanılır. Optik akış CPU üzerinde ek işlem gerektirir. Ağ tek yönde bir kez çalışır ve ağırlıkları değişmez.

Üç ek paketin her birinde beş profilin her birinden `change` değerine göre ikinci sıradaki klip seçildi. İlk sıradaki klipler ayarlama için kullanıldı. Modelin 96×96 girdiden ürettiği 12 RGB kare, 288×288 hedefle kodlama öncesinde karşılaştırıldı. CPU üzerinde klip başına PSNR farkı ortalama +0,023 dB oldu. Dört ondalık basamakta 8 artış, 5 eşit sonuç ve 2 düşüş ölçüldü. Bu küçük kontrol grubu gelecekteki eğitim havuzundandır. Uzun videolarda titreme veya hız iyileşmesini göstermez.

## Hareket bulanıklığı düzeltmesi (deneysel)

Proje klasöründe sunucuyu aşağıdaki gibi başlatın. Normal başlatmada filtre kapalıdır.

```bash
CF_FAST_MOTION=1 python3 server.py
```

Komut satırında `python -m hizli.infer` komutuna `--hareket` eklenebilir. AI önizlemesi ve dışa aktarma aynı filtreyi kullanır. Çift yönlü mod da açıksa önce gürültü azaltılır. Ağın ağırlıkları değişmez.

Filtre, mevcut optik akışın yönünde yumuşak kenarları arar. İlk kare, algılanan sahne kesmeleri ve iki pikseli aşmayan hareketler korunur. Uyuşmayan komşuların etkisi azaltılır. Ağ girişindeki değişim renk kanalı başına en çok 6 düzeydir. Ağ çıkışına bu sınır uygulanmaz. Hareketli küçük nesneler net bir arka plan önünde gözden kaçabilir.

CPU üzerinde, kodlama öncesi RGB PSNR karşılaştırması yapıldı. 12 görüntüden üretilen altı karelik yatay kaydırmalarda hareket kare başına 6 girdi pikseliydi. Beş piksel yatay bulanıklık eklendiğinde 8 sonuç iyileşti, 4 sonuç geriledi. Ortalama fark +0,015 dB oldu. Ayrı bir denemede 15 gerçek klibe yatay veya dikey beş piksellik yapay bulanıklık eklendi. Bir sonuç iyileşti, 3 sonuç geriledi, 11 sonuç aynı kaldı. Ortalama fark +0,0005 dB oldu. Ek bulanıklık uygulanmayan 27 kontrolde PSNR aynı kaldı. Bu kısa denemeler doğal kamera bulanıklığına veya uzun videolarda titremeye ilişkin bir iyileşme kanıtlamıyor.

## Yüz ve ince detay (deneysel)

Normal başlatmada kapalıdır. Mac'te proje kökünden aşağıdaki komutlarla etkinleştirilir. İlk komutlar yalnızca algılama modelini indirir. ClarityFrame video göndermez ve kendiliğinden model indirmez.

```bash
mkdir -p "$HOME/tools/clarity-models"
model="$HOME/tools/clarity-models/face_detection_yunet_2023mar.onnx"
curl -fL https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx -o "$model" &&
CF_FAST_FACE_MODEL="$model" python3 server.py
```

Komut satırında `python -m hizli.infer` komutuna `--yuz-modeli "$model"` eklenebilir. Algılayıcı [OpenCV Zoo YuNet 2023mar](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet) dosyasıdır. [Kaynak lisansı](https://github.com/opencv/opencv_zoo/blob/main/models/face_detection_yunet/LICENSE) ve modelin kullanım koşulları ayrıca değerlendirilmelidir. Uygulama dosyanın SHA-256 özetini kontrol eder. Bu dosya depoya eklenmemiştir.

Modu ilk denemede Doğal görünümle kullanın. AI çıktısında YuNet yüz ve göz konumlarını bulur. Filtre gözlerin çevresi ve tahmini saç çizgisindeki yerel parlaklık ayrıntılarını en fazla 5 seviye artırır veya azaltır. Piksel konumları değişmez. Yeni yüz üretmez. 32 pikselden küçük yüzleri ve düşük güvenli tespitleri atlar. Her kare bağımsız algılandığından hızlı dönüşlerde etki değişebilir. Ek işlem CPU üzerinde yapılır.

Dört adet 12 karelik örnek 288×288 boyutundan 96×96 boyutuna indirildi. Ek Gauss bulanıklığı uygulanan sürümlerde tam kare PSNR ortalama 0,003 dB arttı. Bir klipte algılama eşiği geçilmedi. Ek bulanıklık olmayan dört sürümün üçü değişmedi, birinde yaklaşık 0,0006 dB kayıp görüldü. Ayrı yedi kontrol klibinde filtre devreye girmedi. Bunlar küçük geliştirme testleridir. Kimlik benzerliği veya uzun videolardaki tutarlılık ölçülmedi.
