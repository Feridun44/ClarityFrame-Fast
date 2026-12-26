# ClarityFrame

[English](README.md) | Türkçe

ClarityFrame, düşük kaliteli videoyu kendi Mac'inizde 1080p'ye, 720p videoyu ise 4K'ya büyütür. Bu proje için eğitilmiş küçük bir model kullanır. Videonuz bilgisayarınızdan çıkmaz.

![Soldan sağa: 360p girdi, realesrgan-x4plus, ClarityFrame ve orijinal](docs/comparison.jpg)

*Kaynaklar önce 360p'ye küçültüldü ve sıkıştırıldı, sonra büyütüldü. İkisi de doğrulama kümesinden: model seçilirken kullanıldılar, eğitimde kullanılmadılar.*

## Sonuçlar

Gerçek 1080p videoya benzerlik, eğitim ve doğrulama kümelerinde olmayan dört videoda SSIM ile ölçüldü. Yüksek olan daha yakındır, 1.000 birebir aynı demektir.

| Video | ClarityFrame | realesrgan-x4plus | realesr-animevideov3 | Bikübik |
|---|---|---|---|---|
| Galata | **.708** | .684 | .682 | .680 |
| İnsanlar | **.849** | .792 | .815 | .831 |
| Ortaköy | **.848** | .841 | .839 | .835 |
| İsviçre | **.847** | .822 | .837 | .836 |
| **Ortalama** | **.813** | .785 | .793 | .795 |

ClarityFrame, Apple M2'de 360p videoda kare başına yaklaşık 0,2 saniye sürer. realesrgan-x4plus aynı bilgisayarda kare başına yaklaşık 7 saniye sürdü.

**Ne beklemelisiniz**

- Sıkıştırmanın sildiği ayrıntı geri gelmez. Yüzler, taşlar ve küçük yazılar orijinalden yumuşak kalır.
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

Model zaten depodadır (`models/hizli.pt`, 3 MB).

## Kullanım

1. Tarayıcıda açılan sayfaya bir MP4, MOV, MKV veya AVI dosyası bırakın.
2. **Yapay zekâ** modunu seçin. Çizgiyi sürükleyerek karenin önceki ve sonraki halini karşılaştırın.
3. Dışa aktarın, ardından MP4'ü indirin. İndirme bitene kadar terminali açık tutun.

Yapay zekâ modunun çıktı boyutu, videonuzun kısa kenarına bağlıdır. Süreler Apple M2 içindir.

| Kaynak | Çıktı | Kare başına süre | 30 fps'lik bir dakika |
|---|---|---|---|
| 360p'ye kadar | 1080p | 0,2 sn | 6 dakika |
| 480p | 1080p | 0,3 sn | 9 dakika |
| 720p | 4K (2160p) | 0,6 sn | 19 dakika |

480p ile 720p arasındaki boyutlar üç katına çıkar. Yapay zekâ modu 720p'den büyük videoları kabul etmez.

Model 360p girdiyle eğitildi. Yine de 4K orijinali olan iki 720p klipte bikübik büyütmeyi geçti: SSIM .850'ye karşı .832 ve .783'e karşı .748.

**Hızlı** mod her boyuttaki videoda gürültüyü azaltır ve keskinleştirir. Modeli kullanmadığı için kurulumun 3. adımını ve Mac gerektirmez. `Start.bat` bu modu Windows'ta başlatır, ancak Windows denenmedi.

Çıktıda ilk video ve ses akışı H.264 ve AAC olarak kalır. Altyazılar, ek ses akışları ve HDR korunmaz.

Komut satırından büyütmek için:

```bash
PYTHONPATH=. ~/tools/clarity-env/bin/python -m hizli.infer girdi.mp4 cikti.mp4 --model models/hizli.pt
```

İki değişken varsayılan konumları değiştirir: PyTorch kurulu Python için `CF_FAST_PYTHON`, model dosyası için `CF_FAST_MODEL`.

## Nasıl çalışır

Model kareleri sırayla okur ve önceki karelerden öğrendiğini sonrakilere taşır. Optik akış önceki kareleri şimdiki kareyle hizalar. Böylece bir karede görünen ayrıntı sonrakine yardım edebilir. Kod `hizli/` klasöründedir.

Eğitimde yalnızca Wikimedia Commons'taki açık lisanslı videolar kullanıldı: 16'sı eğitim, 4'ü doğrulama için. Düşük kaliteli eşleri, orijinaller küçültülüp bulanıklaştırılarak ve sıkıştırılarak üretildi.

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

Kıyas görseli şu videolardan kırpılıp küçültülerek ve büyütülerek üretildi:

- Üst: [蒲台島天后廟20201019](https://commons.wikimedia.org/wiki/File:%E8%92%B2%E5%8F%B0%E5%B3%B6%E5%A4%A9%E5%90%8E%E5%BB%9F20201019.webm), Bert Brothers, [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/)
- Alt: [Black Cat walking](https://commons.wikimedia.org/wiki/File:Black_Cat_walking.webm), Dzkouslavia, CC0
