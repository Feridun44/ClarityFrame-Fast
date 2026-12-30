# ClarityFrame

Automatic Full HD is the default for supported clips. [V5M and earlier research tools](docs/v5.md) run separately.

English | [Türkçe](README.tr.md)

ClarityFrame upscales low quality video to 1080p, and 720p video to 4K, on your own Mac. It uses a small model trained for this project, and your video never leaves the computer.

![Enlarged source, ClarityFrame natural, ClarityFrame sharp and the original for 240p, 360p, 480p and 720p input](docs/comparison.jpg)

*Each source was shrunk to the size on the left, compressed, then upscaled. All come from the validation set, which was used to choose the model but not to train it.*

## Results

Closeness to the real 1080p video, measured with SSIM on four downloaded 360p videos outside the training and validation sets. Higher is closer, 1.000 is identical. These results cover **Maximum Quality**. **Natural** is the plain model, available from the command line.

| Video | Maximum Quality | Natural | realesrgan-x4plus | realesr-animevideov3 | Bicubic |
|---|---|---|---|---|---|
| Galata | .679 | **.708** | .684 | .682 | .680 |
| People | .825 | **.849** | .792 | .815 | .831 |
| Ortaköy | .827 | **.847** | .841 | .839 | .835 |
| Switzerland | .822 | **.845** | .822 | .837 | .836 |
| **Average** | .788 | **.812** | .785 | .793 | .795 |

**Maximum Quality scores below bicubic on SSIM.** It adds contrast to fine detail, and SSIM penalizes detail that is not exactly in place. It is the closest to the original in the amount of fine detail, measured on the same frames:

| | Original | Maximum Quality | Natural | Bicubic |
|---|---|---|---|---|
| Fine detail, share of the original | 100 % | 109 % | 82 % | 64 % |

This number says how much detail there is, not whether it is correct. If closeness to the source matters more than a crisp look, use Natural.

On an Apple M2, Maximum Quality takes about 0.4 seconds per frame for 360p video and Natural about 0.2 seconds. realesrgan-x4plus took about 7 seconds per frame on the same machine.

**What to expect**

- Detail that compression removed does not come back. Faces, stone and small text stay softer than the original.
- The **Sharp** look makes edges harder but does not add real detail. On the same four videos it averages .791, slightly below bicubic.
- 144p and 240p sources stay blurry. The gain over bicubic is small there.
- realesrgan-x4plus often looks sharper. It also invents or drops detail, which is why it scores lower than Natural here.
- The test is small: four videos, eight frames from each, two other free tools. The test videos are not included in this repository.

## Install

The AI mode needs a Mac with Apple silicon. You also need [Homebrew](https://brew.sh).

1. Install the tools:

   ```bash
   brew install ffmpeg node python@3.12
   ```

2. Download the project and build the interface:

   ```bash
   git clone https://github.com/Feridun44/ClarityFrame-Fast.git
   cd ClarityFrame-Fast
   npm ci
   npm run build
   ```

3. Create the Python environment for the AI mode:

   ```bash
   python3.12 -m venv ~/tools/clarity-env
   ~/tools/clarity-env/bin/pip install torch numpy opencv-python-headless
   ```

   Optional, on Apple Silicon with macOS 14 or later: this package lets Core ML run most of the model on the Neural Engine, which makes exports faster. Without it, the GPU does all the work.

   ```bash
   ~/tools/clarity-env/bin/pip install coremltools
   ```

4. Install the Real-ESRGAN package (52 MB) that the automatic mode uses. It is a separate download and is not part of this repository. Without it, the app uses only the built-in fast model.

   ```bash
   curl -L -o realesrgan-macos.zip https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesrgan-ncnn-vulkan-20220424-macos.zip
   mkdir -p ~/tools/realesrgan
   unzip realesrgan-macos.zip -d ~/tools/realesrgan
   chmod +x ~/tools/realesrgan/realesrgan-ncnn-vulkan
   ```

5. Start the app:

   ```bash
   python3 server.py
   ```

Included weights (`models/hizli.pt`, `models/detay5.pt`, `models/detay6.pt`, `models/detay7.pt`, `models/detay8.pt`).

## Use

1. Drop an MP4, MOV, MKV or AVI file on the page that opens in your browser. The page starts in Turkish and has a language button.
2. Choose 1080p or 4K on supported inputs with a short side up to 720 pixels. [Model setup and limits](docs/tek-kalite.md).
3. Click **Enhance video**, review the scene report and download the MP4.

Export times for Maximum Quality on an Apple M2 without a fan. Loading the models adds up to half a minute.

| Source | Output | Time per frame | One minute at 30 fps |
|---|---|---|---|
| 360p | 1080p | 0.4 s | 11 minutes |
| 480p | 1080p | 0.4 s | 13 minutes |
| 720p | 4K (2160p) | 2.9 s | 86 minutes |

Sizes between 480p and 720p become three times larger. The AI mode does not accept videos above 720p.

SSIM by source size, on four validation videos that were shrunk and compressed for the test (three frames each):

| Source | Bicubic | Natural | Sharp |
|---|---|---|---|
| 144p | .693 | .694 | .694 |
| 240p | .726 | .728 | .732 |
| 360p | .779 | .793 | .795 |
| 480p | .833 | .848 | .850 |
| 720p | .872 | .887 | .885 |

These sources are cleaner than most downloads, so expect less from real ones. Downloaded 720p video has not been measured.

The app reports when it falls back to the base upscaler or, if AI is unavailable, FFmpeg.

Only the first video and optional first audio stream are used. Subtitles, extra tracks and HDR are not retained.

To upscale from the command line:

```bash
PYTHONPATH=. ~/tools/clarity-env/bin/python -m hizli.infer input.mp4 output.mp4 --model models/hizli.pt
```

For **Detail 5**, replace `--model models/hizli.pt` with `--model models/detay5.pt --detay`. Set `CF_DETAIL_MODEL` for custom Detail weights in the app. [Training and sources](docs/detail5.md).

Legacy engines are documented in [Detail 6](docs/detail6.md), [Detail 7](docs/detail7.md) and [Detail 8](docs/detail8.md).

Add `--keskin 0.4` for the Sharp look. It accepts 0 to 1.

Two variables change the default locations: `CF_FAST_PYTHON` for the Python with PyTorch, `CF_FAST_MODEL` for the model file.

## How it works

The model reads frames in order and carries what it learned from earlier frames forward. Optical flow lines those earlier frames up with the current one, so detail visible in one frame can help the next. The code is in `hizli/`.

The base model was trained only on openly licensed video from Wikimedia Commons: 25 videos for training and 6 for validation. The low quality versions were made by shrinking, blurring and compressing the originals.

## Development

```bash
npm test
npm run lint
PYTHONPATH=. ~/tools/clarity-env/bin/python -m unittest discover -s hizli/tests -t .
```

Older command line engines are described in [docs/eski-motorlar.md](docs/eski-motorlar.md) (Turkish).

## License

The code and all weights in `models/` are under the [MIT License](LICENSE). React, React DOM and Scheduler are also MIT ([THIRD_PARTY.txt](THIRD_PARTY.txt)). FFmpeg is not included.

The training material is not included. It is under its own terms:

- Videos: CC BY or CC0. Authors are listed for [landscapes and scenes](docs/egitim-videolari.md), [moving faces](docs/detail4.md) and [animation](docs/animasyon2.md).
- Portrait photos: CC BY, CC0 or [NASA media guidelines](https://www.nasa.gov/nasa-brand-center/images-and-media/). See the [full list](docs/detail3-sources.md). NASA does not endorse this project.
- Text and signs: drawn with Noto Sans, SIL OFL 1.1.

Real-ESRGAN is a separate download with [its own license](https://github.com/xinntao/Real-ESRGAN/blob/master/LICENSE).

Comparison image: frames cropped, resized, compressed and upscaled from these videos.

- 240p and 360p rows: [蒲台島天后廟20201019](https://commons.wikimedia.org/wiki/File%3A%E8%92%B2%E5%8F%B0%E5%B3%B6%E5%A4%A9%E5%90%8E%E5%BB%9F20201019.webm) by Bert Brothers, [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/)
- 480p row: [Naturschutzgebiet Riedensee lub 2025-02-14 mov01](https://commons.wikimedia.org/wiki/File%3ANaturschutzgebiet_Riedensee_lub_2025-02-14_mov01.webm) by Lukas Beck, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
- 720p row: [Crimea Mountains Russia - 4K Video](https://commons.wikimedia.org/wiki/File%3ACrimea_Mountains_Russia_-_4K_Video.webm) by The View, [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/)

### Detay 9 (deneysel)

Mac için [Real-ESRGAN NCNN Vulkan](https://github.com/xinntao/Real-ESRGAN/releases/tag/v0.2.5.0) paketinin açıldığı klasörü `CF_REAL_ESRGAN` ile belirtin. Varsayılan klasör `~/tools/realesrgan`. Çalıştırılabilir `realesrgan-ncnn-vulkan` ve `models/realesrgan-x4plus.{param,bin}` gerekir. Model ve ikili dosyalar repoya dahil değildir. Hızlı modun mevcut Python ortamını kullanır. Çalışırken indirme ya da medya yüklemesi yapmaz.

Detay 9 kısa kenarı 240 pikselden küçük kaynaklarda iki kez 4× üretken büyütme yapar. İkinci geçiş için ilk sonucu 270p'ye indirir. Diğer kaynaklarda tek geçiş yapar. İki ölçeği 1080p'de birleştirir, komşu kareleri DIS optik akışla hizalar ve renk uyuşmazlığında katkılarını azaltır. Önizleme de GPU kullanır ve yavaştır. Üretilen yüz, simge ve harfler güvenilir kanıt sayılmaz. Core ML ayarı bu mod için geçerli değildir.

### Animation

Install [Real-ESRGAN NCNN Vulkan](https://github.com/xinntao/Real-ESRGAN/releases/tag/v0.2.5.0) in `~/tools/realesrgan` or set `CF_REAL_ESRGAN` to the extracted directory. Requires the executable and both `models/realesr-animevideov3-x4` files (.bin and .param). Weights are not bundled.

ClarityFrame uses bidirectional motion checks to limit directional deblurring and contour transfer across cuts and occlusions. It blends the AnimeVideo v3 4× result with 14% of the restored input and scales to the requested output size. Fast motion may still look soft or show inaccurate detail.

[Animation 2 training and dataset credits](docs/animasyon2.md)

### Maximum Quality

The automatic pipeline uses models/hizli.pt, models/tek.pt and AnimeVideo v3. For each detected shot, Natural and AnimeVideo compete on a detailed crop of up to three frames sampled from the first twelve. Contour agreement, flat-region noise and source fidelity guide selection. The pipeline applies motion deblurring, narrow-stroke enhancement, optional three-frame detail synthesis, and motion-compensated detail stabilization. Review the scene report after export. Short previews may use a different sample. Fast cuts, unreadable symbols and extreme blur remain challenging.

[Training and evaluation](docs/zamansal-ayrinti.md). The experimental network is off by default. For evaluation use `maximum(images, texture=True)` with `models/texture.pt`. Contrast and saturation gains are disabled.
