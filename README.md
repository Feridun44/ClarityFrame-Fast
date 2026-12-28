# ClarityFrame

English | [Türkçe](README.tr.md)

ClarityFrame upscales low quality video to 1080p, and 720p video to 4K, on your own computer. It uses a small model trained for this project, and your video never leaves the computer.

![Enlarged source, ClarityFrame natural, ClarityFrame sharp and the original for 240p, 360p, 480p and 720p input](docs/comparison.jpg)

*Each source was shrunk to the size on the left, compressed, then upscaled. All come from the validation set, which was used to choose the model but not to train it.*

## Results

Closeness to the real 1080p video, measured with SSIM on four downloaded 360p videos outside the training and validation sets. Higher is closer, 1.000 is identical. ClarityFrame uses its default **Natural** look here.

| Video | ClarityFrame | realesrgan-x4plus | realesr-animevideov3 | Bicubic |
|---|---|---|---|---|
| Galata | **.708** | .684 | .682 | .680 |
| People | **.849** | .792 | .815 | .831 |
| Ortaköy | **.847** | .841 | .839 | .835 |
| Switzerland | **.845** | .822 | .837 | .836 |
| **Average** | **.812** | .785 | .793 | .795 |

On an Apple M2, ClarityFrame takes about 0.2 seconds per frame for 360p video. realesrgan-x4plus took about 7 seconds per frame on the same machine.

**What to expect**

- Detail that compression removed does not come back. Faces, stone and small text stay softer than the original.
- The **Sharp** look makes edges harder but does not add real detail. On the same four videos it averages .791, slightly below bicubic.
- 144p and 240p sources stay blurry. The gain over bicubic is small there.
- realesrgan-x4plus often looks sharper. It also invents or drops detail, which is why it scores lower here.
- The test is small: four videos, eight frames from each, two other free tools. The test videos are not included in this repository.

## Install

### NVIDIA CUDA (experimental)

On Linux, install an NVIDIA driver, FFmpeg, Node, and a Python environment with CUDA-enabled PyTorch, NumPy and opencv-python-headless. Activate that environment in the project directory. The first two commands check the hardware. The model test skips on hosts without CUDA.

```bash
python -c "from hizli.infer import cihaz_tipi; print(cihaz_tipi('cuda'))"
python -m unittest discover -s hizli/tests -p test_cuda.py -v
npm ci && npm run build
CF_FAST_DEVICE=cuda CF_FAST_PYTHON="$(command -v python)" python server.py
```

Use e.g. `CF_FAST_DEVICE=cuda:0` to select a GPU. NVIDIA defaults to FP32. To try FP16, restart with `CF_FAST_FP16=1` alongside the same environment variables. Physical NVIDIA hardware remains unverified. Optical flow and encoding stay on CPU. Run the benchmark with and without `--fp16`. Each run checks serial and parallel outputs within one precision, not equality across precisions.

```bash
python -m hizli.kiyas input.mp4 --cihaz cuda --tekrar 3
```

### Mac (Apple silicon)

Install [Homebrew](https://brew.sh).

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

4. Start the app:

   ```bash
   python3 server.py
   ```

The model is already in the repository (`models/hizli.pt`, 3 MB).

## Use

1. Drop an MP4, MOV, MKV or AVI file on the page that opens in your browser. The page starts in Turkish and has a language button.
2. Choose **AI**, then a look: **Natural** (default) stays closest to the original, **Sharp** has harder edges. Drag the line to compare the frame before and after.
3. Export, then download the MP4. Keep the terminal open until the download ends.

The output size of the AI mode depends on the short side of your video. Times are for an Apple M2.

| Source | Output | Time per frame | One minute at 30 fps |
|---|---|---|---|
| Up to 360p | 1080p | 0.2 s | 6 minutes |
| 480p | 1080p | 0.3 s | 10 minutes |
| 720p | 4K (2160p) | 0.9 s | 27 minutes |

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

The **Fast** mode reduces noise and sharpens videos of any size. It does not use the model, so it does not need step 3 of the installation or a Mac. `Start.bat` starts it on Windows, but Windows has not been tested.

The output keeps the first video and audio track as H.264 and AAC. Subtitles, extra audio tracks and HDR are not kept.

To upscale from the command line:

```bash
PYTHONPATH=. ~/tools/clarity-env/bin/python -m hizli.infer input.mp4 output.mp4 --model models/hizli.pt
```

Add `--keskin 0.4` for the Sharp look. It accepts 0 to 1.

Two variables change the default locations: `CF_FAST_PYTHON` for the Python with PyTorch, `CF_FAST_MODEL` for the model file.

## How it works

The model reads frames in order and carries what it learned from earlier frames forward. Optical flow lines those earlier frames up with the current one, so detail visible in one frame can help the next. The code is in `hizli/`.

Training used only openly licensed video from Wikimedia Commons: 25 videos for training and 6 for validation. The low quality versions were made by shrinking, blurring and compressing the originals.

## Development

```bash
npm test
npm run lint
PYTHONPATH=. ~/tools/clarity-env/bin/python -m unittest discover -s hizli/tests -t .
```

Older command line engines are described in [docs/eski-motorlar.md](docs/eski-motorlar.md) (Turkish).

## License

The code and `models/hizli.pt` are under the [MIT License](LICENSE). React, React DOM and Scheduler are also MIT ([THIRD_PARTY.txt](THIRD_PARTY.txt)). FFmpeg is not included.

The training videos are under CC BY or CC0. Their authors are listed in [docs/egitim-videolari.md](docs/egitim-videolari.md).

Comparison image: frames cropped, resized, compressed and upscaled from these videos.

- 240p and 360p rows: [蒲台島天后廟20201019](https://commons.wikimedia.org/wiki/File%3A%E8%92%B2%E5%8F%B0%E5%B3%B6%E5%A4%A9%E5%90%8E%E5%BB%9F20201019.webm) by Bert Brothers, [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/)
- 480p row: [Naturschutzgebiet Riedensee lub 2025-02-14 mov01](https://commons.wikimedia.org/wiki/File%3ANaturschutzgebiet_Riedensee_lub_2025-02-14_mov01.webm) by Lukas Beck, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
- 720p row: [Crimea Mountains Russia - 4K Video](https://commons.wikimedia.org/wiki/File%3ACrimea_Mountains_Russia_-_4K_Video.webm) by The View, [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/)
