# ClarityFrame

English | [Türkçe](README.tr.md)

ClarityFrame upscales low quality video to 1080p, and 720p video to 4K, on your own Mac. It uses a small model trained for this project, and your video never leaves the computer.

![360p input, realesrgan-x4plus, ClarityFrame and the original side by side](docs/comparison.jpg)

*Each source was shrunk to 360p, compressed, then upscaled. Both come from the validation set, which was used to choose the model but not to train it.*

## Results

Closeness to the real 1080p video, measured with SSIM on four videos outside the training and validation sets. Higher is closer, 1.000 is identical.

| Video | ClarityFrame | realesrgan-x4plus | realesr-animevideov3 | Bicubic |
|---|---|---|---|---|
| Galata | **.708** | .684 | .682 | .680 |
| People | **.849** | .792 | .815 | .831 |
| Ortaköy | **.848** | .841 | .839 | .835 |
| Switzerland | **.847** | .822 | .837 | .836 |
| **Average** | **.813** | .785 | .793 | .795 |

On an Apple M2, ClarityFrame takes about 0.2 seconds per frame for 360p video. realesrgan-x4plus took about 7 seconds per frame on the same machine.

**What to expect**

- Detail that compression removed does not come back. Faces, stone and small text stay softer than the original.
- realesrgan-x4plus often looks sharper. It also invents or drops detail, which is why it scores lower here.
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

4. Start the app:

   ```bash
   python3 server.py
   ```

The model is already in the repository (`models/hizli.pt`, 3 MB).

## Use

1. Drop an MP4, MOV, MKV or AVI file on the page that opens in your browser. The page starts in Turkish and has a language button.
2. Choose **AI**. Drag the line to compare the frame before and after.
3. Export, then download the MP4. Keep the terminal open until the download ends.

The output size of the AI mode depends on the short side of your video. Times are for an Apple M2.

| Source | Output | Time per frame | One minute at 30 fps |
|---|---|---|---|
| Up to 360p | 1080p | 0.2 s | 6 minutes |
| 480p | 1080p | 0.3 s | 9 minutes |
| 720p | 4K (2160p) | 0.6 s | 19 minutes |

Sizes between 480p and 720p become three times larger. The AI mode does not accept videos above 720p.

The model was trained on 360p input. On two 720p clips with a 4K original it still beat bicubic upscaling: SSIM .850 against .832, and .783 against .748.

The **Fast** mode reduces noise and sharpens videos of any size. It does not use the model, so it does not need step 3 of the installation or a Mac. `Start.bat` starts it on Windows, but Windows has not been tested.

The output keeps the first video and audio track as H.264 and AAC. Subtitles, extra audio tracks and HDR are not kept.

To upscale from the command line:

```bash
PYTHONPATH=. ~/tools/clarity-env/bin/python -m hizli.infer input.mp4 output.mp4 --model models/hizli.pt
```

Two variables change the default locations: `CF_FAST_PYTHON` for the Python with PyTorch, `CF_FAST_MODEL` for the model file.

## How it works

The model reads frames in order and carries what it learned from earlier frames forward. Optical flow lines those earlier frames up with the current one, so detail visible in one frame can help the next. The code is in `hizli/`.

Training used only openly licensed video from Wikimedia Commons: 16 videos for training and 4 for validation. The low quality versions were made by shrinking, blurring and compressing the originals.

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

Comparison image, cropped, shrunk and upscaled from:

- Top: [蒲台島天后廟20201019](https://commons.wikimedia.org/wiki/File:%E8%92%B2%E5%8F%B0%E5%B3%B6%E5%A4%A9%E5%90%8E%E5%BB%9F20201019.webm) by Bert Brothers, [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/)
- Bottom: [Black Cat walking](https://commons.wikimedia.org/wiki/File:Black_Cat_walking.webm) by Dzkouslavia, CC0
