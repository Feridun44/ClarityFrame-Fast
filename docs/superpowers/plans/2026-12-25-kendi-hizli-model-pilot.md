# Kendi Hızlı Model Pilotu Uygulama Planı

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 360p videoyu 1080p'ye büyüten 32 x 8 ağı eğitmek ve algı kayıplı sürümün yalnızca L1 sürümünü geçip geçmediğini ölçmek.

**Architecture:** Kaynak videolar önce H.264 ile bozulmuş 360p / temiz 1080p klip çiftlerine çevrilir. Eğitim bu çiftlerden parça alır. Ölçüm kodu eğitim kodundan ayrıdır ve başka taraf yazar.

**Tech Stack:** Python 3.12, torch 2.16, OpenCV, NumPy, FFmpeg (libx264), unittest.

**Spec:** `docs/superpowers/specs/2026-12-25-kendi-hizli-model-design.md`

## Global Constraints

- Kod `hizli/` paketinde, testler `hizli/tests/` altında. `veri/` git'e girmez.
- Diziler RGB, `[0,1]`, float32, NCHW. Ölçek her yerde 3.
- Eğitim FP32, çıkarım MPS'te float16.
- 360p İsviçre çifti eğitimde ve ayar seçiminde kullanılmaz.
- Ayrım kaynağa göre: aynı sahip ve aynı olayın videoları aynı tarafta kalır.
- Ücretli API, bulut GPU ve onaysız indirme yok.
- Çalıştırma: `PY=$HOME/Documents/Codex/2026-12-24/users-feridun-documents-codex-2026-12/work/v8/env/bin/python`, test: `$PY -m unittest discover -s hizli/tests -t .`

## Review Focus

- Yatay video: dikeyle aynı kodla 3 kat büyür (Görev 1, 6).
- Sessiz video: çıkarım hata vermez (Görev 6).
- Kaynakta sahne kesmesi: klip kesmeyi içerse de girdi ve hedef kareleri aynı kalır (Görev 2).
- Eğitimin yarıda kesilmesi: son kayıttan sürer (Görev 5).
- 360p olmayan girdi: önce kısa kenar 360'a getirilir, çıktı kısa kenarı 1080 olur (Görev 6).

---

### Görev 1: Ağ (Claude)

**Files:** Create `hizli/__init__.py`, `hizli/model.py`, `hizli/tests/__init__.py`, `hizli/tests/test_model.py`

**Interfaces:** Produces `HizliAg(kanal: int = 32, katman: int = 8)`, `forward(x) -> Tensor`

- [ ] **Step 1:** Test yaz: `(1,3,64,64)` girdi `(1,3,192,192)`, `(1,3,360,640)` girdi `(1,3,1080,1920)` verir. Yeni kurulan ağın çıktısı `F.interpolate(x, scale_factor=3, mode="bicubic", align_corners=False)` ile 1e-6 içinde aynıdır. Parametre sayısı 100 binden azdır.
- [ ] **Step 2:** Testi çalıştır, `ModuleNotFoundError` gör.
- [ ] **Step 3:** Ağı yaz: 3x3 giriş, 8 adet 3x3 gövde, LeakyReLU(0.1), 27 kanallı son katman, PixelShuffle(3), bikübik tabana ekleme. Son katman ağırlık ve bias değerleri sıfırla başlar.
- [ ] **Step 4:** Testler geçer. Commit: `Add fast 3x network`.

### Görev 2: Bozma ve klip hazırlama (Codex)

**Files:** Create `hizli/degrade.py`, `hizli/prepare_clips.py`, `hizli/tests/test_degrade.py`

**Interfaces:** Produces `boz(kareler: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, dict]`: `(T,1080,1920,3)` veya dikey uint8 RGB alır, 3 kat küçük uint8 RGB ve kullanılan ayarları döndürür. `prepare_clips.py` şunu yazar: `veri/klip/{egitim,dogrulama}/<video>_<no>/{lr,hr}.npy` ve `ayar.json`.

- [ ] **Step 1:** Test yaz: 32 kare 1080x1920 girdi 32 kare 360x640 verir. Aynı tohum aynı sonucu verir. 1000 ayar çekiminde temiz/hafif/ağır oranları %25/%55/%20'den en fazla 5 puan sapar. Hafif CRF 18–27, ağır CRF 28–35 aralığındadır. Her karede farklı düz renk olan klipte girdi ve hedef sırası aynıdır, ortasında kesme olan klipte de.
- [ ] **Step 2:** Testin başarısız olduğunu gör.
- [ ] **Step 3:** `boz` yaz: Gauss bulanıklığı sigma 0–1,5, area/bikübik/Lanczos küçültme, gürültü 0–4/255, FFmpeg libx264. Temiz sınıfta yalnızca küçültme var.
- [ ] **Step 4:** `prepare_clips.py` yaz: her kaynağı kısa kenarı 1080 olacak biçimde area ile küçült, videoya eşit dağıtılmış 32 karelik klipler al, toplam 4.000–6.000 kare. 16 eğitim, 4 doğrulama videosu. Toplam disk 12 GB'ı geçecekse yazmadan önce hata ver. Hedefi 384x384 kırpımlarla sakla.
- [ ] **Step 5:** Testler geçer. Commit: `Add paired clip preparation`.

### Görev 3: Ölçüm (Codex)

**Files:** Create `hizli/metrics.py`, `hizli/temporal_metrics.py`, `hizli/tests/test_metrics.py`

**Interfaces:** Produces `ssim_y(a, b) -> float`, `doku(a) -> float`, `algi(a, b) -> float`, `titreme(kareler) -> float`. Kareler uint8 RGB.

- [ ] **Step 1:** Test yaz: aynı görüntüde SSIM 1, algısal uzaklık 0. Bulanık görüntünün dokusu daha düşük, algısal uzaklığı 0'dan büyük. Sabit klipte titreme 0. Piksel kaydırılan klipte titreme, aynı klibe her karede bağımsız gürültü eklenmiş halinden düşük.
- [ ] **Step 2:** Testin başarısız olduğunu gör.
- [ ] **Step 3:** Yaz. `doku`: gri görüntü eksi sigma 2 Gauss, standart sapma. `titreme`: DIS akışıyla hizalanmış ardışık yüksek frekans farkı bölü yüksek frekans ortalaması; gri fark ortalaması 18'i geçen çift kesme sayılır. `algi`: VGG16 `relu2_2` ve `relu3_3` özelliklerinin kanal normlu ortalama kare farkı.
- [ ] **Step 4:** Testler geçer. Commit: `Add quality and flicker metrics`.

### Görev 4: Veri kümesi ve kayıplar (Claude)

**Files:** Create `hizli/dataset.py`, `hizli/losses.py`, `hizli/tests/test_train.py`

**Interfaces:** Consumes Görev 2 klip düzeni. Produces `Parcalar(kok, tohum).yigin(n) -> (lr, hr)`; `VGGKaybi(yol)(a, b) -> Tensor`

- [ ] **Step 1:** Test yaz: `yigin(8)` şekilleri `(8,3,64,64)` ve `(8,3,192,192)`. Konumu kodlayan yapay klipte LR ve HR aynı bölgeyi gösterir, çevirmeden sonra da. Her video eşit olasılıkla seçilir (4.000 çekimde en fazla %20 göreli sapma). VGG kaybı aynı girdide 0'dır, gradyanı girdiye ulaşır, VGG ağırlıklarına ulaşmaz.
- [ ] **Step 2:** Testin başarısız olduğunu gör, yaz, testleri geçir.
- [ ] **Step 3:** Commit: `Add patch sampling and perceptual loss`.

### Görev 5: Eğitim (Claude)

**Files:** Create `hizli/train.py`; Modify `hizli/tests/test_train.py`

**Interfaces:** Produces `python -m hizli.train --asama {l1,l1devam,vgg} --adim N --cikti YOL [--basla YOL]`. Kayıt: `{model, opt, adim, asama}`

- [ ] **Step 1:** Test yaz: yapay veride 30 adım sonra kayıp düşer. 10 + 10 adım sürdürme `adim == 20` verir. NaN kayıpta eğitim hata ile durur, son sağlam kayıt kalır.
- [ ] **Step 2:** Yaz: Adam, öğrenme hızı 0,0002, yığın 8, FP32. Her 500 adımda geçici dosyaya yazıp yeniden adlandırarak kayıt. Commit: `Add resumable training`.
- [ ] **Step 3:** GPU boşken `l1` ve `vgg` için 200'er adım çalıştır. Adım süresi ve bellekten toplam süreyi hesapla, kullanıcıya bildir.
- [ ] **Step 4:** 8.000 adım `l1`. Sonra aynı kayıttan 4.000 adım `l1devam` ve 4.000 adım `vgg` (1,0 L1 + 0,05 VGG).

### Görev 6: Çıkarım (Claude)

**Files:** Create `hizli/infer.py`, `hizli/tests/test_infer.py`

**Interfaces:** Produces `python -m hizli.infer girdi.mp4 cikti.mp4 --model YOL`

- [ ] **Step 1:** Test yaz: FFmpeg ile üretilen 10 karelik dikey, yatay ve sessiz klipler çalışır. Kare sayısı ve hızı korunur, kısa kenar 1080 olur, varsa ses kopyalanır. 480p girdi de 1080 kısa kenar verir. Var olan çıktının üstüne yazılmaz.
- [ ] **Step 2:** Yaz: ham kareler FFmpeg borusuyla okunur ve yazılır, okuma/model/yazma ayrı iş parçacıklarında. Testleri geçir. Commit: `Add video inference`.

### Görev 7: Karşılaştırma ve karar (Codex)

**Files:** Create `hizli/benchmark.py`, `hizli/compare.py`

- [ ] **Step 1:** `benchmark.py`: boş GPU'da 100 kare, model ve uçtan uca ms/kare. Hedef en fazla 60 ve 100.
- [ ] **Step 2:** `compare.py`: doğrulama videolarında bikübik, `l1devam`, `vgg` için dört ölçüm, CSV ve yan yana görüntü.
- [ ] **Step 3:** Karar: `vgg`, `l1devam` sürümünü algısal uzaklıkta ve gözle geçerse ve titreme/doku oranı orijinalin 1,5 katını aşmazsa pilot başarılıdır. Geçemezse uzun eğitim yok, GAN kolu kullanıcıya sorulur.
- [ ] **Step 4:** Karardan sonra bir kez: 360p İsviçre klibinde bikübik, `vgg`, x4plus ve orijinal. Claude ölçümü tekrarlar. Commit: `Add pilot comparison`.
