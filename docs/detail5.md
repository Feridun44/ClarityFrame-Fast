# Detay 5

Detay 4’ün hareket ve görüntü katmanları sabittir. Yüz, çevre ve yazı için üç ayrı evrişimli ağ, her biri yalnız kendi grubundan örneklerle eğitilir. Bir bölgesel sınıflandırıcı her piksel için toplamı bire eşit üç ağırlık üretir. Gruplar kare parçası düzeyinde etiketlenmiştir. Bu ağırlıklar nesne sınırlarının kesin tespiti anlamına gelmez. Çıktı yeniden hareket belleğine beslenmez.

## Eğitim

Yedi hareketli yüz videosu ve 25 çevre videosu kullanılır. İki yüz videosu ve altı ayrı çevre videosu doğrulamaya ayrılır. Toplam 168 yüz, 952 çevre ve 236 hareketli yazı dizisi eğitim havuzundadır. Aynı videodan farklı kesitler ve sıkıştırma sürümleri bulunur. Bunlar ayrı kaynak videolar olarak sayılmaz. Test için kullanılan kullanıcı videosu eğitime girmez.

Yazı ve sembollere ek olarak hareketli video üzerine çizilmiş karakterler, rakamlar ve oklar kullanılır. Model yazıyı okuyup yeniden çizmez. Okunması zor karakterlerde yanlış sonuç verebilir.

Başlangıç modeli ve [önceki veri kaynakları](detail4.md), [çevre videoları](detail.md). Noto Sans, The Noto Project Authors, [SIL OFL 1.1](https://github.com/google/fonts/blob/main/ofl/notosans/OFL.txt). Ek 4K kaynaklar aşağıdadır. Görüntüler kırpılmış ve farklı boyutlarda sıkıştırılmıştır. Ses kullanılmamıştır.

- Eğitim · [Enten treiben in der Saale, Hof (Saale) 20221012 C0543 OHNE TON.webm](<https://upload.wikimedia.org/wikipedia/commons/1/1d/Enten_treiben_in_der_Saale%2C_Hof_%28Saale%29_20221012_C0543_OHNE_TON.webm>) · PantheraLeo1359531 · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
- Eğitim · [Cabaret Petit Paris in Hof im Winter 20221211 C0588.webm](<https://upload.wikimedia.org/wikipedia/commons/8/87/Cabaret_Petit_Paris_in_Hof_im_Winter_20221211_C0588.webm>) · PantheraLeo1359531 · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
- Eğitim · [Rapsfeld am Untreusee 20220510 C0268.webm](<https://upload.wikimedia.org/wikipedia/commons/6/6b/Rapsfeld_am_Untreusee_20220510_C0268.webm>) · PantheraLeo1359531 · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
- Eğitim · [Nature montage around Aberfeldy.webm](<https://upload.wikimedia.org/wikipedia/commons/4/49/Nature_montage_around_Aberfeldy.webm>) · Rose Abrams · [CC0](https://creativecommons.org/publicdomain/zero/1.0/)
- Doğrulama · [Samthar plateau, Darjeeling 01.webm](<https://upload.wikimedia.org/wikipedia/commons/7/77/Samthar_plateau%2C_Darjeeling_01.webm>) · Indrajit Das · [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/)
- Eğitim · [Naturschutzgebiet Kleiner Wagenberg lub 2025-04-14 mov01 Strenge.webm](<https://upload.wikimedia.org/wikipedia/commons/b/be/Naturschutzgebiet_Kleiner_Wagenberg_lub_2025-04-14_mov01_Strenge.webm>) · Lukas Beck · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
- Eğitim · [Naturschutzgebiet Spittergrund lub 2025-04-15 mov02 Spitterfall.webm](<https://upload.wikimedia.org/wikipedia/commons/9/9e/Naturschutzgebiet_Spittergrund_lub_2025-04-15_mov02_Spitterfall.webm>) · Lukas Beck · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
- Eğitim · [Naturschutzgebiet Spittergrund lub 2025-04-15 mov01 Spitterfall.webm](<https://upload.wikimedia.org/wikipedia/commons/0/07/Naturschutzgebiet_Spittergrund_lub_2025-04-15_mov01_Spitterfall.webm>) · Lukas Beck · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
- Eğitim · [Naturschutzgebiet Billudden lub 2025-07-14 mov02.webm](<https://upload.wikimedia.org/wikipedia/commons/a/aa/Naturschutzgebiet_Billudden_lub_2025-07-14_mov02.webm>) · Lukas Beck · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
- Doğrulama · [Naturschutzgebiet Riedensee lub 2025-02-14 mov01.webm](<https://upload.wikimedia.org/wikipedia/commons/3/36/Naturschutzgebiet_Riedensee_lub_2025-02-14_mov01.webm>) · Lukas Beck · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
- Eğitim · [Naturschutzgebiet Kleiner Wagenberg lub 2025-04-14 mov02 Strenge.webm](<https://upload.wikimedia.org/wikipedia/commons/4/4a/Naturschutzgebiet_Kleiner_Wagenberg_lub_2025-04-14_mov02_Strenge.webm>) · Lukas Beck · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

## Yerel komutlar

Detay 4 ham dosyaları, klip havuzları ve ek 4K klipleri gerektirir. İlk üç komut geçici eğitim çiftlerini üretir. Kod testi için Tesseract ve Pillow gerekir.

```sh
python -m hizli.prepare_motion veri/v4/raw veri/v5
python -m hizli.prepare_signs veri/v4/NotoSans.ttf veri/v5
python -m hizli.prepare_letters veri/v4/NotoSans.ttf veri/v5
python -m hizli.train_experts
python -c "from hizli.eval_codes import evaluate; evaluate('veri/v4/NotoSans.ttf', (4,5), 204, 60); evaluate('veri/v4/NotoSans.ttf', (4,5), 5698, 180)"
```

## Ölçümler

Yeni modelin 1.464.006 parametresinin 284.182 tanesi eğitildi. Her adımda
her alan için iki ayrı dört karelik dizi kullanıldı. 2.600 adım sonunda,
100 adım aralıklı ölçümlerde en iyi ortalama göreli hata son adımda alındı.

Doğrulama videolarından farklı bir rastgele seçimle alınan 300 parçada
Detay 4'e göre yüz hatası %1,35 ve yazı hatası %3,92 azaldı. Çevre hatası
%0,16 arttı. Bunlar görüntü hatalarıdır. Okuma testinde 240 koddan Detay 4
153, Detay 5 ise 154 kodu eksiksiz okuttu. Toplam karakter düzenleme mesafesi
205'ten 210'a çıktı. Yazı doğruluğunda tutarlı bir artış gözlenmedi.
