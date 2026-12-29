# Detay 4

Detay 3'ün 835.358 parametresi sabittir. Dört artık bloklu yeni dal
344.466 parametre ekler. Hareketle hizalanmış özelliklerden ve giriş
karesinden iki ölçekte parlaklık düzeltmesi hesaplanır. Düzeltme
önceki karelerin hafızasına aktarılmaz. Metin veya yüz tanıma sonucu
görüntünün üzerine yazılmaz. Küçük yazılar hâlâ yanlış okunabilir.

## Eğitim düzeni

Her grupta ikişer yüz, işaret ve çevre dizisi bulunur. Her dizi dört
ardışık kare içerir. İlk üç kare zamansal durumu oluşturur. Son karede
piksel ve yüksek frekans hatası ölçülür. Her 100 adımda, sabit 84 doğrulama
dizisinin üç gruptaki göreli hatalarının ortalaması hesaplanır.
En düşük ortalamanın ağırlıkları saklanır.

* 168 yakın plan dizi yedi konuşma videosundan, 48 doğrulama dizisi iki ayrı videodan alınır.
* 104 hareketli yazı ve işaret dizisi eğitimde, 16 ayrı dizi doğrulamada kullanılır.
* 750 çevre klibinin kaynakları [önceki sürümün listesinde](detail.md) bulunur.
* [Noto Sans](https://github.com/google/fonts/tree/main/ofl/notosans), The Noto Project Authors, [SIL OFL 1.1](https://github.com/google/fonts/blob/main/ofl/notosans/OFL.txt). Font depoya dahil edilmez.
* [Detay 3](detail3.md) portrelerle eğitilmiş başlangıç ağırlıklarını sağlar.

## Yerelde yeniden üretme

Pillow veri hazırlama ve kod testi için, Tesseract (eng) yalnız kod testi için gerekir.
Aşağıdaki kaynaklar sayfa numarasıyla adlandırılmış WebM dosyaları olarak
`veri/v4/raw` içinde ve Noto Sans düzenli değişken fontu `veri/v4/NotoSans.ttf`
yolunda olmalıdır. Eğitim için önceki sürümün çevre klipleri de gerekir.

```sh
python -m hizli.prepare_motion veri/v4/raw veri/v4
python -m hizli.prepare_signs veri/v4/NotoSans.ttf veri/v4
python -m hizli.train_motion
python -m hizli.eval_codes veri/v4/NotoSans.ttf
```

## Hareketli yüz kaynakları

Wikitongues, [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/).
Yalnız görüntü kareleri kırpıldı, küçültüldü ve yeniden sıkıştırıldı.
Kaynak videolar ve sesleri bu depoya dahil edilmedi.

- 58795466 · Eğitim · [WIKITONGUES- Alexandra speaking Halländska Swedish.webm](<https://commons.wikimedia.org/wiki/File:WIKITONGUES-_Alexandra_speaking_Hall%C3%A4ndska_Swedish.webm>)
- 58555128 · Eğitim · [WIKITONGUES- Artur speaking Catalan.webm](<https://commons.wikimedia.org/wiki/File:WIKITONGUES-_Artur_speaking_Catalan.webm>)
- 58554844 · Doğrulama · [WIKITONGUES- Azariah speaking Spanish.webm](<https://commons.wikimedia.org/wiki/File:WIKITONGUES-_Azariah_speaking_Spanish.webm>)
- 124511555 · Eğitim · [WIKITONGUES- Bertha speaking Seminole Creole.webm](<https://commons.wikimedia.org/wiki/File:WIKITONGUES-_Bertha_speaking_Seminole_Creole.webm>)
- 57510685 · Eğitim · [WIKITONGUES- Candy speaking Malagasy.webm](<https://commons.wikimedia.org/wiki/File:WIKITONGUES-_Candy_speaking_Malagasy.webm>)
- 58797224 · Eğitim · [WIKITONGUES- Hans speaking Sranan.webm](<https://commons.wikimedia.org/wiki/File:WIKITONGUES-_Hans_speaking_Sranan.webm>)
- 58795467 · Doğrulama · [WIKITONGUES- Iain speaking Scottish Gaelic.webm](<https://commons.wikimedia.org/wiki/File:WIKITONGUES-_Iain_speaking_Scottish_Gaelic.webm>)
- 49683884 · Eğitim · [WIKITONGUES- Jaswant speaking Bazigar.webm](<https://commons.wikimedia.org/wiki/File:WIKITONGUES-_Jaswant_speaking_Bazigar.webm>)
- 58555625 · Eğitim · [WIKITONGUES- Jenni speaking Finnish.webm](<https://commons.wikimedia.org/wiki/File:WIKITONGUES-_Jenni_speaking_Finnish.webm>)

## Ölçüm

2.400 adımın sonunda 2.300. adım seçildi. Detay 3'e göre doğrulama
hatası yüzlerde %1,67, tabela grubunda %7,23 azaldı. Çevre grubunda
%0,06 arttı. Eğitim kaybı karakter doğruluğunu ölçmez.

Altı karakterli yapay kodları Tesseract ile okuma denemesinde, 204
tohumuyla 60 örnekte Detay 3 için 42 ve Detay 4 için 40 eksiksiz okuma
elde edildi. 5698 tohumuyla 180 ek örnekte iki model de 113 kodu eksiksiz
okuttu. Ek denemede aynı betikte örnek sayısı ve tohum değiştirildi.
Bu model küçük metinlerin doğru çözüldüğünü garanti etmez.
