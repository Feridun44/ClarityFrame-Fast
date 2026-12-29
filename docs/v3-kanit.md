# ClarityFrame V3 · Kanıta dayalı çok kareli aşama (deneysel)

Durum: `feat/v3-kanit` dalında. Uygulamanın varsayılan akışı değişmedi. Yeni model eğitilmedi, yeni ağırlık yok. Taban `1a42be8`. Donanım MacBook Air M2, 16 GB.

## Denetim (Faz 1)

| Grup | Özellikler |
|---|---|
| Üretimde | Tek düğmeli Maksimum Kalite, Doğal ve Keskin modelleri, yerel ayrıntı aktarımı, sahne kesmesi |
| Deneysel çalışıyor | V2 bölgesel birleştirme, geri projeksiyon, zamansal filtre, iki yönlü pozlama, koruma maskesi, DSTNet+ ince ayarı |
| Denendi, başarısız | Üretken doku (Faz 8), öğrenilen birleştirme (Faz 6), düzeltmeyi önceki kareyle yumuşatma, bölge başına en iyi 1, 3 veya 5 kare, tekrar cezası |
| Yok | Uzun süreli bellek ölçümü, yerel VLM, nesneye duyarlı işleme, otomatik kalite kontrolü |

Daha önce bildirilen `Xbyak_aarch64::Error` bu ortamda yeniden oluşmadı. PyTorch 2.16.0 arm64 yüklendi ve evrişim çalıştı. Nedeni doğrulanmadı, eğitim ortamı değiştirilmedi.

## Alt piksel çeşitliliği (Faz 2)

Eski ölçü `|f - round(f)|` ortalamasıdır. Karelerin birbirini tamamlayıp tamamlamadığını göremez. A = 4 kez (0,4, 0) ve B = dört farklı yön için ikisi de 0,3999 çeşitlilik ve 1,0 güven veriyordu. Bilinen kaymayla geri çatma kazancı ise A için 0,80 dB, B için 2,17 dB.

`hizli/v3_phase.py` kare kümesinin tamamına bakar. Ölçek s için s*s frekans tek düşük frekansa katlanır. Kareler bunları ancak fazları farklıysa ayırır. Doğal görüntünün 1/f² güç dağılımı ve pikselin alan ortalaması hesaba katılır. Merkez kare her zaman kümededir, ölçü iki boyutlu ve periyodiktir. Üç ayrı sonuç verir: `diversity` (yalnız geometri, tekrar bir şey katmaz), `alignment` (ortalama güven), `recoverable` (güven, hizalama belirsizliği ve gürültü azalması dahil).

Ölçülen kazançla sıra uyumu (Spearman). Son sütun Codex'in ayrı kodla ürettiği, ayar seçiminde kullanılmayan 24 kayıttır (tam ızgara hariç).

| Ölçü | Sıkıştırmasız, 24 küme | CRF 23, 24 küme | Bağımsız sınav |
|---|---:|---:|---:|
| Eski | 0,81 | 0,57 | 0,04 |
| Ortalama dairesel uzaklık | 0,64 | 0,07 | |
| Izgara doluluğu | 0,61 | 0,40 | |
| Faz entropisi | 0,52 | 0,18 | |
| Etkin örnek sayısı, tekrar cezalı | 0,52 | 0,12 | |
| Dairesel yayılım | 0,81 | 0,32 | |
| Kare sayısı | 0,42 | 0,83 | 0,66 |
| Yeni, frekanslar eşit ağırlıkta | 0,55 | 0,59 | |
| **Yeni, snr = 1** | **0,88** | **0,81** | **0,93** |

`snr = 1` ilk iki sütuna bakarak seçildi. Bağımsız sınavda 1 ile 100 arası bütün değerler 0,93 ile 0,94 verdi.

**Görüntü kalitesine etkisi yok denecek kadar az.** Aynı 18 kesitte yalnız ölçüyü değiştirmek SSIM'i en çok 0,001 oynattı. Gerçek kesitlerde 0,8184 → 0,8175. Hata düzeltildi ama kalite sorununun nedeni bu değildi. Codex'in 0,35 tekrar cezası da 12 kesitte 0,000002 altında fark verdi ve eklenmedi.

## Hizalama (Faz 3)

Altı CC videosu, her birinde dört hareket. Kamera ötelemesi, dönme ve yakınlaşma var. Ortadaki daire kendi hareketini yapıyor. Hata düşük çözünürlük pikselidir.

| Yöntem | Bölge | Sıkıştırmasız | CRF 18 | CRF 23 | CRF 28 | CRF 33 |
|---|---|---:|---:|---:|---:|---:|
| LK ve RANSAC | Zemin | 0,023 | 0,027 | 0,055 | 0,107 | 0,210 |
| DIS orta | Zemin | 0,067 | 0,094 | 0,128 | 0,209 | 0,324 |
| V2 birleşimi | Zemin | 0,025 | 0,031 | 0,073 | 0,134 | 0,236 |
| **V3 melez** | Zemin | 0,023 | 0,029 | 0,067 | 0,138 | 0,277 |
| LK ve RANSAC | Nesne | 2,152 | 2,150 | 2,138 | 2,127 | 2,139 |
| DIS orta | Nesne | 0,182 | 0,220 | 0,258 | 0,430 | 0,768 |
| V2 birleşimi | Nesne | 0,849 | 0,880 | 0,892 | 0,956 | 1,191 |
| **V3 melez** | Nesne | 0,079 | 0,186 | 0,240 | 0,446 | 0,795 |

- V2 birleşimi hızlı DIS ayarı yüzünden bağımsız hareket eden nesneyi kaçırıyordu.
- ECC, sahnede hareketli nesne varken zeminde 0,153 piksele çıktı (LK 0,023). Hareketsiz sahnedeki eski sıralama burada geçerli değil. V3 ECC kullanmıyor.
- Kameradan ayrılma kararı sabit 0,65 piksel eşiğine değil, o karenin gürültüsüne göre yerel uyum farkına bağlı. İnceltilmiş akışla karar vermek sıkıştırma gürültüsüne uyduğu için karar ham akışla veriliyor.
- 0,1 piksel hedefi zeminde CRF 23'e kadar, nesnede yalnız sıkıştırmasız girdide tutuyor. CRF 28 ve 33'te V3 zemini V2'den biraz kötü.
- Güven haritası 0,5 pikselden kötü bölgelere hâlâ 0,9 civarı güven veriyor. Açık sorun.

Daha az kare seçmek yine kazandırmadı. İlk üç yerine bütün güvenilir kareler gerçek kesitlerde SSIM'i 0,8204 → 0,8230, normal kesitlerde 0,7794 → 0,7808 yaptı.

## Titreşimin kaynakları (Faz 4)

| Değişen tek parça | Gerçek kesitler | Normal kesitler |
|---|---:|---:|
| Bugünkü çıktı | 0,2438 | 0,2891 |
| Geri projeksiyon eklenince | 0,2565 (+%5) | 0,3074 (+%6) |
| Hizalama düzelince | 0,2551 | 0,3057 |
| Kare seçimi kalkınca | 0,2561 | 0,3041 |
| Zamansal filtre eklenince | 0,2091 (−%14) | 0,2640 (−%9) |

Artışın kaynağı geri projeksiyonun kendisi. Hizalama hatası ve kare seçiminin değişmesi yaklaşık %1 oynatıyor. Zamansal filtre önceki çıktının ince bandını hareket boyunca taşır ve büyük farkları bırakır. Daha önce başarısız olan yöntem yalnız düzeltmeyi yumuşatıyordu.

## Sonuç

Ayar seçilmemiş anlarda 19 örnek, her biri 10 kare, girdi 240 × 240. Çiftler sitelerin 360p ve HD sürümleridir. Kaynak videoların bir bölümü daha önceki geliştirmelerde kullanıldı.

| Girdi | Sürüm | SSIM | Ayrıntı korelasyonu | Doku oranı | Titreşim |
|---|---|---:|---:|---:|---:|
| 7 gerçek çift | Bugünkü | 0,7734 | 0,6468 | 1,21 | 0,223 |
| | Bugünkü, eş dokuda | 0,7781 | 0,6479 | 1,14 | 0,223 |
| | Eski V2, F | 0,7785 | 0,6501 | 1,17 | 0,233 |
| | **V3** | **0,7828** | **0,6549** | 1,14 | **0,209** |
| 6 CC, CRF 18 | Bugünkü | 0,7576 | 0,6341 | 0,95 | 0,353 |
| | Bugünkü, eş dokuda | 0,7622 | 0,6347 | 0,85 | 0,345 |
| | Eski V2, F | 0,7712 | 0,6427 | 0,89 | 0,368 |
| | **V3** | **0,7779** | **0,6534** | 0,85 | **0,315** |
| 6 CC, CRF 26 | Bugünkü | 0,6911 | 0,5511 | 0,87 | 0,313 |
| | Bugünkü, eş dokuda | 0,6949 | 0,5523 | 0,77 | 0,304 |
| | Eski V2, F | 0,6975 | 0,5551 | 0,81 | 0,332 |
| | **V3** | **0,7008** | **0,5614** | 0,77 | **0,282** |

SSIM 19 örneğin 18'inde arttı, duran bir sahnede aynı kaldı. Titreşim 19 örneğin 19'unda azaldı. Bu tablo ölçek 3'te, bulanıklık kapısı ve hız düzenlemelerinden önce ölçüldü. Girdilerin hiçbirinde kapı devreye girmiyor.

Modülün son hali, 12 karelik geliştirme kesitleri (her grupta 6):

| Grup | SSIM önce / sonra | Doku hatası | Titreşim |
|---|---:|---:|---:|
| Gerçek hareket | 0,8082 / 0,8234 | −%7,0 | −%15,1 |
| Normal | 0,7741 / 0,7797 | −%3,4 | −%9,2 |
| Yapay sürekli bulanık | 0,5733 / 0,5718 | +%0,1 | −%10,4 |

Gözlem modelinde pozlama bulanıklığı yok, bu yüzden bulanık karede düzeltme zarar veriyor (kapısız SSIM 0,5661). `sharp_enough` bunu en ince iki bandın oranından anlar. Eşik 12 ayrı eğitim kaynağından alındı. Sınavda 12 net kesitte yanlış alarm yok, 6 bulanık kesitin 4'ünde tamamen, 2'sinde kısmen kapandı.

### Hedefler

| Hedef | Durum |
|---|---|
| Doku hatası −%5 | Gerçek kesitlerde sağlandı, normalde sağlanmadı (−%3,4) |
| Titreşim −%10 | Gerçek ve bulanıkta sağlandı, normalde −%9,2. 7 gerçek çiftte −%6 |
| Sürekli bulanıkta SSIM +0,015 | Sağlanmadı (−0,0015) |
| Normal SSIM kaybı en çok 0,002 | Sağlandı, ortalama artış var |
| Güvenilir bölgede 0,1 piksel | Kısmen, yukarıdaki tabloya bakın |
| Hayalet iz yok | Yapay hareketli daire testinde sağlandı, uzun videoda ölçülmedi |

Gözle bakınca tek karedeki fark küçük. Kenar haleleri ve sahte kıvrımlı doku azalıyor, görüntü biraz yumuşuyor. Girdide silinmiş taş örgüsü veya yüz ayrıntısı geri gelmiyor. Kullanılan bilgi yalnız kaynak karelerden geliyor, üretilen ayrıntı yok.

360 × 640 girdide ek süre kare başına 0,52 saniye. 4 saniyelik gerçek videonun 1080p dışa aktarımı uçtan uca çalıştı.

## Bilinen sınırlar

- 1080p girdi, 5 saniyeden uzun video, değişken kare hızı, Windows ve Linux ölçülmedi.
- MS-SSIM ve LPIPS hesaplanmadı. LPIPS bu ortamda kurulu değil.
- Zamansal filtre önceki çıktıya bağlı. Önizleme kısa pencereyle çalıştığı için dışa aktarımdan küçük fark gösterebilir.

## Kullanım

```sh
python -m hizli.v3 kaynak.mp4 hedef.mp4 --height 1080
python -m unittest hizli.tests.test_v3 hizli.tests.test_v3_align hizli.tests.test_v3_phase
```

## Kaynaklar

Kod bu çalışmaların kodunu içermez. Sonuçları bizim sonuçlarımız değildir.

- [Statistical performance analysis of super-resolution](https://users.soe.ucsc.edu/%7emilanfar/publications/journal/SRPerformanceFinal.pdf): hizalama ve geri çatma hatasını birlikte sınırlar. Faz ölçüsündeki kestirim hatası yaklaşımının dayanağı.
- [Image registration and super resolution from first principles](https://arxiv.org/abs/1809.05583): ikili hizalama kuramsal sınıra ulaşamaz, bütün karelerin birlikte hizalanması önerilir. Sonraki aday.
- [CIAF](https://arxiv.org/abs/2210.08229) ve [Compression-Aware VSR](https://openaccess.thecvf.com/content/CVPR2023/papers/Wang_Compression-Aware_Video_Super-Resolution_CVPR_2023_paper.pdf): sıkıştırma bilgisini hizalama ve onarımda kullanır. CRF 28 ve üstü için aday.
- [VideoGigaGAN](https://arxiv.org/abs/2404.12388): üretken ayrıntı ile zamansal tutarlılık arasındaki çelişkiyi anlatır. Faz 8'de gördüğümüz titreşimle aynı yönde.
- [SPEINet](https://arxiv.org/abs/2501.12246): net kareleri klasik netlik ölçüleriyle bulup komşu bulanık karelere kılavuz yapar. Bulanık kesitler için sonraki aday.

Ölçüm videoları CC0 ve CC BY lisanslıdır. Gerçek çiftler yalnız yerelde ölçüldü.
