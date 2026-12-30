# Dengeli kalite · Maksimum Kalite'nin sadeleştirilmiş hali (deneysel)

Durum: `feat/dengeli-kalite` dalında. Uygulamanın varsayılan modu değişmedi.

```sh
python -m hizli.faithful girdi.mp4 cikti.mp4 --height 1080 [--fast]
```

## Neden

README protokolünde Maksimum Kalite SSIM'de bikübiğin altında kaldı (0,788 ve 0,795). Adımlar tek tek kapatıldı. 10 ayar klibi, sınav videoları yok:

| Kapatılan | SSIM farkı |
|---|---:|
| Model öncesi ve sonrası keskinleştirme | +0,0145 |
| AnimeVideo seçimi (hep Doğal) | +0,0081 |
| Zamansal onarım (`restore`) | +0,0041 |
| Gürültü temizliği | −0,0002 |
| Yerel ayrıntı aktarımı | −0,0007 |
| `lock_detail` | −0,0014 |
| Hepsi (yalın Doğal) | **+0,0264** |

Model seçici gerçek videolarda da AnimeVideo seçiyor. Puan farkı gerçek bir manzarada +0,31, çizim ağırlıklı bir videoda en çok +0,08 çıktı, yani ikisini ayırmıyor.

## Yeni sıra

Yalın Doğal model, V3 çok kareli aşaması, iki komşuyla dengeleme, en sonda tek bir ölçülü kontrast (0,45). `--fast` V3'ü atlar ve 0,30 kontrast kullanır. Girdiye hiç dokunulmaz.

Kontrast 23 ayar klibinde seçildi, sonra 8 klipte (`son`) ve dört sınav videosunda değiştirilmeden sınandı.

| | Ayar, 23 klip: SSIM / titreme / doku | `son`, 8 klip: SSIM / titreme / doku |
|---|---:|---:|
| Bikübik | 0,7412 / 0,350 / 0,51 | 0,7417 / 0,426 / 0,46 |
| Bugünkü mod | 0,7580 / 0,293 / 1,01 | 0,7611 / 0,339 / 1,00 |
| Hızlı | 0,7798 / 0,308 / 0,88 | 0,7901 / 0,362 / 0,83 |
| Tam | 0,7825 / 0,273 / 0,92 | 0,7968 / 0,308 / 0,86 |

`son` klipleri ayar klipleriyle aynı altı kaynak videodandır, farklı anlardır. Aşağıdaki dört videonun ayarda hiç payı yoktur.

## Dört sınav videosu, README protokolü

| SSIM | Bikübik | Bugünkü mod | Hızlı | Tam | Yalın Doğal |
|---|---:|---:|---:|---:|---:|
| Galata | 0,680 | 0,679 | 0,701 | 0,697 | 0,708 |
| İnsanlar | 0,831 | 0,825 | 0,842 | 0,836 | 0,849 |
| Ortaköy | 0,835 | 0,827 | 0,841 | 0,837 | 0,848 |
| İsviçre | 0,836 | 0,822 | 0,839 | 0,835 | 0,847 |
| **Ortalama** | 0,795 | 0,788 | **0,806** | 0,801 | 0,813 |
| İnce ayrıntı, orijinale oranı | %64 | %109 | %100 | %106 | %82 |
| Titreme | 0,198 | 0,175 | 0,188 | 0,175 | 0,182 |
| Süre, kare başına | | 0,37 sn | 0,45 sn | 1,00 sn | |

## Sınırlar

- Gözle fark küçüktür. Kenarlardaki aşırı sertlik azalır, ama yüzler, uzak yazılar ve kumaş her sürümde orijinalden belirgin yumuşak ve yer yer bozuktur.
- Yalın Doğal SSIM'de hâlâ en yüksektir, çünkü daha yumuşaktır.
- Hızlı sürümün titremesi bugünkü moddan yüksektir (0,188 ve 0,175).
- Tam sürüm İsviçre'de bikübiğin 0,0015 altındadır ve 2,7 kat yavaştır.
- Çizgi film ve animasyonda ölçülmedi. Bugünkü mod orada AnimeVideo kullanabiliyordu, bu yol yenide yok.
