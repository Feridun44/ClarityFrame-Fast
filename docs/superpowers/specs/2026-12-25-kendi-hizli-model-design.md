# Kendi hızlı video büyütme modelimiz

Durum: tasarım. Kod yazılmadı, model eğitilmedi.

## Amaç

Kullanıcı, x4plus gibi hazır motorlar yerine kendisine ait ve daha hızlı çalışan bir model istiyor. V20 çıktısı girdiden zor ayırt ediliyor. Yeni model 360p videoyu 1080p'ye büyütürken gözle görülür doku eklemeli.

## Ölçülen durum (2026-12-25, Apple M2, 16 GB)

- 144p İsviçre klibi, parlaklık SSIM: düz büyütme 0,529, V20 0,548.
- Doku ölçüsü: 1080p gri görüntüden sigma 2 Gauss çıkarılır, kalanın standart sapması alınır. Üç karede V20 1,7–3,6, x4plus 3,2–6,8, orijinal 14,6–16,1.
- 360p İsviçre klibi, tek kare, aynı doku ölçüsü: girdi 6,66, x4plus 11,71, orijinal 11,34.
- x4plus: 360p karede yaklaşık 7,5 sn.
- Eğitimsiz SRVGG tipi ağ, 360x640 girdi, 3 kat, MPS float16: 64 kanal x 16 katman (609 bin parametre) 184 ms, 32 x 8 (83 bin) 40 ms. Ölçüm sırasında GPU x4plus ile paylaşılıyordu. Video okuma ve yazma dahil değil.

V20 neden zayıf: `nature20.py` tek videonun 321 karesiyle ve yalnızca Charbonnier + gradyan kaybıyla eğitildi. Bu kayıp belirsiz dokuda ortalamaya, yani pürüzsüz sonuca götürür. `landscape20.py` ayrıca düzeltmeyi yerel kontrasta göre sınırlar: düz bölgede 3, en fazla 36 seviye. 4 kat çıktı sonra 1080p'ye bir kez daha büyütülür. Bu etkenlerin payı ayrı ayrı ölçülmedi.

## Yaklaşımlar

1. **Sıfırdan kendi ağımız (seçilen).** Ağırlıklar tamamen bize ait. En çok veri ve eğitim isteyen yol.
2. x4plus'ı öğretmen yapmak. Öğrenmesi daha kolay, ama uydurma dokuları da kopyalar.
3. `realesr-general-x4v3` modelini uyarlamak. En çabuk yol, ama temel başkasının.

## Tasarım

- **Ağ:** 3 kanallı girdi, SRVGG tipi gövde, sonda PixelShuffle(3). Çıktı, bikübik büyütülmüş girdiye eklenen farktır. Pilot 32 x 8 ile başlar. 64 x 16, yalnızca küçük ağın yetmediği ölçülürse denenir.
- **Girdi/çıktı:** 360p → 1080p, dikey ve yatay. Başka boyutlar önce 360p'ye yakın ölçeğe getirilir.
- **Kayıp:** önce L1, sonra L1 + VGG algı kaybı, gerekirse düşük ağırlıklı GAN. VGG ve ayırt edici yalnızca eğitimde kullanılır. torchvision VGG16 ağırlıklarının lisansı net değil, ticari kullanımdan önce netleşmeli.
- **Titreme:** ilk sürüm kareleri tek tek işler. Hareketle hizalanmış ardışık karelerin farkı ölçülür. Orijinalden belirgin kötüyse eğitime zamansal tutarlılık kaybı eklenir.
- **Veri:** ücretsiz lisanslı, yüksek kaliteli doğa, şehir, insan ve hayvan videoları. Düşük kaliteli eş, küçültme + bulanıklık + gürültü + düşük bitrate H.264 ile üretilir. Sıkıştırma tek kareye değil video parçasına uygulanır. Temiz, hafif ve ağır bozulmuş örnekler karıştırılır. İndirmeden önce liste, lisans ve boyut kullanıcıya onaylatılır. Diskte yaklaşık 20 GB boş yer var.
- **Ayrım:** eğitim ve doğrulama videoya göre ayrılır, kareye göre değil.

## Kabul ölçütü

360p İsviçre çifti eğitime ve ayar seçimine hiç girmez, yalnızca son testtir. Ayar seçimi ayrı doğrulama videolarıyla yapılır. Karşılaştırılanlar: düz büyütme, V20 tipi kayıpla eğitilmiş aynı ağ, x4plus, orijinal. V20'nin kendisi yalnızca 144x256 girdi kabul ettiği için bu testte doğrudan çalışmaz.

Bakılanlar: SSIM, algısal uzaklık, doku miktarı, titreme/doku oranı, uçtan uca hız ve yan yana görüntü. Doku miktarı tek başına başarı sayılmaz, çünkü gürültü de onu artırır.

**Önce küçük deneme:** birkaç videoyla kısa eğitim. Aynı ağın yalnızca L1 sürümünü algısal uzaklıkta ve gözle geçemezse uzun eğitime başlanmaz.

### Pilot ayarları (Codex önerisi, başlangıç değerleri)

- 64x64 girdi parçası, 192x192 hedef, yığın 8, Adam, öğrenme hızı 0,0002, FP32.
- 16 eğitim + 4 doğrulama videosu, 4.000–6.000 kare.
- 8.000 adım L1. Sonra iki kol, 4.000'er adım: yalnızca L1 ve L1 + 0,05 VGG. Gerekirse 2.000 adım 0,001 GAN.
- Bozma: %25 temiz, %55 hafif (CRF 18–27), %20 ağır (CRF 28–35). Bulanıklık sigma 0–1,5, gürültü 0–4/255.
- Her aşamadan önce 200 adımlık süre ve bellek ölçümü.
- Hız hedefi, boş GPU'da 100 kare üzerinden: model en fazla 60 ms, uçtan uca en fazla 100 ms/kare.

## Hedef dışı

- 144p'den gerçek 1080p. Bilgi kaynakta yok.
- Referans videodan doku kopyalamak (`texture20.py`).
- Ücretli API veya bulut GPU.
- Arayüze bağlama. Model kabul ölçütünü geçince ayrı iş olur.

## Codex ile iş bölümü

- Claude: `model.py`, `dataset.py`, `losses.py`, `train.py`, `infer.py` ve testleri, eğitimin yürütülmesi.
- Codex: `degrade.py`, `prepare_clips.py`, `metrics.py`, `temporal_metrics.py`, `benchmark.py`, `compare.py` ve testleri, bağımsız inceleme. Bir dosyayı aynı anda tek taraf yazar.
- Kodu yazan taraf kendi işini onaylamaz, diğeri ölçümü tekrarlar.
