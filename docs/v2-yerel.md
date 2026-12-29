# V2 · Yerel hareket deneyi

Çalışan sürüm korunuyor. Ayrı deney dalı, 12 karelik 128×128 girdiler ve 384×384 hedefler için çevrimdışı çalışıyor. Tam video dışa aktarımına bağlanmadı. Karşılaştırma temeli 71f238d sürümünün iki yönlü pozlama adayı.

## Eğitim

V01–04, V08–14 ve V16 ham videolarında üçüncü saniyeden itibaren 24 kare içinden en hareketli 12 karelik bölge seçildi. Ortalama akış büyüklüğü seçim için kullanıldı. 144 görüntüde yüksek çözünürlüklü kırpımın alan ortalamasıyla küçültülen hali Maksimum Kalite'ye verildi. Model, orijinal kırpım ile bu çıktı arasındaki parlaklık farkını sekiz özellikten öğrendi. Bu hedefler gerçek kamera hareketi içeriyor. Kameradaki hareket bulanıklığının tamamen giderildiği bir referans yok.

Yerel sınıflandırıcı aynı 12 kaynağın yeni ve önceki kesitlerinden 23.040 adet 32×32 yama üzerinde 26 tur eğitildi. Hareketsiz sınıf ve dört uzunlukta 18 eksen kullanıldı. Eğitimde yön etiketleri yapay pozlamayla oluşturuldu. Sabit pozlama çekirdeği, birbirine zıt yönleri ayırt edemez. Kare sırasındaki hareket yönü ayrıca optik akışla hesaplanır.

Claude'un çok kareli modülündeki ileri ve geri akış tutarlılığı hesabı BGR girişine uyarlandı. Kamera hareketinden ayrılan bölgeler, örtülme güveni ve yön oyları düzeltmeyi belirliyor. Örtüşen bölgelerde sonuçlar yumuşak geçişle birleştiriliyor. Bu bir nesne sınıflandırıcısı değil. Kalabalık ve örtüşen nesnelerde ayrım garanti edilmez.

## Ölçümler

Her grupta aynı altı kaynak V05, V06, V15, V20, V25, V30. Önceki iki grupta kareler önceki turla aynı. Gerçek hareket grubu bu kaynakların yeni kesitlerinden oluşuyor. Ortalamalar kesit başına eşit ağırlıklı.

| Grup | Önceki SSIM | Yeni SSIM | Önceki PSNR | Yeni PSNR | Doku hatası önce / sonra |
|---|---:|---:|---:|---:|---:|
| Gerçek hareket | 0,77547 | 0,79747 | 26,03 | 26,72 | 5,864 / 5,458 |
| Önceki yapay pozlama | 0,62938 | 0,62938 | 23,62 | 23,62 | 7,957 / 7,957 |
| Önceki normal | 0,77414 | 0,77205 | 25,19 | 25,14 | 7,109 / 7,132 |

Gerçek harekette SSIM V05 ve V15'te belirgin, V25'te küçük artış gösterdi. V06 geriledi. V20 ve V30 aynı kaldı. V15'te hedefin kendisi bulanık. Hedefe benzerliğin artışı her sahnenin netleştiğini göstermiyor. Gerçek harekette titreme ölçülebilen dört kesitte 0,24376 → 0,24514 oldu. V05 ve V15'te geçerli çift bulunmadığından bu ortalamaya alınmadı.

İlk denemede normal grup SSIM 0,75313'e düştü. Bu sonuca bakarak komşu yön desteği ve hareket eşiği eklendi. Bu nedenle bu gruplar geliştirme verisi. Ayarlar dondurulduktan sonra eklenen V19 sürüş kesitinde SSIM 0,81288 → 0,81625 oldu. Tek kesit genelleme için yetersiz.

V17 ve V18'de sağ yarıya altı yönde bilinen hareket uygulandı. Sınırı kesmeyen yamalarda bir pikselden az vektör hatası oranı %89,25 → %85,55. Temiz yarıda yanlış etkinleşme %13,49 → %4,33. Bu oranlar sınıflandırıcıya ait, gerçek nesne yakalama oranı değil.

## Tekrar

Önceki deney önbelleği, veri klasörü ve yerel sanal ortam gerekir. Her çalıştırma aynı isimli deney çıktılarını günceller.

```sh
python -m hizli.v2_real
python -m hizli.v2_direction
python -m hizli.v2_object
python -m hizli.v2_local_eval
python -m hizli.v2_holdout
python -m hizli.v2_region_check
for kind in real clean blur mixed; do python -m hizli.v2_motion_view . "$kind"; done
```

Görsel sırası soldan sağa önceki V2, yerel hareket, hedef. PNG'ler yedinci kareyi gösterir. İzleyicilerde eser sahipleri ve kaynak bağlantıları bulunur. V05 ve V15 CC0, V06, V19, V20 ve V25 CC BY 3.0, V30 CC BY 4.0. Kırpma, ölçekleme, restorasyon ve kontrollü gruplarda ek bulanıklık uygulandı. Sistem yazı tipi kullanıldı. Müzik eklenmedi.

## Hareketli bölge kontrolü

Gerçek kesitlerin üzerinde kare başına üç piksel sağa kayan bir daireye altı farklı vektörle ek pozlama uygulandı. Dairenin ortasında ortalama mutlak piksel hatası altı kesitin beşinde düştü. Ortalama 8,813 → 8,145 (%7,6 düşüş). Kenar geçişinin dışında 7,666 → 6,507 (%15,1 düşüş) görüldü ama arka plan yalnız üç kesitte iyileşti. V15'te dış bölge hatası 10,34 → 11,75 arttı. Bu kontrol hareketli bir maske kullanır, gerçek nesne sınırlarına ait etiket içermez. Tüm sonuçlara göre aday varsayılan yapılmadı.
