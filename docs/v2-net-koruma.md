# V2 · Net bölgeleri koruma deneyi

**Karar** — Ayrı deney dalında tutuldu. Gerçek görüntülerde netliği garanti eden bir sınıflandırıcı yok. Açık kalan risk, doğal hareket bulanıklığının yanlış yorumlanması ve bazı yararlı düzeltmelerin engellenmesi. Uygulama, Doğal, Keskin ve varsayılan Maksimum Kalite değişmedi.

## Yöntem ve kaynaklar

V01–04, V07–14, V16, V21–24, V26–29 ve V31. 22 gerçek videonun 12'şer karesi ve kare başına altı dönüşüm ile toplam 1.584 eğitim örneği. 16 tur CPU eğitimi. Etiketler hareketli kameralardan elde edilen görüntülere kontrollü pozlama eklenerek üretildi. Doğal bulanıklığın piksel düzeyinde elle etiketlenmiş doğrusu yok. Kaynak ve lisans bilgileri sources.json içinde. Eğitim ve gösterim videoları CC0 veya CC BY 3.0/4.0. Gösterim sayfalarında eser sahipleri ve bağlantılar bulunur. Kırpma, ölçekleme, yapay pozlama ve restorasyon uygulandı. Sistem yazı tipi kullanıldı. Müzik eklenmedi.

Küçük evrişimli ağ yerel bulanıklık olasılığını hesaplıyor. V2'nin yön oyları ile desteklenmeyen alanlar korunuyor. Geniş düzeltmelerde tüm kısa kesitte yön tutarlılığı aranıyor. Yön kararsız ve görüntü genelinde bulanıklık olasılığı yüksekse, adayın tekrar küçültüldüğünde girdiye uyumu da ölçülüyor. Son aşama Maksimum Kalite ile V2 arasında piksel bazında seçim yapıyor. Maske dışında Maksimum Kalite ile aynı piksel değerleri korunuyor. Bu doğrulama yeniden video kodlamasından önce geçerli.

## Aynı kesitlerde SSIM

Her satır V05, V06, V15, V20, V25 ve V30 kaynaklarından altı kesitin ortalaması. Her kesit 12 kare, 128×128 BGR girdi, 384×384 çıktı. Eş doku kontrolünde Claude'un önerisiyle önceki V2'nin parlaklık yüksek frekans bandı standart sapması korumalı adayınkine yaklaştırıldı. SSIM yükseldikçe hedefe yapısal benzerlik artar.

| Grup | Maksimum Kalite | Önceki V2 | Eş doku kontrolü | Korumalı V2 |
|---|---:|---:|---:|---:|
| Normal | 0,77414 | 0,77205 | 0,77250 | 0,77403 |
| Gerçek hareket | 0,80823 | 0,79747 | 0,79954 | 0,80907 |
| Hareketli bölgeye ek pozlama | 0,78321 | 0,79328 | 0,78964 | 0,79022 |
| Tüm kareye ek pozlama | 0,57326 | 0,62938 | 0,62899 | 0,62909 |

Korumalı sürüm, normal kesitlerin dördünde hiçbir pikseli değiştirmedi. Gerçek V15'te SSIM 0,68391 → 0,78940, V05'te 0,87905 → 0,84182. Ek V19 sürüş kesitinde 0,81625 → 0,81281. Referansların bir kısmı da bulanık. Yüksek SSIM, kayıp ayrıntıların geri kazanıldığını kanıtlamaz.

## Arka plan deneyi

Önceki turdaki hareketli dairenin merkezinden 52 pikselden uzak alan dış bölge, 34 pikselden yakın alan iç bölge. Dışarıda ek pozlama yok ancak doğal bulanıklık olabilir. Ölçüm öncesinde hareketli daire kesitleri için eksik Maksimum Kalite çıktıları aynı girdilerden yeniden üretildi.

| Ölçüm | Maksimum Kalite | Önceki V2 | Korumalı V2 |
|---|---:|---:|---:|
| Dışarıda temel sürümden farklı piksel oranı | %0 | %33,69 | %2,69 |
| Dışarıda hedefe göre ortalama mutlak hata | 7,275 | 6,507 | 7,198 |
| İçeride hedefe göre ortalama mutlak hata | 9,191 | 8,145 | 8,430 |

Değişim oranı kalite hatası değildir. Koruma eski V2'nin bazı gerçek kazanımlarını da geri aldı. Özellikle V15'te dış alanın %15,89'u hâlâ değişti. Altı kesit geliştirme sırasında kontrol edildiğinden kör test sayılmamalı.

V17 ve V18 kaynaklarında ayrı hareketli elips kontrolü uygulandı. Elips içindeki maske kapsaması %79,41 ve %66,15, dışında etkinleşme %0 ve %0,0059 oldu. Burada sadece maske sınandı. Düzeltme adayı ve taban aynı LR görüntü olarak verildi. Bu oranlar son videonun kalite ölçümü değildir.

## Yerel kullanım

Önceki V2 deney dosyaları ve yerel model ağırlıkları gerekir. Aşağıdaki son komut kesme içermeyen 12 karelik doğrulama kırpımı içindir. 1080p/4K dışa aktarma entegrasyonu yapılmadı.

```sh
python -m hizli.v2_guard_data
python -m hizli.v2_guard_base
python -m hizli.v2_guard
python -m hizli.v2_guard_eval
python -m hizli.v2_guard_holdout
python -m hizli.v2_guard_view Koruma
python -m hizli.v2_guard_run veri/v2yerel/real15.npz yeni-sonuc.npz
```

HTML ekranlarında sütunların kaynağı değiştirilebilir. PNG sırası soldan sağa Maksimum Kalite, önceki V2, korumalı V2, maske, hedeftir. Siyah temel sürümü, beyaz V2'yi, gri kısmi düzeltmeyi gösterir.

Faz 8'e destek için v2_guard_control.check parlaklık dizileri üzerinde eş doku, ortalama mutlak hata ve maske dışı değişim ölçüyor. Arayüz Claude'un bir doğrulama dosyasında yapay +5 farkıyla sınandı. Faz 8 modelinin başarısı bu raporda ölçülmedi.
