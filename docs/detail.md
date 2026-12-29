# Detay 2

`python -m hizli.train_detail` komutu yerel eğitim çiftlerini kullanır.
Temel ağın hareket ve özellik çıkarma katmanları sabit tutulur. Büyütme katmanları da sabittir. Yalnızca
ince düzeltme katmanları 350 adım boyunca yeniden eğitilir. Her adımda
üçer karelik dört örnek kullanılır. İki adımda bir, bir örnek düşük
kontrastlı zemin üzerine çizilen sentetik liflerden oluşur. Amaç saç,
sakal ve cilt benzeri dokulardaki kaybı azaltmaktır. Yüz tanıma veya
kimlik tahmini yapılmaz. Gerçek yakın plan sakal örnekleri sınırlıdır.

Eğitimde 16 kaynaktan 495 klip (`veri/klip/egitim`, `veri/klip-doku/egitim`)
kullanıldı. Dört ayrı kaynaktan 32 sabit örnek doğrulama için ayrıldı.
Piksel, yüksek frekans ve yerel doku hatalarının ağırlıklı toplamı
0,057926'dan 0,057923'e indi. 50 adım aralıklarla ölçülen en iyi sonuç
50. adımda alındı. Fark çok küçüktür. Bu ölçüm algılanan kalite artışını garanti etmez.
Detay ve Hızlı çıktı için H.264 CRF 14 kullanılır. Eskisine göre daha
büyük dosyalar oluşabilir. Doğal ve Keskin temel ağı kullanır.

## Yerel Wikimedia Commons kaynak kayıtları

Eğitim ve doğrulama için kırpılmış, boyutlandırılmış ve sıkıştırılmış
örnekler kullanıldı. Videolar depoya dahil edilmedi.

- Eğitim · [After Storm (4K Resolution).webm](<https://upload.wikimedia.org/wikipedia/commons/3/3c/After_Storm_%284K_Resolution%29.webm>) · https://www.youtube.com/user/langmale · [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/)
- Eğitim · [Aizonai Temple of Zeus (4K) - TURKEY.webm](<https://upload.wikimedia.org/wikipedia/commons/e/e5/Aizonai_Temple_of_Zeus_%284K%29_-_TURKEY.webm>) · yasin ilcebay · [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/)
- Eğitim · [Amazing Vienna - Austria 2017 - 4K.webm](<https://upload.wikimedia.org/wikipedia/commons/c/cf/Amazing_Vienna_-_Austria_2017_-_4K.webm>) · Seezo Production · [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/)
- Eğitim · [Andra and Billy.webm](<https://upload.wikimedia.org/wikipedia/commons/2/2f/Andra_and_Billy.webm>) · Joaquim Baeta · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
- Doğrulama · [Black Cat walking.webm](<https://upload.wikimedia.org/wikipedia/commons/e/e0/Black_Cat_walking.webm>) · Dzkouslavia · [CC0](https://creativecommons.org/publicdomain/zero/1.0/)
- Doğrulama · [Crimea Mountains Russia - 4K Video.webm](<https://upload.wikimedia.org/wikipedia/commons/8/8a/Crimea_Mountains_Russia_-_4K_Video.webm>) · The View · [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/)
- Eğitim · [Empty Contra Dam reservoir in 2022, Ticino, Switzerland.webm](<https://upload.wikimedia.org/wikipedia/commons/2/29/Empty_Contra_Dam_reservoir_in_2022%2C_Ticino%2C_Switzerland.webm>) · rastlos 4k · [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/)
- Eğitim · [FFF-Demo 20220923 C0510.webm](<https://upload.wikimedia.org/wikipedia/commons/7/77/FFF-Demo_20220923_C0510.webm>) · PantheraLeo1359531 · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
- Eğitim · [FFF-Demo 20220923 C0514.webm](<https://upload.wikimedia.org/wikipedia/commons/0/0a/FFF-Demo_20220923_C0514.webm>) · PantheraLeo1359531 · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
- Eğitim · [FFF-Demo 20220923 C0517.webm](<https://upload.wikimedia.org/wikipedia/commons/b/b0/FFF-Demo_20220923_C0517.webm>) · PantheraLeo1359531 · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
- Eğitim · [Gölcük Natural Park 4K - Turkey.webm](<https://upload.wikimedia.org/wikipedia/commons/d/d1/G%C3%B6lc%C3%BCk_Natural_Park_4K_-_Turkey.webm>) · yasin ilcebay · [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/)
- Eğitim · [Jardim botanico madeira drone 4k.webm](<https://upload.wikimedia.org/wikipedia/commons/6/67/Jardim_botanico_madeira_drone_4k.webm>) · Vasco Marques · [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/)
- Eğitim · [Kissa ja tykki - kaksi vanhusta 4K • Cat and a Cannon - Two Seniors.webm](<https://upload.wikimedia.org/wikipedia/commons/b/b6/Kissa_ja_tykki_-_kaksi_vanhusta_4K_%E2%80%A2_Cat_and_a_Cannon_-_Two_Seniors.webm>) · Kauko Helavuo · [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/)
- Eğitim · [Macquarie Island, Australia (Part 2).webm](<https://upload.wikimedia.org/wikipedia/commons/d/d6/Macquarie_Island%2C_Australia_%28Part_2%29.webm>) · Blagoj Klincharski · [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/)
- Doğrulama · [Riacho em Santo Antônio do Pinhal.webm](<https://upload.wikimedia.org/wikipedia/commons/2/24/Riacho_em_Santo_Ant%C3%B4nio_do_Pinhal.webm>) · Themium · [CC0](https://creativecommons.org/publicdomain/zero/1.0/)
- Eğitim · [Teleaufnahmen von Schwänen und Stockenten im Knollenteich 20250111 C1100.webm](<https://upload.wikimedia.org/wikipedia/commons/c/c4/Teleaufnahmen_von_Schw%C3%A4nen_und_Stockenten_im_Knollenteich_20250111_C1100.webm>) · PantheraLeo1359531 · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
- Eğitim · [Teleaufnahmen von Schwänen und Stockenten im Knollenteich 20250111 C1103.webm](<https://upload.wikimedia.org/wikipedia/commons/1/1e/Teleaufnahmen_von_Schw%C3%A4nen_und_Stockenten_im_Knollenteich_20250111_C1103.webm>) · PantheraLeo1359531 · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
- Eğitim · [Teleaufnahmen von Schwänen und Stockenten im Knollenteich 20250111 C1104.webm](<https://upload.wikimedia.org/wikipedia/commons/1/1a/Teleaufnahmen_von_Schw%C3%A4nen_und_Stockenten_im_Knollenteich_20250111_C1104.webm>) · PantheraLeo1359531 · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
- Eğitim · [Two Porsche 911 Targa driving as viewed from FPV drone.webm](<https://upload.wikimedia.org/wikipedia/commons/a/a8/Two_Porsche_911_Targa_driving_as_viewed_from_FPV_drone.webm>) · SE FPV · [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/)
- Doğrulama · [蒲台島天后廟20201019.webm](<https://upload.wikimedia.org/wikipedia/commons/e/ef/%E8%92%B2%E5%8F%B0%E5%B3%B6%E5%A4%A9%E5%90%8E%E5%BB%9F20201019.webm>) · Bert Brothers · [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/)
