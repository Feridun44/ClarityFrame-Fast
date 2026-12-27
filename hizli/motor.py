"""Ana gövdeyi Apple Neural Engine'de, son katmanları aynı anda ekran kartında çalıştırır.

`coremltools` isteğe bağlıdır. Yoksa, video kısaysa veya çip hata verirse her şey ekran kartında döner.
"""
import sys

import numpy as np
import torch

from hizli.akis import akis_bul
from hizli.model import AkisliAg, hizala

EN_AZ_KARE = 60  # Kurulum yaklaşık 3 saniye sürer, kısa önizlemede geri kazanılmaz.
EN_COK_FARK = .02  # İlk karede çip ile ekran kartının ortalama farkı. Ölçülen: .0004.


class NeuralEngine:
    """`net.govde`nin sabit (h, w) boyutlu Core ML karşılığı."""

    def __init__(self, net, h, w):
        import coremltools as ct
        from coremltools.converters.mil import Builder as mb
        from coremltools.converters.mil.mil import types

        def evrisim(v, c):
            agirlik, sapma = (p.detach().float().cpu().contiguous().numpy().astype(np.float16)
                              for p in (c.weight, c.bias))
            return mb.conv(x=v, weight=agirlik, bias=sapma, pad_type="custom", pad=[1, 1, 1, 1])

        def relu(v):
            return mb.leaky_relu(x=v, alpha=np.float16(.1))

        boyut = [mb.TensorSpec(shape=(1, k, h, w), dtype=types.fp16) for k in (3, net.kanal)]

        @mb.program(input_specs=boyut, opset_version=ct.target.macOS14)
        def govde(kare, durum):
            v = relu(evrisim(mb.concat(values=[kare, durum], axis=1), net.govde[0]))
            for blok in net.govde[2:]:
                v = mb.add(x=v, y=evrisim(relu(evrisim(v, blok.govde[0])), blok.govde[2]))
            return mb.identity(x=v, name="yeni")

        self.model = ct.convert(govde, minimum_deployment_target=ct.target.macOS14,
                                compute_precision=ct.precision.FLOAT16, compute_units=ct.ComputeUnit.CPU_AND_NE)

    def __call__(self, x, h):
        return self.model.predict({"kare": x.astype(np.float16), "durum": h.astype(np.float16)})["yeni"]


def kur(net, h, w, kare_sayisi, cihaz):
    """Kullanılabiliyorsa çipi hazırlar, yoksa None döner."""
    from hizli.detail5 import Detail5
    if cihaz != "mps" or kare_sayisi < EN_AZ_KARE or type(net) is not Detail5:
        return None
    try:
        return NeuralEngine(net, h, w)
    except ImportError:
        return None
    except Exception as e:
        print(f"Neural Engine kullanılamadı, ekran kartıyla sürüyor: {e}", file=sys.stderr)
        return None


@torch.inference_mode()
def akit(net, tip, kareler, cihaz, keskin, motor):
    """Büyütülmüş kareleri sırayla verir.

    Son katmanlar yalnız kendi karesinin durumuna bakar. Bu yüzden bir önceki karenin son katmanları,
    çip sıradaki karenin gövdesini hesaplarken ekran kartında çalışır.
    """
    from hizli.infer import sekiz_bit
    from hizli.detail4 import Detail4
    from hizli.detail5 import Detail5

    def son(x, durum):
        y = torch.nn.functional.interpolate(x, scale_factor=3, mode="bicubic", align_corners=False)
        y = y + net.cikis(durum)
        if "ince" in net.mimari:
            y = y + net.ince_govde(torch.cat((net.ince_giris(durum), y), 1))
        if isinstance(net, Detail4):
            y = net.enhance(x, durum, y)
        if isinstance(net, Detail5):
            y = net.mix(torch.cat((x, durum), 1), y)
        return sekiz_bit(y, keskin)

    onceki, durum, bekleyen, ilk = None, None, None, True
    for kare in kareler:
        x = torch.from_numpy(kare).to(cihaz).permute(2, 0, 1)[None].to(tip) / 255
        x = x.contiguous(memory_format=torch.channels_last)
        akis = torch.from_numpy(akis_bul(kare, onceki)).to(cihaz).permute(2, 0, 1)[None]
        if durum is None:
            durum = x.new_zeros(1, net.kanal, *x.shape[-2:])
        h = hizala(durum, akis)
        girdi = (x.cpu().numpy(), h.cpu().numpy()) if motor else None
        cikti = son(*bekleyen) if bekleyen else None
        if cikti is not None and motor and cihaz == "mps":
            torch.mps.event.Event().record()  # İşi hemen gönderir: çip çalışırken ekran kartı beklemesin.
        yeni = None
        if motor:
            try:
                yeni = torch.from_numpy(motor(*girdi)).to(cihaz, tip)
            except Exception as e:
                print(f"Neural Engine durdu, ekran kartıyla sürüyor: {e}", file=sys.stderr)
                motor = None
        if yeni is None or ilk:
            gercek = net.govde(torch.cat((x, h), 1))
            if yeni is not None and not (yeni - gercek).abs().float().mean().item() < EN_COK_FARK:
                print("Neural Engine farklı sonuç verdi, ekran kartıyla sürüyor.", file=sys.stderr)
                motor = None
            yeni = gercek
        if cikti is not None:
            yield cikti.cpu().numpy()
        onceki, durum, bekleyen, ilk = kare, yeni, (x, yeni), False
    if bekleyen:
        yield son(*bekleyen).cpu().numpy()
