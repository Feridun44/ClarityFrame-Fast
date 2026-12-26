import csv
import tempfile
import unittest
from pathlib import Path

import torch

from hizli.compare import karsilastir
from hizli.metrics import AGIRLIK
from hizli.model import HizliAg
from hizli.tests.test_train import klip


@unittest.skipUnless(AGIRLIK.is_file(), "VGG16 yok")
class CompareTest(unittest.TestCase):
    def test_table_and_sheet(self):
        with tempfile.TemporaryDirectory() as t:
            kok = Path(t)
            klip(kok / "k", "v01_000")
            klip(kok / "k", "v01_001")
            torch.save({"model": HizliAg().state_dict()}, kok / "bos.pt")
            ozet, videolar = karsilastir(kok / "k", {"bos": kok / "bos.pt"}, kok / "o", cihaz="cpu", kare=4)
            self.assertEqual(set(ozet), {"bikubik", "bos", "orijinal"})
            # Eğitilmemiş ağ bikübiğin aynısıdır, orijinal kendisiyle tam eşleşir.
            self.assertEqual(ozet["bikubik"], ozet["bos"])
            self.assertAlmostEqual(ozet["orijinal"]["ssim"], 1)
            self.assertEqual(ozet["orijinal"]["algi"], 0)
            self.assertEqual({v for v, _ in videolar}, {"v01"})
            with open(kok / "o/olcum.csv") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 6)
            self.assertTrue((kok / "o/yanyana.png").stat().st_size)


if __name__ == "__main__":
    unittest.main()
