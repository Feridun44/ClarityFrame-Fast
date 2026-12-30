import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from hizli import yazi_klip
from hizli.dataset import Diziler


def tabela(rng, yol):
    """Font gerektirmeyen örnek tabela: siyah zeminde beyaz çubuklar."""
    t = np.zeros((80, 240, 4), np.uint8)
    t[..., 3] = 255
    t[20:60, 20:220:20, :3] = 255
    return t


class YaziKlipTest(unittest.TestCase):
    def setUp(self):
        yama = mock.patch.object(yazi_klip, "tabela", tabela)
        yama.start()
        self.addCleanup(yama.stop)
        self.zemin = np.full((32, 384, 384, 3), 120, np.uint8)

    def test_text_covers_part_of_every_frame_and_leaves_the_background(self):
        kopya = self.zemin.copy()
        hr = yazi_klip.yerlestir(self.zemin, np.random.default_rng(1), [])
        self.assertEqual((hr.shape, hr.dtype), (self.zemin.shape, np.uint8))
        np.testing.assert_array_equal(self.zemin, kopya)
        degisen = (hr != 120).any(-1).mean((1, 2))
        self.assertGreater(degisen.min(), .01)
        self.assertLess(degisen.max(), .9)

    def test_same_seed_gives_the_same_clip(self):
        a, b = (yazi_klip.yerlestir(self.zemin, np.random.default_rng(5), []) for _ in range(2))
        np.testing.assert_array_equal(a, b)

    def test_clip_loads_in_the_training_reader(self):
        with tempfile.TemporaryDirectory() as t:
            kaynak = Path(t) / "k/v01_000"
            kaynak.mkdir(parents=True)
            np.save(kaynak / "hr.npy", self.zemin)
            hedef = Path(t) / "yazi/egitim/v01_900"
            yazi_klip.uret(kaynak, hedef, 3, [])
            lr, hr, akis = (np.load(hedef / f"{n}.npy") for n in ("lr", "hr", "akis"))
            self.assertEqual((lr.shape, hr.shape, akis.shape),
                             ((32, 128, 128, 3), (32, 384, 384, 3), (32, 128, 128, 2)))
            self.assertEqual(json.loads((hedef / "ayar.json").read_text())["kaynak"], "v01_000")
            x, y, a = Diziler(hedef.parent, 1, 3, 40).yigin(2)
            self.assertEqual((x.shape[-1], y.shape[-1], a.shape[2]), (40, 120, 2))

    def test_trace_separates_kept_and_lost_text(self):
        hr = yazi_klip.yerlestir(self.zemin, np.random.default_rng(1), [])[0]
        maske = (hr != 120).any(-1)
        self.assertGreater(yazi_klip.iz(hr, hr, maske), .99)
        self.assertLess(abs(yazi_klip.iz(self.zemin[0], hr, maske)), .1)

    def test_unreadable_clip_is_dropped(self):
        with tempfile.TemporaryDirectory() as t:
            kaynak = Path(t) / "k/v01_000"
            kaynak.mkdir(parents=True)
            np.save(kaynak / "hr.npy", self.zemin)
            hedef = Path(t) / "yazi/v01_900"
            kayip = np.full((32, 128, 128, 3), 120, np.uint8)
            with mock.patch.object(yazi_klip, "internet", side_effect=lambda hr, rng: (kayip, {})) as d:
                self.assertIsNone(yazi_klip.uret(kaynak, hedef, 3, []))
            self.assertEqual(d.call_count, 8)
            self.assertFalse(hedef.exists())

    def test_low_resolution_input_matches_the_target(self):
        with tempfile.TemporaryDirectory() as t:
            kaynak = Path(t) / "k/v01_000"
            kaynak.mkdir(parents=True)
            np.save(kaynak / "hr.npy", self.zemin)
            hedef = Path(t) / "yazi/v01_900"
            yazi_klip.uret(kaynak, hedef, 3, [])
            lr, hr = (np.load(hedef / f"{n}.npy").astype(float) for n in ("lr", "hr"))
            kucuk = hr.reshape(32, 128, 3, 128, 3, 3).mean((2, 4))
            dogru = np.abs(lr - kucuk).mean()
            self.assertLess(dogru, np.abs(lr - np.roll(kucuk, 3, 2)).mean())


if __name__ == "__main__":
    unittest.main()
