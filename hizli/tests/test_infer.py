import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import cv2
import numpy as np
import torch

from hizli import infer
from hizli.infer import calistir
from hizli.model import HizliAg


def uret(yol, boyut, ses=True, renk="testsrc2="):
    cmd = ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", f"{renk}s={boyut}:r=30000/1001"]
    if ses:
        cmd += ["-f", "lavfi", "-i", "sine", "-c:a", "aac", "-t", "0.33"]
    subprocess.run(cmd + ["-frames:v", "10", "-pix_fmt", "yuv420p", "-c:v", "libx264", str(yol)], check=True)


def bilgi(yol):
    return json.loads(subprocess.check_output(["ffprobe", "-v", "error", "-count_frames",
        "-show_entries", "stream=codec_type,width,height,nb_read_frames,avg_frame_rate",
        "-of", "json", str(yol)]))["streams"]


class InferTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.tmp.cleanup)
        cls.kok = Path(cls.tmp.name)
        cls.model = cls.kok / "m.pt"
        torch.save({"model": HizliAg().state_dict()}, cls.model)

    def cevir(self, boyut, ses=True, **k):
        a, b = self.kok / f"{boyut}{ses}.mp4", self.kok / f"{boyut}{ses}-o.mp4"
        uret(a, boyut, ses)
        calistir(a, b, self.model, cihaz="cpu", **k)
        return bilgi(b)

    def test_portrait_keeps_audio_and_timing(self):
        s = self.cevir("360x640")
        v = next(x for x in s if x["codec_type"] == "video")
        self.assertEqual((v["width"], v["height"]), (1080, 1920))
        self.assertEqual((v["nb_read_frames"], v["avg_frame_rate"]), ("10", "30000/1001"))
        self.assertTrue(any(x["codec_type"] == "audio" for x in s))

    def test_colour_tags(self):
        """Eksik etikette oynatıcılar rengi farklı gösterebilir."""
        self.cevir("320x180", False)
        s = json.loads(subprocess.check_output(["ffprobe", "-v", "error", "-select_streams", "V", "-show_entries",
            "stream=color_range,color_space,color_transfer,color_primaries", "-of", "json",
            str(self.kok / "320x180False-o.mp4")]))["streams"][0]
        self.assertEqual(s, dict(color_range="tv", color_space="bt709", color_transfer="bt709", color_primaries="bt709"))

    def test_silent_landscape(self):
        s = self.cevir("640x360", False)
        self.assertEqual([(x["width"], x["height"]) for x in s], [(1920, 1080)])

    def test_cover_art_before_the_video(self):
        a, b = self.kok / "kapak.mp4", self.kok / "kapak-o.mp4"
        uret(a, "640x360", False)
        kapak = dict(codec_type="video", codec_name="mjpeg", avg_frame_rate="0/0", disposition=dict(attached_pic=1))
        gercek = infer.akislar
        with mock.patch.object(infer, "akislar", lambda yol: [kapak, *gercek(yol)]):
            calistir(a, b, self.model, cihaz="cpu")
        self.assertEqual(bilgi(b)[0]["avg_frame_rate"], "30000/1001")

    def test_480p_input(self):
        gorulen, gercek = [], infer.buyut
        with mock.patch.object(infer, "buyut", lambda net, tip, kare, cihaz, keskin: (
                gorulen.append((kare.shape, keskin)), gercek(net, tip, kare, cihaz, keskin))[1]):
            v = self.cevir("480x854", False, keskin=.4)[0]
        self.assertEqual((v["width"], v["height"]), (1080, 1920))
        # 1440 satırlık model çıkışı 1080'e iner: sigma 3 yerine 4.
        self.assertEqual({b for b, _ in gorulen}, {(854, 480, 3)})
        self.assertAlmostEqual(gorulen[0][1][0], 4, delta=.01)

    def test_keskinlik_varsayilan_kapali(self):
        gorulen, gercek = set(), infer.buyut
        with mock.patch.object(infer, "buyut", lambda *a: (gorulen.add(a[4]), gercek(*a))[1]):
            self.cevir("320x240", False)
        self.assertEqual(gorulen, {None})
        for guc in (-.1, 1.1, float("nan")):
            with self.assertRaises(ValueError):
                calistir(self.kok / "yok.mp4", self.kok / "yok-o.mp4", self.model, cihaz="cpu", keskin=guc)

    def test_keskinlestir(self):
        """OpenCV bulanığıyla aynı sonucu verir, düz rengi değiştirmez."""
        a = np.random.default_rng(1).random((40, 50, 3), np.float32)
        gri = a @ np.float32([.299, .587, .114])
        fark = gri - cv2.GaussianBlur(gri, (19, 19), 3, borderType=cv2.BORDER_REPLICATE)
        y = infer.keskinlestir(torch.from_numpy(a).permute(2, 0, 1)[None], 3., .4)
        np.testing.assert_allclose(y[0].permute(1, 2, 0).numpy(), a + .4 * fark[..., None], atol=1e-5)
        duz = torch.full((1, 3, 20, 20), .3)
        torch.testing.assert_close(infer.keskinlestir(duz, 3., .4), duz)

    def test_720p_becomes_4k(self):
        v = self.cevir("1280x720", False)[0]
        self.assertEqual((v["width"], v["height"], v["nb_read_frames"]), (3840, 2160, "10"))

    def test_late_video_stays_in_sync(self):
        a, g, b = (self.kok / f"gec{k}.mp4" for k in "abc")
        uret(a, "360x640")
        subprocess.run(["ffmpeg", "-v", "error", "-itsoffset", "0.5", "-i", str(a), "-i", str(a),
                        "-map", "0:v", "-map", "1:a", "-c", "copy", str(g)], check=True)
        calistir(g, b, self.model, cihaz="cpu")

        def bas(yol, tur):
            z = subprocess.check_output(["ffprobe", "-v", "error", "-select_streams", tur, "-show_entries",
                                         "packet=pts_time", "-of", "csv=p=0", str(yol)], text=True).split()
            return min(float(x.strip(",")) for x in z), len(z)
        (v, n), (s, _) = bas(b, "v"), bas(b, "a")
        # Gecikme ya zaman damgasıyla ya da baştaki kare tekrarıyla korunur.
        self.assertAlmostEqual(v - s + (n - 10) * 1001 / 30000, 0.5, delta=0.06)

    def test_never_overwrites(self):
        a, b = self.kok / "x.mp4", self.kok / "var.mp4"
        uret(a, "360x640", False)
        b.write_text("dolu")
        with self.assertRaises(FileExistsError):
            calistir(a, b, self.model, cihaz="cpu")
        self.assertEqual(b.read_text(), "dolu")

    def test_colors_survive(self):
        a, b = self.kok / "r.mp4", self.kok / "r-o.mp4"
        uret(a, "360x640", False, "color=c=0xC02040:")
        calistir(a, b, self.model, cihaz="cpu")
        px = [subprocess.check_output(["ffmpeg", "-v", "error", "-i", str(p), "-frames:v", "1", "-vf",
              "scale=1:1", "-f", "rawvideo", "-pix_fmt", "yuv444p", "-"]) for p in (a, b)]
        self.assertLessEqual(max(abs(x - y) for x, y in zip(*px)), 2)


if __name__ == "__main__":
    unittest.main()
