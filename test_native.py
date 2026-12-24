import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path


class NativeTests(unittest.TestCase):
    def test_pixels(self):
        with tempfile.TemporaryDirectory() as tmp:
            exe = Path(tmp) / 'clarity'
            subprocess.run([shutil.which('cc') or 'clang', '-std=c11', '-Wall', '-Wextra',
                            '-Werror', 'clarity.c', '-lm', '-o', str(exe)], check=True)
            args = [str(exe), '16', '8', '32', '16', '75']
            flat = bytes([60]*128 + [128]*64)
            edge = bytes(([32]*8 + [220]*8)*8 + [128]*64)
            out = subprocess.check_output(args, input=flat+edge)
            self.assertEqual(len(out), 1536)
            self.assertEqual(out[:768], bytes([60]*512 + [128]*256))
            self.assertEqual((min(out[768:1280]), max(out[768:1280])), (32, 220))
            self.assertNotEqual(subprocess.run(args, input=flat[:-1]).returncode, 0)

    def test_slanted_edges(self):
        """Check subpixel position and 10–90% transition width, in output pixels."""
        import math

        def crossing(row, level):
            i = next(i for i, value in enumerate(row) if value > level)
            return i - 0.5 + (level - row[i-1]) / (row[i] - row[i-1])

        with tempfile.TemporaryDirectory() as tmp:
            exe = Path(tmp) / 'clarity'
            subprocess.run([shutil.which('cc') or 'clang', '-std=c11', '-Wall', '-Wextra',
                            '-Werror', 'clarity.c', '-lm', '-o', str(exe)], check=True)
            w, h = 112, 80
            width, height = 252, 180
            for angle, max_width in [(5, 2.45), (15, 2.32), (30, 2.38), (45, 2.95)]:
                with self.subTest(angle=angle):
                    slope = math.tan(math.radians(angle))

                    def edge(y):
                        return 55.23 + (y - h/2)*slope

                    def sample(x, y):
                        cover = sum(min(1, max(0, x+1-edge(y+(j+0.5)/16))) for j in range(16))
                        return round(30 + 180*cover/16)

                    raw = bytes(sample(x, y) for y in range(h) for x in range(w))
                    args = [str(exe), str(w), str(h), str(width), str(height), '82']
                    img = subprocess.check_output(args, input=raw + bytes([128])*(w*h//2))
                    errors, widths = [], []
                    for y in range(8, height-8):
                        row = img[y*width:(y+1)*width]
                        errors.append((crossing(row, 120) - edge((y+0.5)/2.25)*2.25)**2)
                        widths.append(crossing(row, 192) - crossing(row, 48))
                    self.assertLess(math.sqrt(sum(errors)/len(errors)), 0.16)
                    self.assertLess(sum(widths)/len(widths), max_width)

    def test_display_preserves_flat_planes(self):
        with tempfile.TemporaryDirectory() as tmp:
            exe = Path(tmp) / 'clarity'
            subprocess.run([shutil.which('cc') or 'clang', '-std=c11', '-Wall', '-Wextra',
                            '-Werror', 'clarity.c', '-lm', '-o', str(exe)], check=True)
            args = [str(exe), '32', '16', '64', '32', '78', 'display']
            raw = bytes([81]*512+[107]*128+[143]*128)
            out = subprocess.check_output(args, input=raw)
            self.assertEqual(out, bytes([81]*2048+[107]*512+[143]*512))
