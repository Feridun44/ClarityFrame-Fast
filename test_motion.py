import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path


class MotionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.tmp.cleanup)
        binary = Path(cls.tmp.name) / 'motion'
        subprocess.run([shutil.which('cc') or 'clang', '-std=c11', '-Wall', '-Wextra',
                        '-Werror', 'motion.c', '-lm', '-o', str(binary)], check=True)
        cls.args = [str(binary), '128', '96', '100']

    @staticmethod
    def frame(offset, blur=0):
        def pixel(x, y):
            return 185 if 33+offset <= x < 91+offset and 21 <= y < 71 else 45
        return bytes(round(sum(pixel(x+i, y) for i in range(-blur, blur+1))/(2*blur+1))
                     for y in range(96) for x in range(128)) + bytes([128])*6144

    def test_static_cut_and_truncation(self):
        a = self.frame(0)
        data = a*3 + bytes([225])*len(a) + a*2
        self.assertEqual(subprocess.check_output(self.args, input=data), data)
        self.assertNotEqual(subprocess.run(self.args, input=a[:-1]).returncode, 0)

    def test_motion(self):
        frames = [self.frame(i, 3) for i in (-12, 0, 12)]
        n = len(frames[0])
        out = subprocess.check_output(self.args, input=b''.join(frames))
        self.assertEqual(out[:n]+out[2*n:], frames[0]+frames[2])
        self.assertEqual(out[n+12288:2*n], frames[1][12288:])
        target = self.frame(0)
        def mse(a):
            return sum((x-y)**2 for x, y in zip(a, target))/12288
        self.assertLess(mse(out[n:2*n]), mse(frames[1])*.95)

    def test_neighbor_detail(self):
        # No translation. Only a sharper neighbor can recover this edge.
        soft, sharp = self.frame(0, 2), self.frame(0)
        n = len(soft)
        def center(left, right):
            return subprocess.check_output(self.args, input=left+soft+right)[n:2*n]
        recovered = center(sharp, sharp)
        self.assertEqual(center(soft, soft), soft)
        self.assertEqual(center(sharp, soft), center(soft, sharp))
        self.assertNotEqual(center(sharp, soft), soft)
        self.assertEqual(recovered[12288:], soft[12288:])
        def error(frame):
            return sum((x-y)**2 for x, y in zip(frame, sharp))
        self.assertLess(error(recovered), .9*error(soft))

    def test_no_detail_across_flash(self):
        soft = self.frame(0, 2)
        data = self.frame(0) + soft + bytes([230])*len(soft)
        self.assertEqual(subprocess.check_output(self.args, input=data), data)

    def test_sharp_neighbors_in_motion(self):
        target = self.frame(0)
        soft = self.frame(0, 2)
        n = len(soft)
        def mse(data):
            return sum((x-y)**2 for x, y in zip(data, target))/12288
        for shift in (4, 6, 12):
            with self.subTest(shift=shift):
                data = self.frame(-shift)+soft+self.frame(shift)
                center = subprocess.check_output(self.args, input=data)[n:2*n]
                self.assertLess(mse(center), mse(soft)*.95)
                self.assertEqual(subprocess.check_output(self.args[:-1]+['0'], input=data), data)

    def test_distant_detail_and_cut(self):
        sharp, soft = self.frame(0), self.frame(0, 2)
        n = len(soft)
        def center(frames, window='7'):
            result = subprocess.check_output(self.args+[window], input=b''.join(frames))
            self.assertEqual(len(result), n*len(frames))
            return result[3*n:4*n]
        for source in (0, 1, 5, 6):
            with self.subTest(source=source):
                frames = [soft]*7
                frames[source] = sharp
                self.assertEqual(center(frames, '3'), soft)
                restored = center(frames)
                self.assertEqual(restored[12288:], soft[12288:])
                self.assertLess(sum((x-y)**2 for x,y in zip(restored, sharp)),
                                sum((x-y)**2 for x,y in zip(soft, sharp)))
        flash = bytes([230])*n
        self.assertEqual(center([sharp, flash, soft, soft, soft, flash, sharp]), soft)

    def test_window_tail(self):
        frame = self.frame(0)
        for count in range(1,10):
            data = frame*count
            self.assertEqual(subprocess.check_output(self.args+['7'], input=data), data)

    def test_moving_sharp_far_neighbors(self):
        target = self.frame(0)
        n = len(target)
        for speed in (4, 8, 12):
            for sharp_distance in (2, 3):
                with self.subTest(speed=speed, distance=sharp_distance):
                    data = b''.join(self.frame(i*speed, 0 if abs(i)==sharp_distance else 2)
                                    for i in range(-3, 4))
                    def error(window):
                        out = subprocess.check_output(self.args+[window], input=data)
                        return sum((x-y)**2 for x,y in zip(target, out[3*n:4*n]))
                    self.assertLess(error('7'), error('3'))

    def test_all_cut_boundaries(self):
        soft = self.frame(0, 2)
        sharp = self.frame(0)
        flash = bytes([230])*len(soft)
        for boundary in range(6):
            data = [soft]*7
            side = -1 if boundary<3 else 1
            index = boundary if side<0 else boundary+1
            data[index] = flash
            for j in range(index+side, 7 if side>0 else -1, side):
                data[j] = sharp
            out = subprocess.check_output(self.args+['7'], input=b''.join(data))
            self.assertEqual(out[3*len(soft):4*len(soft)], soft)
