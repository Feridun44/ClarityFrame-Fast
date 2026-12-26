import random
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path


class ReferenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.bin = str(Path(tmp.name)/'ref')
        subprocess.run([shutil.which('cc') or 'clang', '-O3', '-std=c11',
                        '-Wall', '-Wextra', '-Werror', 'reference.c', '-lm', '-o', cls.bin],
                       check=True)
        rng = random.Random(7)
        cls.low = bytes(rng.randrange(40,201) for i in range(128*128))
        cls.high = bytes(cls.low[(y//2)*128+x//2] for y in range(256) for x in range(256))
        cls.weights = subprocess.check_output([cls.bin,'train','128','128'],
                                              input=cls.low+cls.high)
        cls.args = [cls.bin, 'apply', '32', '16']

    def test_flat_color_and_size(self):
        self.assertEqual(len(self.weights), 3600)
        frame = bytes([90]*512+[70]*128+[140]*128)
        result = subprocess.check_output(self.args+['1','clean'], input=self.weights+frame*2)
        self.assertEqual(result, bytes([90]*2048+[70]*512+[140]*512)*2)

    def test_invalid(self):
        for sample in (b'', self.weights[:-1], self.weights+b'a', b'\xff'*3600):
            self.assertNotEqual(subprocess.run(self.args, input=sample).returncode, 0)
        self.assertNotEqual(subprocess.run([self.bin,'train','32','16'],
                                          input=bytes(512*5)).returncode, 0)

    def test_zero_gain_and_phase(self):
        frame = bytes(40+4*x for y in range(16) for x in range(32))+bytes([128]*256)
        out = subprocess.check_output(self.args+['0'], input=self.weights+frame)
        self.assertEqual(list(out[64*10+20:64*10+24]), [79,81,83,85])

    def test_train_predict(self):
        raw = self.weights+self.low+bytes(8192)
        def error(amount):
            out = subprocess.check_output([self.bin,'apply','128','128',amount], input=raw)
            return sum((x-y)**2 for x,y in zip(out,self.high))
        self.assertLess(error('1'),error('0'))
