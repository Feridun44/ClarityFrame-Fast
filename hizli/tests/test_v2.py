import unittest
import numpy as np
import cv2 as cv
from hizli.v2 import windows, Memory, refs_for, restore, register, planes, dense
from hizli.v2_geometry import reconstruct
from hizli.v2_probe import observe, patterns


class V2Tests(unittest.TestCase):
    def test_window_boundaries(self):
        for n in (0,1,24,25,49,1000):
            chunks = list(windows(range(n)))
            self.assertEqual([q[i] for q,i in chunks],list(range(n)))
            self.assertTrue(all(len(q)<=49 for q,i in chunks))

    def test_memory(self):
        mem = Memory()
        y = np.zeros((32,32),'f')
        for i in range(32):
            mem.add(i,y)
        self.assertEqual(len(mem.bank),3)
        self.assertEqual(len(list(mem.retrieve(33,y,10))),2)
        self.assertFalse(list(mem.retrieve(33,y+50,2)))
        self.assertFalse(list(mem.retrieve(200,y,2)))

    def test_cut_and_duplicates(self):
        a = np.zeros((32,32),'f')
        self.assertEqual([d for d,_ in refs_for([a,a+100,a],0,2)],[])
        self.assertFalse(planes(a,[(1,a)])[2])
        inputs = [np.full((32,32,3),x,'uint8') for x in (0,0,180,180)]
        bases = [cv.resize(x,(96,96)) for x in inputs]
        self.assertTrue(np.array_equal(list(restore(zip(inputs,bases),np.zeros(5))),bases))

    def test_registration(self):
        a = np.random.default_rng(3).uniform(0,255,(128,128)).astype('f')
        b = cv.warpAffine(a,np.float32([[1,0,.5],[0,1,-.25]]),a.shape,
                          borderMode=cv.BORDER_REFLECT)
        f = dense(register(a,b),a.shape)
        self.assertLess(np.linalg.norm(f-[.5,-.25],axis=2).mean(),.1)

    def test_observations(self):
        hr = patterns()['edge']
        offsets = [(x/3,y/3) for y in (0,1,-1) for x in (0,1,-1)]
        obs = [observe(hr,p) for p in offsets]
        flows = [np.broadcast_to(-np.float32(p),(128,128,2)) for p in offsets]
        start = cv.resize(obs[0],hr.shape,interpolation=cv.INTER_CUBIC)
        result = reconstruct(start,obs,flows,steps=5)
        self.assertGreater(cv.PSNR(result,hr),cv.PSNR(start,hr))
