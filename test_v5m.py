import unittest
from hizli.v5m import *

class FineEdgeTests(unittest.TestCase):
    def test_steady(self):
        a=np.full((1920,1080),75,np.uint8)
        item=prepare(a,b'uv')
        y,uv=stabilize(item,[item,item])
        self.assertEqual(uv,b'uv')
        np.testing.assert_array_equal(y,a)

    def test_cut(self):
        a=np.full((1920,1080),75,np.uint8)
        a[350:420,450:460]=150
        np.testing.assert_array_equal(stabilize(prepare(a,None),[prepare(a+65,None)])[0],a)

    def test_changed_digit(self):
        a=np.full((1920,1080),50,np.uint8)
        b=a.copy()
        b[420:439,395:480]=225
        out=stabilize(prepare(a,None),[prepare(b,None)]*2)[0]
        self.assertEqual(out[430,440],50)

    def test_line_change_rejected(self):
        x=np.full((300,600),50,np.uint8)
        cv.putText(x,'42',(70,110),cv.FONT_HERSHEY_SIMPLEX,2,210,3)
        self.assertIsNone(row_motion(x,[np.full_like(x,50)]))
    def test_moving_line(self):
        x=np.full((300,600),50,np.uint8)
        cv.putText(x,'42',(70,110),cv.FONT_HERSHEY_SIMPLEX,2,210,3)
        out=row_motion(x,[np.roll(x,9,axis=1)])
        self.assertIsNotNone(out)
        self.assertLessEqual(cv.absdiff(x,out).max(),2)
