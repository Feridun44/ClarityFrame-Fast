import importlib.util
import unittest

eksik = [m for m in ("torch", "numpy", "cv2") if not importlib.util.find_spec(m)]
if eksik:
    raise unittest.SkipTest(f"hizli testleri için eksik: {', '.join(eksik)}")
