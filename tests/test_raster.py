import unittest
import importlib.util
from pathlib import Path
import numpy as np


@unittest.skipUnless(importlib.util.find_spec('torch') and any(Path('outputs/native').glob('raster.*ll')) or
                     importlib.util.find_spec('torch') and Path('outputs/native/raster.so').exists(),'Compiler le rasteriseur et installer PyTorch')
class TestRaster(unittest.TestCase):
    def test_gradient(self):
        from src.ellipsoides import raster
        # Le support est plus grand que la fenêtre pour éviter les ruptures de troncature.
        p=np.array([[4.,3.,9.,.2,12.,.3,.4,.6,.56,3.],[3.,4.,12.,-.5,10.,.6,.4,.3,.48,2.]],np.float32)
        target=np.random.default_rng(1).uniform(size=(8,8,3)).astype('f')
        grad=raster(p,8,8,target)[2]
        for j in range(2):
            for k in range(9):
                off=np.zeros_like(p)
                off[j,k]=.001
                approx=(raster(p+off,8,8,target)[1]-raster(p-off,8,8,target)[1])/.002
                self.assertAlmostEqual(approx,grad[j,k],delta=4e-5)

    def test_occlusion(self):
        from src.ellipsoides import raster
        p=np.array([[1,1,1,0,1,1,0,0,.5,3],[1,1,1,0,1,0,0,1,.8,1]],np.float32)
        a=raster(p,3,3)[0]
        b=raster(p[::-1],3,3)[0]
        np.testing.assert_allclose(a,b,atol=1e-6)
        np.testing.assert_allclose(a[1,1],[.1,0,.8],atol=1e-6)
