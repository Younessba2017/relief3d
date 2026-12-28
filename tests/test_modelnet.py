import tempfile
from pathlib import Path
import zipfile
import numpy as np
import unittest
from src.modelnet import prepare, lire_ply, lire_obj, sample_off


def fixture(xyz,kind):
    header = ('ply\nformat '+kind+' 1.0\nelement vertex 1024\nproperty float x\n'
              'property float y\nproperty float z\nend_header\n').encode()
    if kind=='ascii':
        return header + '\n'.join(' '.join(map(str,r)) for r in xyz).encode()
    dtype='<f4' if kind=='binary_little_endian' else '>f4'
    return header+xyz.astype(dtype).tobytes()


class ModelNet(unittest.TestCase):
    def test_ply_formats(self):
        rng=np.random.default_rng(17)
        x=rng.normal(size=(1024,3))
        for mode in ['ascii','binary_little_endian','binary_big_endian']:
            y=lire_ply(fixture(x,mode),rng)
            np.testing.assert_allclose(y.mean(0),0,atol=1.e-6)
            self.assertAlmostEqual(float(np.linalg.norm(y,axis=1).max()),1.,places=5)

    def test_maillages(self):
        obj=b'v 0 0 0\nv 1 0 0\nv 0 1 0\nf -3/1 -2/2 -1/3\n'
        off=b'OFF\n3 1 0\n0 0 0\n1 0 0\n0 1 0\n3 0 1 2\n'
        np.testing.assert_allclose(lire_obj(obj,np.random.default_rng(42)),
                                   sample_off(off,np.random.default_rng(42)))

    def test_archive_multimodale(self):
        rng=np.random.default_rng(42)
        with tempfile.TemporaryDirectory() as d:
            archive=Path(d)/'exemple.zip'
            with zipfile.ZipFile(archive,'w') as z:
                for cls in ['chair','sofa']:
                    for i in range(300):
                        part='train' if i<250 else 'test'
                        prefix=f'ModelNet10/{cls}/{part}/'
                        z.writestr(prefix+f'ply/{cls}_{i}.ply',fixture(rng.normal(size=(1024,3)),'binary_little_endian'))
                        z.writestr(prefix+f'obj/{cls}_{i}.obj',b'')
            x,y,s=prepare(archive,d,full=True)
            self.assertEqual(x.shape,(600,1024,3))
            for cls in [0,1]:
                self.assertEqual([int(((y==cls)&(s==p)).sum()) for p in ['train','val','test']],[225,25,50])
            self.assertEqual((Path(d)/'modelnet600.csv').read_text().count('.ply'),600)
