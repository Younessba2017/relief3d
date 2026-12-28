import importlib.util
import unittest

TORCH = importlib.util.find_spec('torch') is not None


@unittest.skipUnless(TORCH, 'PyTorch absent')
class Metriques(unittest.TestCase):
    def setUp(self):
        import torch
        self.torch = torch
        self.x = torch.rand(12, 64, 3, generator=torch.Generator().manual_seed(3))

    def test_chamfer_connue(self):
        from src.metriques import matrice_cd
        a = self.torch.zeros(1, 4, 3)
        b = a.clone()
        b[..., 0] = 2.
        self.assertAlmostEqual(matrice_cd(a, b).item(), 8., places=5)

    def test_coherence_entrainement(self):
        from src.cvae import chamfer
        from src.metriques import matrice_cd
        d = matrice_cd(self.x[:3], self.x[3:6])
        self.torch.testing.assert_close(d.diagonal(), chamfer(self.x[:3], self.x[3:6]), atol=1e-5, rtol=1e-4)
        self.torch.testing.assert_close(d, matrice_cd(self.x[3:6], self.x[:3]).T)

    def test_chamfer_rapide(self):
        from src.cvae import chamfer as lente
        from src.generateur import chamfer as rapide
        cible, grads = self.x[3:6], []
        for f in (lente, rapide):
            a = self.x[:3].clone().requires_grad_()
            f(a, cible).sum().backward()
            grads.append(a.grad)
        self.torch.testing.assert_close(rapide(self.x[:3], cible), lente(self.x[:3], cible))
        self.torch.testing.assert_close(*grads)

    def test_copie_parfaite(self):
        from src.metriques import matrice_cd, couverture, mmd
        d = matrice_cd(self.x, self.x)
        self.assertEqual(couverture(d), 1.)
        self.torch.testing.assert_close(matrice_cd(self.x), d)
        self.assertAlmostEqual(mmd(d), 0., places=6)

    def test_effondrement(self):
        """Un générateur qui répète une forme doit être détecté."""
        from src.metriques import bilan
        r = bilan(self.x, self.x[:1].expand(12, -1, -1)+5)
        self.assertAlmostEqual(r['couverture'], 1/12)
        self.assertAlmostEqual(r['diversite'], 0., places=5)
        self.assertEqual(r['un_nna'], 1.)

    def test_code_latent(self):
        from src.generateur import Generateur, etat_latent
        m = Generateur(latent=4, largeur=16, points=64).eval()
        y = self.torch.tensor([0, 1]*6)
        mu, logv = m.encode(self.x, y)
        self.assertEqual(tuple(m.decode(mu, y).shape), (12, 64, 3))
        permutation = self.torch.randperm(64)
        self.torch.testing.assert_close(m.encode(self.x[:, permutation], y)[0], mu, atol=1e-5, rtol=1e-4)
        self.assertGreaterEqual(etat_latent(m, self.x, y)['kl'], 0)
