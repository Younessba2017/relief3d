import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.exporter_scene import model
from src.reproduction import ARCHIVES, RACINE, lire_demo, verifier_archives


class Reproduction(unittest.TestCase):
    def test_archives_absentes_ou_modifiees(self):
        with tempfile.TemporaryDirectory() as base:
            dossier = Path(base)
            with self.assertRaises(FileNotFoundError):
                verifier_archives(dossier)
            (dossier / next(iter(ARCHIVES))).write_bytes(b'archive alteree')
            with self.assertRaisesRegex(ValueError, 'SHA-256'):
                verifier_archives(dossier)

    def test_parametres_de_la_demo(self):
        parametres, _ = lire_demo()
        self.assertEqual(parametres['axes'].shape, (18155, 3, 3))
        self.assertEqual(parametres['alpha'].shape, (18155, 1))
        with tempfile.TemporaryDirectory() as base:
            chemin = Path(base) / 'modele.npz'
            np.savez(chemin, **parametres)
            html = (RACINE / 'demo/reconstruction.html').read_text(encoding='utf8')
            self.assertIn(model(chemin), html)

    def test_cameras_de_test(self):
        _, vues = lire_demo()
        self.assertEqual([v['name'] for v in vues],
                         [f'vue_{n:03}.jpg' for n in (4, 12, 20, 60, 68)])
        for vue in vues:
            self.assertEqual(vue['target'].shape, (288, 512, 3))
            np.testing.assert_allclose(vue['K'][:2, 2], [256, 144])
            rotation = vue['pose'][:3, :3]
            np.testing.assert_allclose(rotation @ rotation.T, np.eye(3), atol=1e-6)
