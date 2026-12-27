import unittest
import json
from src.forme import chair, render, ROOT


class Forme(unittest.TestCase):
    def test_dimensions(self):
        points = chair()
        self.assertEqual(len(points), 1024)
        self.assertTrue(all(len(p) == 3 and all(-1.1 < x < 1.1 for x in p) for p in points))

    def test_seed(self):
        self.assertEqual(chair(), chair())
        self.assertNotEqual(chair(), chair(seed=8))

    def test_apercu(self):
        self.assertNotIn('/*XYZ*/', render(chair()))
        self.assertEqual(render(chair()), (ROOT / 'demo/apercu.html').read_text(encoding='utf8'))

    def test_plan(self):
        cfg = json.loads((ROOT / 'configs/depart.json').read_text())
        self.assertEqual(len(cfg['classes']) * sum(cfg['per_class'].values()), 600)
        self.assertEqual(cfg['points'], len(chair()))
