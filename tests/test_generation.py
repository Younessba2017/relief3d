import unittest
from pathlib import Path
import json
import csv
import numpy as np
from src.gabarits import procedural


class Generation(unittest.TestCase):
    def test_partitions(self):
        x,y,split = procedural()
        self.assertEqual(x.shape,(600,1024,3))
        self.assertTrue(np.isfinite(x).all())
        self.assertTrue(np.allclose(np.linalg.norm(x,axis=2).max(axis=1),1))
        for k in (0,1):
            self.assertEqual([int(((y==k)&(split==s)).sum()) for s in ('train','val','test')],[225,25,50])

    def test_galerie(self):
        html = Path('demo/generation.html').read_text(encoding='utf8')
        data = json.loads(html.split('const bank=',1)[1].split(';',1)[0])
        self.assertEqual(np.array(list(data.values())).shape,(8,1024,3))
        self.assertEqual(len({str(p) for p in data.values()}),8)

    def test_notebook(self):
        nb = json.loads(Path('notebooks/02_generation.ipynb').read_text(encoding='utf8'))
        for cell in nb['cells']:
            if cell['cell_type']=='code':
                compile(''.join(cell['source']),'cell','exec')

    def test_scores(self):
        with Path('results/procedural/scores.csv').open(encoding='utf8') as f:
            scores = list(csv.DictReader(f))
        self.assertEqual(len(scores),4)
        for row in scores:
            self.assertEqual(row['source'],'procedural')
            self.assertTrue(0 < float(row['couverture']) <= 1)
            self.assertGreater(float(row['mmd_cd']),0)
