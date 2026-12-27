"""Exemple géométrique déterministe, sans modèle ni données externes."""
from pathlib import Path
import json
import random

ROOT = Path(__file__).resolve().parents[1]


def chair(n=1024, seed=42):
    # Centre et dimensions de l'assise, du dossier et des quatre pieds.
    blocks = [((0, 0, 0), (1, 1, .12)), ((0, .44, .54), (1, .12, .96))]
    blocks += [((x, y, -.47), (.11, .11, .82))
               for x in (-.41, .41) for y in (-.41, .41)]
    faces, weights = [], []
    for center, size in blocks:
        for axis in range(3):
            for sign in (-1, 1):
                faces.append((center, size, axis, sign))
                weights.append(size[(axis+1) % 3] * size[(axis+2) % 3])
    rng = random.Random(seed)
    points = []
    for c, d, axis, sign in rng.choices(faces, weights=weights, k=n):
        p = [c[i] + .5 * d[i] * (sign if i == axis else rng.uniform(-1, 1))
             for i in range(3)]
        points.append([round(x, 5) for x in p])
    return points


def render(points):
    template = (ROOT / 'src' / 'vue.html').read_text(encoding='utf8')
    return template.replace('/*XYZ*/[]', json.dumps(points, allow_nan=False))


if __name__ == '__main__':
    target = ROOT / 'results' / 'apercu.html'
    target.parent.mkdir(exist_ok=True)
    target.write_text(render(chair()), encoding='utf8')
    print('OK - 1024 points XYZ. Ouvrir', target)
