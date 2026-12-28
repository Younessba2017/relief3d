"""Comparaison finale sur le test : première version, version corrigée et vrais objets.

python -m src.comparer_generation outputs/generation/NOM_g42 outputs/generation/NOM_g43 ...
À lancer une fois le réglage choisi sur la validation.
"""
from pathlib import Path
import argparse
import csv
import json
import numpy as np
import torch

from src.cvae import CVAE
from src.evaluer_generation import NOMS, evaluer, evaluer_dossier
from src.generateur import charger, lire
from src.metriques import matrice_cd
from src.prior import ajuster, tirer


def premiere_version(chemin='outputs/ModelNet10/best.pt'):
    m = CVAE()
    m.load_state_dict(torch.load(chemin, map_location='cpu', weights_only=True))
    return m.eval()


def normale(k, n, rng):
    return torch.as_tensor(rng.standard_normal((n, 32)), dtype=torch.float32)


@torch.no_grad()
def originalite(X, y, split, decoder, codes, n=50, graine=7):
    """Distance de chaque tirage à l'objet d'entraînement le plus proche, comparée aux objets de test."""
    r = {}
    for k, nom in enumerate(NOMS):
        train, test = [torch.as_tensor(X[(y == k) & (split == s)]) for s in ('train', 'test')]
        g = decoder(codes(k, n, np.random.default_rng(graine+k)), torch.full((n,), k))
        for source, objets in (('generes', g), ('test', test)):
            d = matrice_cd(objets, train).amin(1)
            r.setdefault(nom, {})[source] = dict(minimum=d.min().item(), mediane=d.median().item())
    return r


@torch.no_grad()
def figure(v1, v2, prior, X, y, split, sortie, n=5):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig = plt.figure(figsize=(2.5*n, 15))
    for k, nom in enumerate(NOMS):
        rng, c = np.random.default_rng(2026), torch.full((n,), k)
        test = X[(y == k) & (split == 'test')][:n]
        for r, (titre, nuages) in enumerate((('première version', v1.decode(normale(k, n, rng), c).numpy()),
                                             ('version corrigée', v2.decode(tirer(prior, k, n, rng), c).numpy()),
                                             ('vrais objets de test', test))):
            for j, p in enumerate(nuages):
                ax = fig.add_subplot(6, n, (3*k+r)*n+j+1, projection='3d')
                ax.scatter(*p.T, c=p[:, 2], s=3, cmap='viridis')
                ax.set(xlim=(-.8, .8), ylim=(-.8, .8), zlim=(-.8, .8))
                ax.set_box_aspect((1, 1, 1), zoom=1.25)
                ax.view_init(18, 35)
                ax.axis('off')
            fig.text(.015, .985-(3*k+r)*.98/6, f'{nom}, {titre}', fontsize=13, weight='bold', va='top')
    fig.subplots_adjust(left=.01, right=.99, top=.97, bottom=.005, wspace=0, hspace=.1)
    fig.savefig(sortie/'formes.png', dpi=110)
    plt.close(fig)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('dossiers', nargs='+', type=Path, help='Le premier dossier sert à la figure et à la démo')
    p.add_argument('--npz', default='outputs/ModelNet10/modelnet600.npz')
    p.add_argument('--sortie', type=Path, default=Path('results/generation'))
    p.add_argument('--tirages', type=int, default=5)
    a = p.parse_args()
    torch.set_num_threads(4)
    a.sortie.mkdir(parents=True, exist_ok=True)
    X, y, split = donnees = lire(a.npz)
    v1, v2 = premiere_version(), charger(a.dossiers[0])
    prior = ajuster(v2, X, y, split)
    resultat = dict(
        partition='test', tirages=a.tirages,
        v1=evaluer(X, y, split, 'test', v1.decode, dict(prior_normal=normale), a.tirages),
        entrainements={d.name: evaluer_dossier(d, donnees, 'test', a.tirages) for d in a.dossiers},
        originalite=originalite(X, y, split, v2.decode, lambda k, n, rng: tirer(prior, k, n, rng)))
    resultat['v2'] = resultat['entrainements'][a.dossiers[0].name]
    (a.sortie/'evaluation_test.json').write_text(json.dumps(resultat, indent=2, ensure_ascii=False), encoding='utf8')
    with (a.sortie/'tableau.csv').open('w', encoding='utf8', newline='') as f:
        w = csv.writer(f)
        w.writerow(['modele', 'classe', 'source', 'mesure', 'moyenne', 'ecart_type_tirages'])
        for modele, r in [('premiere_version', resultat['v1']), *resultat['entrainements'].items()]:
            for nom, v in r.items():
                for source in ('plafond', 'prior_normal', 'prior_appris'):
                    for mesure, (m, s) in v.get(source, {}).items():
                        w.writerow([modele, nom, source, mesure, m, s])
                        print(modele, nom, source, mesure, round(m, 4), '±', round(s, 4))
    print(json.dumps(resultat['originalite'], indent=1, ensure_ascii=False))
    figure(v1, v2, prior, X, y, split, a.sortie)
