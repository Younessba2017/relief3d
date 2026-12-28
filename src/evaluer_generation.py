"""Évaluer un générateur avec plafond réel, plusieurs tirages et diagnostic du code latent.

python -m src.evaluer_generation --partition val  outputs/generation/beta_1e-4_g42 ...
La partition test est réservée au modèle déjà choisi sur la validation.
"""
from pathlib import Path
import argparse
import json
import numpy as np
import torch

from src.generateur import charger, etat_latent, lire
from src.metriques import bilan, matrice_cd
from src.prior import ajuster, tirer

NOMS = ('Chaise', 'Canapé')


def resumer(lignes):
    return {c: [float(np.mean([r[c] for r in lignes])), float(np.std([r[c] for r in lignes], ddof=1))] for c in lignes[0]}


@torch.no_grad()
def evaluer(X, y, split, partition, decoder, sources, tirages=5, graine=2026):
    """sources : dictionnaire nom -> fonction(classe, n, rng) renvoyant des codes latents."""
    resultat = {}
    for k, nom in enumerate(NOMS):
        reels = torch.as_tensor(X[(y == k) & (split == partition)], dtype=torch.float32)
        rr, n = matrice_cd(reels), len(reels)
        rng = np.random.default_rng(graine+k)
        train = torch.as_tensor(X[(y == k) & (split == 'train')], dtype=torch.float32)
        resultat[nom] = dict(n=n, diversite_reelle=(rr.sum()/(n*(n-1))).item(),
                             plafond=resumer([bilan(reels, train[rng.choice(len(train), n, False)], rr) for _ in range(tirages)]))
        for source, f in sources.items():
            resultat[nom][source] = resumer([bilan(reels, decoder(f(k, n, rng), torch.full((n,), k)), rr) for _ in range(tirages)])
    return resultat


def evaluer_dossier(dossier, donnees, partition, tirages):
    X, y, split = donnees
    model = charger(dossier)
    prior = ajuster(model, X, y, split)
    r = evaluer(X, y, split, partition, model.decode, {
        'prior_normal': lambda k, n, rng: torch.as_tensor(rng.standard_normal((n, model.latent)), dtype=torch.float32),
        'prior_appris': lambda k, n, rng: tirer(prior, k, n, rng)}, tirages)
    for k, nom in enumerate(NOMS):
        i = (y == k) & (split == partition)
        r[nom]['latent'] = etat_latent(model, torch.as_tensor(X[i], dtype=torch.float32), torch.as_tensor(y[i], dtype=torch.long))
        r[nom]['choix_prior'] = prior[k]['choix']
    return r


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('dossiers', nargs='+', type=Path)
    p.add_argument('--npz', default='outputs/ModelNet10/modelnet600.npz')
    p.add_argument('--partition', choices=['val', 'test'], default='val')
    p.add_argument('--tirages', type=int, default=5)
    p.add_argument('--fils', type=int, default=3)
    a = p.parse_args()
    torch.set_num_threads(a.fils)
    donnees = lire(a.npz)
    for d in a.dossiers:
        r = evaluer_dossier(d, donnees, a.partition, a.tirages)
        (d/f'evaluation_{a.partition}.json').write_text(json.dumps(r, indent=2, ensure_ascii=False), encoding='utf8')
        for nom, v in r.items():
            print(d.name, nom, 'KL %.2f dims %d CD %.5f nul %.5f' % tuple(v['latent'][c] for c in ('kl', 'dims_actives', 'cd', 'cd_code_nul')), v['choix_prior'])
            for s in ('plafond', 'prior_normal', 'prior_appris'):
                print('   %-13s' % s, ' '.join('%s %.4f±%.4f' % (c, *v[s][c]) for c in v[s]), flush=True)
