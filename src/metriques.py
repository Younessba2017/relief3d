"""Métriques de génération. Matrices de Chamfer, MMD, couverture, 1-NNA et diversité.

Convention : CD = moyenne des distances au carré dans un sens + moyenne dans l'autre.
Les matrices ont une ligne par objet réel et une colonne par objet généré.
"""
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch
from scipy.spatial import cKDTree


def matrice_cd(a, b=None, fils=4):
    """Distances de Chamfer entre toutes les paires. Avec un seul argument, la matrice est symétrique."""
    u = torch.as_tensor(a).double().numpy()
    v = u if b is None else torch.as_tensor(b).double().numpy()
    arbres_u = [cKDTree(p) for p in u]
    arbres_v = arbres_u if b is None else [cKDTree(p) for p in v]
    d = np.zeros((len(u), len(v)))

    def ligne(i):
        for j in range(i+1 if b is None else 0, len(v)):
            d[i, j] = np.square(arbres_v[j].query(u[i])[0]).mean()+np.square(arbres_u[i].query(v[j])[0]).mean()
    with ThreadPoolExecutor(fils) as e:
        list(e.map(ligne, range(len(u))))
    return torch.from_numpy(d+d.T if b is None else d).float()


def couverture(d):
    """Part des objets réels choisis au moins une fois comme plus proche voisin d'un tirage."""
    return d.argmin(0).unique().numel() / d.shape[0]


def mmd(d):
    """Distance moyenne de chaque objet réel au tirage le plus proche."""
    return d.amin(1).mean().item()


def un_nna(rr, gg, rg):
    """Exactitude d'un 1-plus-proche-voisin réel/généré. 0,5 est idéal, 1 signifie séparables."""
    n, m = rg.shape
    d = torch.cat((torch.cat((rr, rg), 1), torch.cat((rg.T, gg), 1)))
    d = d.clone().fill_diagonal_(float('inf'))
    classe = torch.arange(n + m) >= n
    return (classe[d.argmin(1).cpu()] == classe).float().mean().item()


def diversite(gg):
    """CD moyenne entre deux tirages différents."""
    n = len(gg)
    return (gg.sum() - gg.diagonal().sum()).item() / (n * (n - 1))


def bilan(reels, tirages, rr=None):
    rr = matrice_cd(reels) if rr is None else rr
    gg, rg = matrice_cd(tirages), matrice_cd(reels, tirages)
    return dict(couverture=couverture(rg), mmd_cd=mmd(rg), un_nna=un_nna(rr, gg, rg), diversite=diversite(gg))
