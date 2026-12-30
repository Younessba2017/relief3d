"""Courbe taille/qualité de la scène : élagage, quantification float16 et combinaison des deux.

python -m src.compression chemin/Relief3D_72_vues.zip chemin/Relief3D_alignement.zip
"""
from pathlib import Path
import argparse
import csv
import numpy as np
import torch

from src.ellipsoides import charger, project, raster
from src.evaluer_scene import scores
from src.qualite import read

CLES = ('xyz', 'axes', 'rgb', 'alpha')


def elaguer(modele, part):
    """Retirer une part des gaussiennes selon la même importance que src/qualite.py."""
    xyz, A, rgb, alpha = modele
    d = torch.linalg.svdvals(A)
    importance = alpha[:, 0]*(d[:, 0]*d[:, 1]).clamp_min(1e-8).pow(.32)
    garde = torch.sort(torch.topk(importance, len(xyz)-round(part*len(xyz))).indices).values
    return [v[garde] for v in modele]


def ecrire(modele, chemin, type_):
    np.savez(chemin, **{c: v.numpy().astype(type_) for c, v in zip(CLES, modele)})


def etudier(capture, alignement, source, sortie, W=512):
    return etudier_vues(source, sortie, charger(capture, alignement, W)[2])


def etudier_vues(source, sortie, vues):
    """Appliquer le même protocole aux photos originales ou aux références de la démo."""
    sortie = Path(sortie)
    sortie.mkdir(parents=True, exist_ok=True)
    complet = read(source)
    W = vues[0]['target'].shape[1]
    reference, lignes = Path(source).stat().st_size, []
    for part in (0, .1, .2, .3, .5):
        m = elaguer(complet, part) if part else complet
        for type_ in ('float32', 'float16'):
            chemin = sortie/f'elague{round(100*part):02}_{type_}.npz'
            ecrire(m, chemin, type_)
            relu = [v.float() for v in read(chemin)]
            notes = [scores(v['target'], raster(project(*relu, v).numpy(), W, len(v['target']))[0]) for v in vues]
            psnr, ssim = np.mean(notes, 0)
            octets = chemin.stat().st_size
            lignes.append([round(100*part), type_, len(m[0]), octets, 100*(1-octets/reference), psnr, ssim])
            print(*lignes[-1], flush=True)
    with (sortie/'courbe.csv').open('w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['elagage_pct', 'format', 'gaussiennes', 'octets', 'reduction_pct', 'psnr_db', 'ssim'])
        w.writerows(lignes)
    return lignes


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('capture')
    p.add_argument('alignement')
    p.add_argument('--source', default='outputs/dense/complet.npz')
    p.add_argument('--sortie', default='outputs/compression')
    a = p.parse_args()
    torch.set_num_threads(3)
    etudier(a.capture, a.alignement, a.source, a.sortie)
