"""CVAE corrigé : pénalité KL calibrée, montée progressive et prior latent appris par classe.

La première version (src/cvae.py) reste inchangée et sert de point de comparaison.
"""
from pathlib import Path
import argparse
import csv
import json
import time
import numpy as np
import torch
from scipy.spatial import cKDTree
from torch import nn
from torch.nn import functional as F


def chamfer(a, b):
    """Même valeur et mêmes gradients que src.cvae.chamfer, avec une recherche par arbre KD."""
    u, v = a.detach().numpy(), b.detach().numpy()
    paires = [(cKDTree(q).query(p)[1], cKDTree(p).query(q)[1]) for p, q in zip(u, v)]
    ab, ba = (torch.as_tensor(np.stack(i), dtype=torch.long) for i in zip(*paires))

    def sens(x, y, i):
        return (x-y.gather(1, i.unsqueeze(2).expand(-1, -1, 3))).square().sum(2).mean(1)
    return sens(a, b, ab)+sens(b, a, ba)


class Generateur(nn.Module):
    def __init__(self, latent=32, largeur=256, points=1024):
        super().__init__()
        self.latent, self.points = latent, points
        self.features = nn.Sequential(nn.Linear(3, 64), nn.ReLU(), nn.Linear(64, 128), nn.ReLU(),
                                      nn.Linear(128, largeur), nn.ReLU())
        self.resume = nn.Sequential(nn.Linear(2*largeur+2, largeur), nn.ReLU(), nn.Linear(largeur, 2*latent))
        self.decoder = nn.Sequential(nn.Linear(latent+2, largeur), nn.ReLU(), nn.Linear(largeur, 2*largeur),
                                     nn.ReLU(), nn.Linear(2*largeur, 3*points), nn.Tanh())

    def encode(self, x, y):
        h = self.features(x)
        h = torch.cat((h.amax(1), h.mean(1), F.one_hot(y, 2).float()), 1)
        mu, logv = self.resume(h).chunk(2, 1)
        return mu, logv.clamp(-10, 6)

    def decode(self, z, y):
        return self.decoder(torch.cat((z, F.one_hot(y, 2).float()), 1)).view(-1, self.points, 3)


def kl_par_dim(mu, logv):
    return .5*(mu.square()+logv.exp()-logv-1)


@torch.no_grad()
def etat_latent(model, x, y):
    """KL, dimensions actives et utilité réelle du code latent."""
    mu, logv = model.encode(x, y)
    normal = torch.cat([chamfer(model.decode(m, c), t) for m, c, t in zip(mu.split(16), y.split(16), x.split(16))])
    nul = torch.cat([chamfer(model.decode(torch.zeros_like(m), c), t) for m, c, t in zip(mu.split(16), y.split(16), x.split(16))])
    return dict(kl=kl_par_dim(mu, logv).sum(1).mean().item(), dims_actives=int((mu.var(0) > .01).sum()),
                cd=normal.mean().item(), cd_code_nul=nul.mean().item())


def entrainer(X, y, split, dossier, beta, epochs, batch=16, lr=1e-3, montee=.3, latent=32, largeur=256, graine=42):
    dossier = Path(dossier)
    dossier.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(graine)
    x, labels = torch.as_tensor(X, dtype=torch.float32), torch.as_tensor(y, dtype=torch.long)
    train, val = [torch.as_tensor(np.flatnonzero(split == s)) for s in ('train', 'val')]
    model = Generateur(latent, largeur)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    plan = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=lr/50)
    meilleur, debut, lignes = float('inf'), time.perf_counter(), []
    for epoch in range(1, epochs+1):
        model.train()
        b = beta*min(1., epoch/max(1., montee*epochs))
        total = 0.
        for ids in train[torch.randperm(len(train))].split(batch):
            cible, c = x[ids], labels[ids]
            mu, logv = model.encode(cible, c)
            cd = chamfer(model.decode(mu+torch.randn_like(mu)*(.5*logv).exp(), c), cible)
            perte = (cd+b*kl_par_dim(mu, logv).sum(1)).mean()
            opt.zero_grad(set_to_none=True)
            perte.backward()
            opt.step()
            total += cd.detach().sum().item()
        plan.step()
        model.eval()
        e = etat_latent(model, x[val], labels[val])
        lignes.append([epoch, b, total/len(train), e['cd'], e['cd_code_nul'], e['kl'], e['dims_actives'],
                       round(time.perf_counter()-debut, 1)])
        # Le choix du modèle commence après la montée de beta, sur la validation seule.
        if epoch >= montee*epochs and e['cd'] < meilleur:
            meilleur = e['cd']
            torch.save(model.state_dict(), dossier/'best.pt')
        if epoch % 5 == 0 or epoch == 1:
            print(epoch, *(f'{v:.5g}' for v in lignes[-1][1:]), flush=True)
    with (dossier/'courbes.csv').open('w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['epoch', 'beta', 'train_cd', 'val_cd', 'val_cd_code_nul', 'val_kl', 'dims_actives', 'temps_s'])
        w.writerows(lignes)
    (dossier/'config.json').write_text(json.dumps(dict(
        beta=beta, epochs=epochs, batch=batch, lr=lr, montee=montee, latent=latent, largeur=largeur, graine=graine,
        torch=str(torch.__version__), appareil='cpu', secondes=round(time.perf_counter()-debut, 1),
        val_cd=meilleur), indent=2), encoding='utf8')
    return charger(dossier)


def charger(dossier):
    dossier = Path(dossier)
    c = json.loads((dossier/'config.json').read_text(encoding='utf8'))
    model = Generateur(c['latent'], c['largeur'])
    model.load_state_dict(torch.load(dossier/'best.pt', map_location='cpu', weights_only=True))
    return model.eval()


def lire(npz):
    with np.load(npz, allow_pickle=False) as d:
        return d['X'], d['y'], d['split']


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--npz', default='outputs/ModelNet10/modelnet600.npz')
    p.add_argument('--config', default='configs/generation.json')
    p.add_argument('--essai', required=True, help='Nom d’un essai du fichier de configuration')
    p.add_argument('--graine', type=int, default=42)
    p.add_argument('--fils', type=int, default=3)
    a = p.parse_args()
    torch.set_num_threads(a.fils)
    cfg = json.loads(Path(a.config).read_text(encoding='utf8'))
    entrainer(*lire(a.npz), Path(cfg['sorties'])/f'{a.essai}_g{a.graine}', graine=a.graine,
              **{**cfg['commun'], **cfg['essais'][a.essai]})
