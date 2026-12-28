"""Prior latent appris : un mélange gaussien par classe, ajusté sur les codes du train.

Le nombre de composantes et le type de covariance sont choisis par la log-vraisemblance
des codes de validation. Aucun objet de test n'intervient.
"""
import numpy as np
import torch
from sklearn.mixture import GaussianMixture


def ajuster(model, X, y, split, graine=0):
    x, labels = torch.as_tensor(X, dtype=torch.float32), torch.as_tensor(y, dtype=torch.long)
    with torch.no_grad():
        mu, logv = model.encode(x, labels)
    mu, var = mu.double().numpy(), logv.double().exp().numpy()
    prior = {}
    for k in (0, 1):
        tr, va = (y == k) & (split == 'train'), (y == k) & (split == 'val')
        candidats = []
        for forme in ('diag', 'full'):
            for n in (1, 2, 4, 8):
                for reg in (1e-3, 1e-2, 1e-1):
                    g = GaussianMixture(n, covariance_type=forme, reg_covar=reg, random_state=graine, n_init=2).fit(mu[tr])
                    candidats.append((g.score(mu[va]), forme, n, reg, g))
        score, forme, n, reg, g = max(candidats, key=lambda c: c[0])
        cov = np.stack([np.diag(c) for c in g.covariances_]) if forme == 'diag' else g.covariances_
        # Ajouter la variance moyenne de l'encodeur : le décodeur a appris avec ce bruit.
        cov = cov + np.diag(var[tr].mean(0))
        prior[k] = dict(poids=g.weights_, moyennes=g.means_, racines=np.linalg.cholesky(cov),
                        choix=dict(covariance=forme, composantes=n, regularisation=reg, log_vraisemblance_val=float(score)))
    return prior


def tirer(prior, k, n, rng):
    p = prior[k]
    c = rng.choice(len(p['poids']), n, p=p['poids']/p['poids'].sum())
    z = p['moyennes'][c]+np.einsum('nij,nj->ni', p['racines'][c], rng.standard_normal((n, p['moyennes'].shape[1])))
    return torch.as_tensor(z, dtype=torch.float32)
