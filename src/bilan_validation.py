"""Résumer la comparaison des réglages : tableau de validation et courbes d'apprentissage."""
from pathlib import Path
import csv
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def lancer(racine='outputs/generation', sortie='results/generation', graine=42):
    racine, sortie = Path(racine), Path(sortie)
    essais = json.loads(Path('configs/generation.json').read_text(encoding='utf8'))['essais']
    lignes = []
    for e in essais:
        r = json.loads((racine/f'{e}_g{graine}'/'evaluation_val.json').read_text(encoding='utf8'))
        for classe, v in r.items():
            lignes.append([essais[e]['beta'], classe, v['latent']['kl'], v['latent']['dims_actives'], v['latent']['cd'],
                           v['latent']['cd_code_nul'], *v['prior_normal']['couverture'], *v['prior_appris']['couverture'],
                           v['prior_appris']['un_nna'][0], v['plafond']['couverture'][0]])
    with (sortie/'validation.csv').open('w', encoding='utf8', newline='') as f:
        w = csv.writer(f)
        w.writerow(['beta', 'classe', 'kl', 'dims_actives', 'cd', 'cd_code_nul', 'couverture_prior_normal', 'et',
                    'couverture_prior_appris', 'et', 'un_nna_prior_appris', 'couverture_plafond'])
        w.writerows(lignes)
    # Teintes ordonnées : beta est une grandeur, du plus clair (faible) au plus foncé (fort).
    teintes = ['#0e3d7e', '#2370cd', '#519ced', '#84b9f3']
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for (e, c), teinte in zip(essais.items(), teintes):
        d = np.genfromtxt(racine/f'{e}_g{graine}'/'courbes.csv', delimiter=',', names=True)
        axes[0].plot(d['epoch'], d['val_cd'], color=teinte, lw=1.8)
        axes[1].plot(d['epoch'], d['val_kl'], color=teinte, lw=1.8, label=f"β = {c['beta']:g}")
    axes[0].set(title='Erreur de reconstruction, validation', xlabel='Époque', ylabel='Chamfer', ylim=(.008, .03))
    axes[1].set(title='Information dans le code latent', xlabel='Époque', ylabel='KL (nats), échelle log', yscale='log', ylim=(.2, 900))
    for ax in axes:
        ax.title.set_fontsize(11)
        ax.spines[['top', 'right']].set_visible(False)
        ax.grid(axis='y', color='#e5e9e7', lw=.8)
    axes[1].legend(frameon=False, fontsize=9, ncol=2, loc='upper right')
    fig.tight_layout()
    fig.savefig(sortie/'courbes.png', dpi=140)


if __name__ == '__main__':
    lancer()
