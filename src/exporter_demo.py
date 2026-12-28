"""Assembler demo/index.html : décodeurs en demi-précision, prior latent et mesures réelles.

python -m src.exporter_demo outputs/generation/NOM_g42
"""
from pathlib import Path
import argparse
import base64
import csv
import json
import numpy as np
import torch

from src.comparer_generation import premiere_version
from src.generateur import charger, lire
from src.prior import ajuster


def poids(decoder):
    couches = [m for m in decoder if isinstance(m, torch.nn.Linear)]
    plat = np.concatenate([np.concatenate((c.weight.detach().numpy().ravel(), c.bias.detach().numpy())) for c in couches])
    return dict(tailles=[couches[0].in_features]+[c.out_features for c in couches],
                poids=base64.b64encode(plat.astype('<f2').tobytes()).decode())


def exporter(dossier, resultats, compression, npz, sortie):
    v2 = charger(dossier)
    prior = ajuster(v2, *lire(npz))
    ev = json.loads((Path(resultats)/'evaluation_test.json').read_text(encoding='utf8'))
    assert ev['v2'] == ev['entrainements'][Path(dossier).name], 'La démo doit utiliser le modèle évalué.'
    with Path(compression).open() as f:
        courbe = [{k: (v if k == 'format' else float(v)) for k, v in r.items()} for r in csv.DictReader(f)]
    moy = lambda r, s: 100*np.mean([r[c][s]['couverture'][0] for c in r])
    essais = list(ev['entrainements'].values())
    bilan = {nom: 100*np.mean([e[nom]['prior_appris']['couverture'][0] for e in essais])
             for nom in ev['v2']}
    f16 = next(r for r in courbe if r['format'] == 'float16' and r['elagage_pct'] == 0)
    chiffres = [
        [f"{moy(ev['v1'], 'prior_normal'):.0f} % → {np.mean(list(bilan.values())):.0f} %", 'Couverture moyenne des deux classes'],
        ['44 / 72', 'Vues alignées par COLMAP'],
        [f"−{f16['reduction_pct']:.0f} %", 'Taille du fichier en 16 bits'],
        [f"{f16['psnr_db']:.2f} dB".replace('.', ','), "PSNR sur cinq vues réservées"]]
    # Réutiliser le rendu de la visionneuse sans publier les photos d’entrée.
    scene = Path(sortie).with_name('reconstruction.html')
    apercu = None
    if scene.is_file():
        contenu = scene.read_text(encoding='utf8').partition('const data=')[2]
        if contenu.startswith('{'):
            apercu = json.JSONDecoder().raw_decode(contenu)[0]['frames']['complet'][0]
    donnees = dict(
        v1=poids(premiere_version().decoder), v2=poids(v2.decoder),
        prior=[dict(poids=prior[k]['poids'].tolist(), moyennes=np.round(prior[k]['moyennes'], 5).tolist(),
                    racines=np.round(prior[k]['racines'], 5).tolist()) for k in (0, 1)],
        evaluation=dict(v1=ev['v1'], v2=ev['v2'], bilan=bilan, nombre=len(essais)),
        compression=courbe, chiffres=chiffres, apercu=apercu)
    html = Path('src/demo.html').read_text(encoding='utf8')
    Path(sortie).write_text(html.replace('__DONNEES__', json.dumps(donnees, ensure_ascii=False, separators=(',', ':'))), encoding='utf8')
    print(sortie, Path(sortie).stat().st_size)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('dossier')
    p.add_argument('--resultats', default='results/generation')
    p.add_argument('--compression', default='results/compression/courbe.csv')
    p.add_argument('--npz', default='outputs/ModelNet10/modelnet600.npz')
    p.add_argument('--sortie', default='demo/index.html')
    a = p.parse_args()
    exporter(a.dossier, a.resultats, a.compression, a.npz, a.sortie)
