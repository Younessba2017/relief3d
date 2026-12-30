"""Recalculer la courbe de compression ou réentraîner la scène de la chaussure."""
import argparse
import base64
import hashlib
import io
import json
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image


RACINE = Path(__file__).resolve().parents[1]
ARCHIVES = {
    'Relief3D_72_vues.zip': 'fca8f853604a3676668d010418e12910a41b8d9188a6ab569535b5b2317bd9e5',
    'Relief3D_alignement.zip': '6a2b5bef0772d05fba10a9aac0016a45dceeec0c0b0bdd58cbbae027dce6bbcf',
}


def verifier_archives(dossier):
    chemins = []
    for nom, empreinte in ARCHIVES.items():
        chemin = dossier / nom
        if not chemin.is_file():
            raise FileNotFoundError(f'Archive manquante — {chemin}')
        with chemin.open('rb') as fichier:
            sha = hashlib.sha256()
            for bloc in iter(lambda: fichier.read(1024 * 1024), b''):
                sha.update(bloc)
        if sha.hexdigest() != empreinte:
            raise ValueError(f'{nom} diffère de l’archive de référence (SHA-256).')
        chemins.append(chemin)
    return chemins


def lire_demo():
    """Décoder les données exportées par src.exporter_scene sans exécuter de JavaScript."""
    html = (RACINE / 'demo/reconstruction.html').read_text(encoding='utf8')
    donnees, _ = json.JSONDecoder().raw_decode(html.partition('const data=')[2])
    poses = json.loads((RACINE / 'configs/poses_test.json').read_text(encoding='utf8'))
    noms = donnees['metrics']['vues']
    if sorted(noms) != sorted(poses) or len(noms) != len(donnees['photos']):
        raise ValueError('Les vues de la démo et les poses de test ne correspondent plus.')
    vues = []
    for nom, image in zip(noms, donnees['photos']):
        contenu = base64.b64decode(image.split(',', 1)[1], validate=True)
        with Image.open(io.BytesIO(contenu)) as photo:
            w, h = photo.size
            cible = np.asarray(photo.convert('RGB'), dtype=np.float32) / 255
        f = donnees['focal'] * w
        K = np.array([[f, 0, w/2], [0, f, h/2], [0, 0, 1]])
        vues.append(dict(name=nom, pose=np.array(poses[nom]), K=K, target=cible))
    brut = base64.b64decode(donnees['complet'], validate=True)
    points = np.frombuffer(brut, dtype='<f4').reshape(-1, 16)
    if len(points) != donnees['metrics']['complet']['n'] or not np.isfinite(points).all():
        raise ValueError('Paramètres de scène invalides.')
    modele = dict(xyz=points[:, :3], axes=points[:, 3:12].reshape(-1, 3, 3),
                  rgb=points[:, 12:15], alpha=points[:, 15:16])
    return modele, vues


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--archives', type=Path, help='Dossier des deux ZIP originaux pour utiliser les photos de référence')
    p.add_argument('--reentrainer', action='store_true', help='Relancer les quatre phases depuis les poses COLMAP')
    args = p.parse_args()
    if args.reentrainer and not args.archives:
        p.error('Le réentraînement nécessite --archives DOSSIER.')
    try:
        paire = verifier_archives(args.archives) if args.archives else None
    except (OSError, ValueError) as erreur:
        p.error(str(erreur))

    import torch
    from src.compression import etudier, etudier_vues
    from src.ellipsoides import train
    from src.qualite import run

    torch.set_num_threads(3)
    base = RACINE / 'outputs'
    base.mkdir(exist_ok=True)
    mode = 'entrainement' if args.reentrainer else ('original' if paire else 'demo')
    dossier = Path(tempfile.mkdtemp(dir=base, prefix=mode + '_'))
    print('Dossier de calcul', dossier, flush=True)
    source, sortie = dossier / 'complet.npz', dossier / 'compression'
    if args.reentrainer:
        print('Archives vérifiées. Réentraînement depuis les poses COLMAP.', flush=True)
        train(*paire, dossier)
        run(*paire, dossier)
        etudier(*paire, source, sortie)
    else:
        modele, vues = lire_demo()
        np.savez(source, **modele)
        if paire:
            print('Évaluation sur les cinq photos de référence des archives.', flush=True)
            etudier(*paire, source, sortie)
        else:
            print('Modèle déjà entraîné, références JPEG de la démo. Scores approximatifs.', flush=True)
            etudier_vues(source, sortie, vues)
    print('Résultats', sortie / 'courbe.csv')


if __name__ == '__main__':
    main()
