"""Contrôle du ZIP de capture et alignement des vues dans un répertoire neuf."""
from pathlib import Path
import csv
import hashlib
import io
import json
import tempfile
import zipfile
from PIL import Image
import numpy as np


def lire_vues(archive, racine):
    dossier = Path(racine) / 'images'
    dossier.mkdir(parents=True, exist_ok=False)
    tailles, signatures = set(), set()
    with zipfile.ZipFile(archive) as z:
        if sum(info.file_size for info in z.infolist()) > 300_000_000:
            raise ValueError('Archive trop volumineuse pour ce protocole.')
        contenu = z.read('vues.csv')
        lignes = list(csv.DictReader(io.StringIO(contenu.decode('utf-8-sig'))))
        attendus = [f'vue_{i:03}.jpg' for i in range(1,73)]
        if [r['file'] for r in lignes] != attendus:
            raise ValueError('Vérifier les noms et l’ordre dans vues.csv.')
        if [sum(r['split']==s for r in lignes) for s in ('train','test')] != [63,9]:
            raise ValueError('Les 63 vues train et 9 vues test sont requises dans le manifeste.')
        for r in lignes:
            nom = r['file']
            contenu_jpeg = z.read('images/'+nom)
            with Image.open(io.BytesIO(contenu_jpeg)) as im:
                if im.format!='JPEG' or max(im.size)>4096 or im.size!=(int(r['width']),int(r['height'])):
                    raise ValueError(nom+' : format ou taille incohérente')
                im.load()
                tailles.add(im.size)
                signatures.add(hashlib.sha256(im.tobytes()).digest())
            (dossier/nom).write_bytes(contenu_jpeg)
    if len(tailles)!=1 or len(signatures)!=72:
        raise ValueError('Images de tailles différentes ou doublons exacts.')
    print('72 vues distinctes, résolution', tailles.pop(), '— train 63, test 9')
    return dossier, lignes


def aligner(dossier, modele='SIMPLE_PINHOLE'):
    import pycolmap as pc
    essai = Path(tempfile.mkdtemp(prefix='sfm_',dir=dossier.parent))
    db = essai/'images.db'
    sparse = essai/'sparse'
    sparse.mkdir()
    options = pc.ImageReaderOptions()
    options.camera_model = modele
    print('Extraction des points SIFT sur CPU…',flush=True)
    kwargs = dict(camera_mode=pc.CameraMode.SINGLE, reader_options=options, device=pc.Device.cpu)
    if 'camera_model:' in (pc.extract_features.__doc__ or ''):
        kwargs['camera_model'] = modele
    pc.extract_features(str(db),str(dossier),**kwargs)
    print('Recherche des correspondances sur toutes les paires…',flush=True)
    pc.match_exhaustive(str(db),device=pc.Device.cpu)
    print('Estimation des poses et triangulation…',flush=True)
    cartes = pc.incremental_mapping(str(db),str(dossier),str(sparse))
    if not cartes:
        print('Aucun modèle avec', modele)
        return []
    print('Vues alignées par composante :', [m.num_reg_images() for m in cartes.values()])
    return list(cartes.values())


def enregistrer(carte,lignes,destination):
    import pycolmap as pc
    destination = Path(destination)
    destination.mkdir(exist_ok=False)
    modele = destination/'sparse'/'0'
    modele.mkdir(parents=True)
    carte.write(str(modele))
    carte.export_PLY(str(destination/'nuage.ply')) if hasattr(carte,'export_PLY') else carte.export_ply(str(destination/'nuage.ply'))
    poses = {}
    for ident in carte.reg_image_ids():
        im = carte.images[ident]
        pose = im.cam_from_world
        if callable(pose):
            pose = pose()
        matrice = np.eye(4)
        matrice[:3] = np.asarray(pose.matrix())[:3]
        cam = carte.cameras[im.camera_id]
        poses[im.name] = dict(w2c=matrice.tolist(),K=cam.calibration_matrix().tolist(),
                              params=cam.params.tolist(),modele=cam.model.name,
                              largeur=cam.width,hauteur=cam.height)
    (destination/'poses.json').write_text(json.dumps(poses,indent=1),encoding='utf8')
    with (destination/'vues.csv').open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(lignes[0])+['alignee'])
        w.writeheader()
        for r in lignes:
            w.writerow(dict(r,alignee=int(r['file'] in poses)))
    bilan = {'pycolmap':pc.__version__, 'vues_alignees':len(poses),'total':len(lignes),
             'points_3d':carte.num_points3D(),
             'erreur_reprojection_px':round(carte.compute_mean_reprojection_error(),4),
             'vues_absentes':[r['file'] for r in lignes if r['file'] not in poses]}
    for s in ('train','test'):
        bilan[s]=sum(r['split']==s and r['file'] in poses for r in lignes)
    (destination/'bilan.json').write_text(json.dumps(bilan,indent=2),encoding='utf8')
    print(json.dumps(bilan,indent=2))
    if not bilan['test']:
        print('Aucune vue de test alignée. Ne pas calculer de score de généralisation.')
    return bilan
