"""Ajouter au plus 28 vues de liaison, uniquement pour la géométrie."""
from pathlib import Path
import json
import numpy as np


def plan_intervalles(rows):
    # Nombre de vues intermédiaires demandé pour chaque transition i -> i+1.
    counts={9:1,13:1,17:1,24:1,25:2,26:4,27:2,46:1,47:3,51:3,52:1,53:2,54:3,55:2,56:1}
    times=np.array([float(r['time_s']) for r in rows])
    if len(times)!=72 or not np.all(np.diff(times)>0):
        raise ValueError('Le manifeste doit contenir 72 instants croissants.')
    result=[]
    for i,n in counts.items():
        a,b=times[i-1:i+1]
        for j in range(1,n+1):
            dt=(b-a)/(n+1)
            result.append((i,j,a+j*dt,dt))
    assert len(result)==28
    return result


def ajouter(video,images,rows):
    import cv2
    cap=cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise ValueError('Vidéo non décodable')
    try:
        fps=cap.get(cv2.CAP_PROP_FPS)
        if fps<5 or not np.isfinite(fps):
            raise ValueError('Cadence vidéo incorrecte')
        w,h=int(rows[0]['width']),int(rows[0]['height'])
        def frame(t):
            cap.set(cv2.CAP_PROP_POS_FRAMES,round(t*fps))
            ok,im=cap.read()
            if not ok:raise ValueError(f'Lecture impossible à {t:.2f} s')
            if abs(im.shape[1]/im.shape[0]-w/h)>.02:
                raise ValueError('Le format de la vidéo ne correspond pas au ZIP.')
            return cv2.resize(im,(w,h),interpolation=cv2.INTER_AREA)
        def thumb(im):
            return cv2.resize(cv2.cvtColor(im,cv2.COLOR_BGR2GRAY),(96,54)).astype(np.float32)
        checks=[]
        for ix in [1,8,19,30,40,48,60,66]:
            r=rows[ix]
            a=thumb(cv2.imread(str(images/r['file'])))
            t=float(r['time_s'])
            checks.append(min(float(np.abs(thumb(frame(t+delta))-a).mean()) for delta in [-1/fps,0,1/fps]))
        if np.median(checks)>14:
            raise ValueError('Les images de contrôle ne correspondent pas. Utiliser la vidéo qui a servi à générer le ZIP.')
        selected=[]
        used={round(float(r['time_s'])*fps) for r in rows}
        for i,j,t,dt in plan_intervalles(rows):
            candidates={}
            for k in (-.23,0,.23):
                num=round((t+k*dt)*fps)
                if num in used or num in candidates:continue
                im=frame(num/fps)
                gray=cv2.cvtColor(im[h//6:5*h//6,w//6:5*w//6],cv2.COLOR_BGR2GRAY)
                candidates[num]=(float(cv2.Laplacian(gray,cv2.CV_64F).var()),im)
            if not candidates:continue
            num=max(candidates,key=lambda key:candidates[key][0])
            used.add(num)
            name=f'liaison_{i:03}_{j:02}.jpg'
            if not cv2.imwrite(str(images/name),candidates[num][1],[cv2.IMWRITE_JPEG_QUALITY,96]):
                raise OSError(name)
            selected.append(dict(file=name,time_s=num/fps,between=[i,i+1]))
        print('Vues de liaison ajoutées',len(selected),'sur 28 possibles')
        return selected
    finally:
        cap.release()


def originaux(carte,rows):
    noms={r['file'] for r in rows}
    return {carte.images[i].name for i in carte.reg_image_ids()} & noms


def separer(sortie,rows,extra):
    path=Path(sortie)
    poses=json.loads((path/'poses.json').read_text())
    keys={r['file'] for r in rows}
    base={k:v for k,v in poses.items() if k in keys}
    auxiliaires={k:v for k,v in poses.items() if k not in keys}
    ref={'vue_%03d.jpg'%i for i in range(1,73) if i<=26 or i>=55}
    bilan=json.loads((path/'bilan.json').read_text())
    bilan.update(vues_alignees=len(base),liaisons_alignees=len(auxiliaires),
                 liaisons_extraites=len(extra),recuperees=sorted(set(base)-ref),
                 perdues=sorted(ref-set(base)),composante_totale=len(poses))
    assert len(base)==bilan['train']+bilan['test']
    for nom,data in [('poses.json',base),('bilan.json',bilan),('liaisons.json',extra),('poses_liaisons.json',auxiliaires)]:
        (path/nom).write_text(json.dumps(data,indent=2),encoding='utf8')
    print('Vues originales alignées',len(base),'/ 72. Première expérience : 44 / 72.')
    print('Vues de test disponibles',bilan['test'],'/ 9.')
    print('Vues récupérées',bilan['recuperees'])
    print('Vues perdues',bilan['perdues'])
    return bilan
