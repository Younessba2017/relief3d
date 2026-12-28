"""Créer une page autonome contenant les paramètres et le banc de comparaison."""
from pathlib import Path
import numpy as np
import base64,json,csv,io,argparse
from PIL import Image


def model(path):
    with np.load(path) as m:
        a=np.column_stack([m[key].reshape(len(m['xyz']),-1) for key in ('xyz','axes','rgb','alpha')])
    assert a.shape[1]==16 and np.isfinite(a).all()
    return base64.b64encode(a.astype('<f4').tobytes()).decode()


def images(seq):
    for img in seq:
        b=io.BytesIO()
        Image.fromarray(np.rint(img.clip(0,1)*255).astype(np.uint8)).save(b,'JPEG',quality=97,subsampling=0)
        yield 'data:image/jpeg;base64,'+base64.b64encode(b.getvalue()).decode()


def export(out,init,dest):
    res=json.loads((out/'mesures.json').read_text())['512']
    with (out/'par_vue.csv').open() as f:
        rows=list(csv.DictReader(f))
    arr=np.load(out/'images_512.npy')
    if init.is_file():
        baseline=json.loads(init.read_text())
        assert baseline['vues']==res['vues']
        old=baseline['images']
    else:
        old=list(images(np.load(init/'comparaison.npy')[1]))
        assert json.loads((init/'metriques.json').read_text())['test']==res['vues']
    d=dict(metrics=res,names=[x[4:7] for x in res['vues']],focal=910.0906105399057/1024,
           photos=list(images(arr[0])),initial=old,frames={},scores={})
    for i,key in enumerate(['complet','allege'],1):
        d[key]=model(out/(key+'.npz'))
        d['frames'][key]=list(images(arr[i]))
        vals={r['vue']:[float(r['psnr_db']),float(r['ssim'])] for r in rows if r['largeur']=='512' and r['version']==key}
        d['scores'][key]=[vals[name] for name in res['vues']]
    template=Path('src/explorer.html').read_text(encoding='utf8')
    dest.write_text(template.replace('__RELIEF_DATA__',json.dumps(d,separators=(',',':'))),encoding='utf8')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,default=Path('outputs/dense'))
    p.add_argument('--initial',type=Path,default=Path('outputs/chaussure'))
    p.add_argument('--dest',type=Path,default=Path('demo/reconstruction.html'))
    args=p.parse_args()
    export(args.out,args.initial,args.dest)
