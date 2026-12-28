"""Évaluer les modèles complets et allégés avec les mêmes caméras."""
import json, csv, time
import torch
import numpy as np
from pathlib import Path
from scipy.ndimage import gaussian_filter
from src.splat import charger, proj, compose


@torch.no_grad()
def render(xyz,param,v,k):
    ids,q=proj(xyz,v,k)
    return compose(param,ids,q).numpy().reshape(v['target'].shape)


def scores(x,y):
    x,y=x.astype(float),y.astype(float)
    def blur(a):
        return gaussian_filter(a,sigma=(1.5,1.5,0),truncate=3.5)
    a,b=blur(x),blur(y)
    va,vb,cov=blur(x*x)-a*a,blur(y*y)-b*b,blur(x*y)-a*b
    s=((2*a*b+.01**2)*(2*cov+.03**2))/((a*a+b*b+.01**2)*(va+vb+.03**2))
    return float(-10*np.log10(max(np.mean((x-y)**2),1e-12))),float(s[5:-5,5:-5].mean())


def evaluate(capture,alignement,out):
    torch.set_num_threads(min(4,torch.get_num_threads()))
    out=Path(out)
    meta=json.loads((out/'config.json').read_text())
    _,train,test,b=charger(capture,alignement,meta['W'])
    k=meta['k']
    meta.update(test=[v['name'] for v in test],threads_cpu=torch.get_num_threads(),H=test[0]['target'].shape[0])
    details=[]
    gallery=[np.stack([v['target'] for v in test])]
    models={}
    for name in ['complet','allege']:
        path=out/(name+'.npz')
        with np.load(path) as m:
            xyz,param=m['xyz'],torch.from_numpy(m['param'])
        preds=[render(xyz,param,v,k) for v in test]
        gallery.append(np.stack(preds))
        values=[]
        for v,r in zip(test,preds):
            pair=scores(v['target'],r)
            values.append(pair)
            details.append([name,v['name'],*pair])
        models[name]=(xyz,param)
        meta[name]=dict(gaussiennes=len(xyz),octets=path.stat().st_size,
                        psnr_db=float(np.mean(values,axis=0)[0]),ssim=float(np.mean(values,axis=0)[1]),
                        series_fps=[])
    # Alterner l'ordre de passage pour limiter l'effet de la charge du processeur.
    for i in range(6):
        for name in (list(models) if i%2==0 else list(reversed(models))):
            xyz,param=models[name]
            start=time.perf_counter()
            for v in test:
                render(xyz,param,v,k)
            meta[name]['series_fps'].append(len(test)/(time.perf_counter()-start))
    for name in models:
        meta[name]['fps_cpu']=float(np.median(meta[name]['series_fps']))
        print(name,meta[name],flush=True)
    with (out/'par_vue.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['modele','vue','psnr_db','ssim'])
        w.writerows(details)
    meta['reduction_pct']=100*(1-meta['allege']['octets']/meta['complet']['octets'])
    (out/'metriques.json').write_text(json.dumps(meta,indent=2),encoding='utf8')
    np.save(out/'comparaison.npy',np.array(gallery))
    return meta


def figure(out):
    import matplotlib.pyplot as plt
    out=Path(out)
    data=np.load(out/'comparaison.npy')
    m=json.loads((out/'metriques.json').read_text())
    names=m['test']
    fig,axes=plt.subplots(len(names),3,figsize=(10,1.87*len(names)),squeeze=False)
    fig.subplots_adjust(left=.07,right=.99,top=.90,bottom=.02,wspace=.025,hspace=.04)
    fig.suptitle('Reconstruction de la chaussure sur les vues réservées',x=.07,ha='left',fontsize=16,fontweight='bold')
    for i,title in enumerate(['Image de référence','Modèle complet','Modèle allégé']):
        axes[0,i].set_title(title,fontsize=12)
        for j,key in enumerate(names):
            ax=axes[j,i]
            ax.imshow(data[i,j].clip(0,1))
            ax.set_xticks([])
            ax.set_yticks([])
            for edge in ax.spines.values():edge.set_visible(False)
            if i==0:ax.set_ylabel(key[4:7],rotation=0,labelpad=19,va='center')
    fig.savefig(out/'comparaison.png',dpi=130)
    plt.close(fig)
