"""Mesures appariées du rendu elliptique, sans apprentissage sur les vues réservées."""
from src.ellipsoides import charger,project,raster
from src.evaluer_scene import scores
import numpy as np
import torch
from pathlib import Path
import time,csv,json,argparse
import matplotlib.pyplot as plt


def read(path):
    with np.load(path) as z:
        return [torch.from_numpy(z[key].copy()) for key in ('xyz','axes','rgb','alpha')]


def render(model,v):
    h,w=v['target'].shape[:2]
    return raster(project(*model,v).numpy(),w,h)[0]


def compress(src,dest):
    xyz,A,rgb,alpha=read(src)
    # Conserver les grandes ellipses du fond même si elles sont peu opaques.
    d=torch.linalg.svdvals(A)
    importance=alpha[:,0]*(d[:,0]*d[:,1]).clamp_min(1e-8).pow(.32)
    keep=torch.sort(torch.topk(importance,len(xyz)-round(.2*len(xyz))).indices).values
    np.savez(dest,xyz=xyz[keep].numpy(),axes=A[keep].numpy(),rgb=rgb[keep].numpy(),alpha=alpha[keep].numpy())


def bench(models,views):
    values={k:[] for k in models}
    for model in models.values():
        for v in views:render(model,v)
    for i in range(8):
        for name in (list(models) if i%2==0 else list(reversed(models))):
            t=time.perf_counter()
            for v in views:render(models[name],v)
            values[name].append(len(views)/(time.perf_counter()-t))
    return values


def plot(data,names,path):
    fig,axes=plt.subplots(len(names),3,figsize=(12,2.22*len(names)),squeeze=False)
    fig.subplots_adjust(left=.05,right=.995,top=.92,bottom=.015,wspace=.018,hspace=.025)
    fig.suptitle('Reconstruction 3D   /   Les cinq vues de test',x=.05,ha='left',color='#104042',weight='bold',size=17)
    for i,title in enumerate(['Photographie','Gaussiennes anisotropes','Modèle allégé']):
        axes[0,i].set_title(title,fontsize=12,color='#21494b')
        for j,key in enumerate(names):
            ax=axes[j,i]
            ax.imshow(data[i,j].clip(0,1))
            ax.set_xticks([])
            ax.set_yticks([])
            for edge in ax.spines.values():edge.set_visible(False)
            if i==0:ax.set_ylabel(key[4:7],rotation=0,labelpad=17,va='center')
    fig.savefig(path,dpi=108)
    plt.close(fig)


def run(capture,align,out):
    torch.set_num_threads(3)
    out=Path(out)
    compress(out/'complet.npz',out/'allege.npz')
    models={key:read(out/(key+'.npz')) for key in ['complet','allege']}
    results={}
    detail=[]
    for W in [256,512]:
        _,train,views,bilan=charger(capture,align,W)
        names=[v['name'] for v in views]
        meta={'vues':names}
        data=[np.stack([v['target'] for v in views])]
        for key,model in models.items():
            imgs=np.stack([render(model,v) for v in views])
            data.append(imgs)
            vals=[]
            for v,img in zip(views,imgs):
                pair=scores(v['target'],img)
                vals.append(pair)
                detail.append([W,key,v['name'],*pair])
            meta[key]=dict(n=len(model[0]),octets=(out/(key+'.npz')).stat().st_size,
                           psnr=float(np.mean(vals,axis=0)[0]),ssim=float(np.mean(vals,axis=0)[1]))
            print(W,key,meta[key],flush=True)
        arr=np.stack(data)
        np.save(out/f'images_{W}.npy',arr)
        plot(arr,names,out/f'comparaison_{W}.png')
        for key,samples in bench(models,views).items():
            meta[key].update(fps_median=float(np.median(samples)),series=samples)
        results[str(W)]=meta
    with (out/'par_vue.csv').open('w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['largeur','version','vue','psnr_db','ssim'])
        writer.writerows(detail)
    (out/'mesures.json').write_text(json.dumps(results,indent=2))
    return results


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('capture')
    p.add_argument('alignement')
    p.add_argument('--out',default='outputs/dense')
    a=p.parse_args()
    run(a.capture,a.alignement,a.out)
