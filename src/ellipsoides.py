"""Projection perspective de gaussiennes à covariance 3D complète, entraînement CPU."""
import ctypes as C
import sys,time,json,argparse
from pathlib import Path
from functools import lru_cache
import torch
import numpy as np
from scipy.spatial import cKDTree
from src.splat import charger,init,projection

@lru_cache
def library():
    path=Path(__file__).resolve().parents[1]/'outputs'/'native'/('raster.dll' if sys.platform=='win32' else 'raster.so')
    fn=C.CDLL(str(path)).splat
    fn.argtypes=[C.c_int]*3+[C.c_void_p]*4
    fn.restype=C.c_float
    return fn


def raster(p,W,H,target=None):
    p=np.ascontiguousarray(p,dtype='f')
    assert p.ndim==2 and p.shape[1]==10 and np.isfinite(p).all() and W>0 and H>0
    img=np.empty((H,W,3),'f')
    grad=None
    if target is not None:
        target=np.ascontiguousarray(target,dtype='f')
        assert target.shape==img.shape
        grad=np.empty_like(p)
    ptr=lambda a:None if a is None else a.ctypes.data
    loss=library()(W,H,len(p),ptr(p),ptr(target),ptr(img),ptr(grad))
    return img,loss,grad


def project(points,axes,colors,opacity,v):
    M=torch.as_tensor(v['pose'][:3],dtype=torch.float32)
    R=M[:,:3]
    cam=points@R.T+M[:,3]
    z=cam[:,2:3].clamp_min(.1)
    uv=cam[:,:2]/z
    f=float(v['K'][0,0])
    xy=uv*f+torch.tensor(v['K'][:2,2]-.5,dtype=torch.float32)
    # La matrice A code les trois axes. La covariance est A A^T.
    J=(R[:2]-uv[:,:,None]*R[2])*(f/z[:,:,None])
    B=J@axes
    a,b=B[:,0],B[:,1]
    screen=torch.stack(((a*a).sum(1)+.20,(a*b).sum(1),(b*b).sum(1)+.20),1)
    return torch.cat([xy,screen,colors,opacity,cam[:,2:3]],1)


def initial(xyz,train):
    rgb=init(xyz,train)[:,:3].numpy()
    d=cKDTree(xyz).query(xyz,k=5)[0][:,1:].mean(1)
    scales=np.clip(.85*d,.012,.50)
    # Compléter les zones peu texturées à partir des profondeurs locales du nuage.
    pts=[xyz];cols=[rgb];sizes=[scales]
    for v in train[::5]:
        h,w=v['target'].shape[:2]
        uv,z=projection(xyz,v)
        vis=z>.5
        y,x=np.mgrid[5:h:11,5:w:11]
        grid=np.column_stack([x.ravel(),y.ravel()])
        dist,idx=cKDTree(uv[vis]).query(grid,k=6)
        take=dist[:,0]>3.
        g=grid[take]
        depth=np.median(z[vis][idx[take]],axis=1)
        dirs=np.column_stack((g+.5,np.ones(len(g))))@np.linalg.inv(v['K']).T
        pts.append((dirs*depth[:,None]-v['pose'][:3,3])@v['pose'][:3,:3])
        c=v['target'][g[:,1],g[:,0]].clip(.02,.98)
        cols.append(np.log(c/(1-c)))
        sizes.append(depth*8/v['K'][0,0])
    scale=torch.tensor(np.concatenate(sizes),dtype=torch.float32)
    return [torch.tensor(np.concatenate(pts),dtype=torch.float32),
            scale[:,None,None]*torch.eye(3)[None],
            torch.tensor(np.concatenate(cols),dtype=torch.float32),
            torch.full((len(scale),1),-1.5)]


def params(P):
    return [P[0],P[1],P[2].sigmoid(),P[3].sigmoid().clamp_max(.995)]


def refine(P,scores):
    x,A,c,o=[v.detach() for v in P]
    valid=(o[:,0].sigmoid()>.03)&(scores>0)
    x,A,c,o,scores=[v[valid] for v in (x,A,c,o,scores)]
    top=torch.topk(scores,max(1,int(len(scores)*.47))).indices
    # Séparation des ellipsoïdes le long de leur axe principal.
    u,d,_=torch.linalg.svd(A[top])
    delta=u[:,:,0]*d[:,0:1]*.56
    extra=x[top]+delta
    x[top]-=delta
    A[top]*=.74
    o[top]-=.18
    return [torch.cat((x,extra))]+[torch.cat((v,v[top])) for v in [A,c,o]]


def save(P,path):
    with torch.no_grad():
        np.savez(path,**{key:t.numpy() for key,t in zip(('xyz','axes','rgb','alpha'),params(P))})


def train(capture,alignement,out,stages=(260,260,280,400),widths=(256,320,384,512)):
    torch.set_num_threads(3)
    torch.manual_seed(14)
    rng=np.random.default_rng(14)
    out=Path(out)
    out.mkdir(exist_ok=True,parents=True)
    start=time.perf_counter()
    hist=[]
    for stage,(W,nsteps) in enumerate(zip(widths,stages)):
        xyz,views,_,b=charger(capture,alignement,W)
        if not stage:P=initial(xyz,views)
        P=[torch.nn.Parameter(v) for v in P]
        rates=np.array([.004,.0022,.055,.063])*[1.,.75,.52,.36][stage]
        opt=torch.optim.Adam([dict(params=[v],lr=rate) for v,rate in zip(P,rates)])
        score=torch.zeros(len(P[0]))
        print('phase',stage+1,'width',W,'gaussians',len(score),flush=True)
        for it in range(nsteps):
            if it%len(views)==0:order=rng.permutation(len(views))
            v=views[order[it%len(views)]]
            target=v['target']
            opt.zero_grad(set_to_none=True)
            projected=project(*params(P),v)
            img,loss,grad=raster(projected.detach().numpy(),W,len(target),target)
            grad=torch.from_numpy(grad)
            score+=torch.linalg.norm(grad[:,:2],dim=1)
            projected.backward(grad)
            for group,base in zip(opt.param_groups,rates):
                group['lr']=base*(1-.78*it/nsteps)
            opt.step()
            with torch.no_grad():
                P[1].clamp_(-.6,.6)
                P[3].clamp_(-8,5.1)
            hist.append([stage+1,it+1,len(score),W,loss])
            if it%80==0 or it+1==nsteps:
                print(it+1,round(loss,5),round(time.perf_counter()-start,1),'sec',flush=True)
        save(P,out/f'phase{stage+1}.npz')
        if stage+1<len(stages):P=refine(P,score)
    save(P,out/'complet.npz')
    np.savetxt(out/'pertes.csv',hist,delimiter=',',header='phase,iteration,N,width,loss',comments='')
    (out/'entrainement.json').write_text(json.dumps(dict(stages=stages,widths=widths,seconds=time.perf_counter()-start,
        split_train=[v['name'] for v in views],torch=str(torch.__version__)),indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('capture')
    p.add_argument('alignement')
    p.add_argument('--out',default='outputs/dense')
    args=p.parse_args()
    train(args.capture,args.alignement,args.out)
