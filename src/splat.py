"""Gaussian Splatting isotrope, centres fixes, composition alpha par profondeur."""
import numpy as np, torch, io, json, csv, time, zipfile
from pathlib import Path
from PIL import Image
from scipy.spatial import cKDTree
from scipy.ndimage import gaussian_filter

def charger(capture,alignement,W=256):
    with zipfile.ZipFile(alignement) as z:
        p=json.loads(z.read('poses.json'))
        b=json.loads(z.read('bilan.json'))
        rows=list(csv.DictReader(io.StringIO(z.read('vues.csv').decode())))
        header,raw=z.read('nuage.ply').split(b'end_header\n',1)
        assert b'binary_little_endian' in header
        # Ignorer les couleurs du PLY, obtenues avec toutes les vues.
        xyz=np.frombuffer(raw,dtype=[('xyz','<f4',3),('ignore','V3')])['xyz'].copy()
        assert len(xyz)==b['points_3d']
    vues=[]
    with zipfile.ZipFile(capture) as z:
        orig=list(csv.DictReader(io.StringIO(z.read('vues.csv').decode())))
        assert len(orig)==len(rows) and all(i.items()<=j.items() for i,j in zip(orig,rows))
        for r in rows:
            name=r['file']
            if name not in p:continue
            c=p[name]
            assert c['modele']=='SIMPLE_PINHOLE'
            H=round(W*c['hauteur']/c['largeur'])
            K=np.diag([W/c['largeur'],H/c['hauteur'],1])@np.array(c['K'])
            with Image.open(io.BytesIO(z.read('images/'+name))) as im:
                target=np.asarray(im.convert('RGB').resize((W,H),Image.Resampling.LANCZOS),dtype=np.float32)/255
            vues.append(dict(name=name,split=r['split'],pose=np.array(c['w2c']),K=K,target=target))
    train,test=([v for v in vues if v['split']==s] for s in ['train','test'])
    assert len(train)==b['train'] and len(test)==b['test']>0
    return xyz,train,test,b

def projection(xyz,v):
    M=v['pose']
    cam=xyz@M[:3,:3].T+M[:3,3]
    z=cam[:,2]
    uv=(cam@v['K'].T)[:,:2]/np.maximum(z[:,None],1e-6)-.5
    return uv,z

def init(xyz,train):
    h,w=train[0]['target'].shape[:2]
    colors=np.full((len(train),len(xyz),3),np.nan,np.float32)
    for i,v in enumerate(train):
        uv,z=projection(xyz,v)
        x,y=np.rint(uv).astype(int).T
        ok=(x>=0)&(y>=0)&(x<w)&(y<h)&(z>.01)
        colors[i,ok]=v['target'][y[ok],x[ok]]
    colors[0,np.isnan(colors[:,:,0]).all(0)]=.5
    rgb=np.nanmedian(colors,axis=0).clip(.02,.98)
    d=cKDTree(xyz).query(xyz,k=5)[0][:,1:].mean(1)
    rad=np.clip(d*1.4,np.median(d)*.4,np.median(d)*6)
    return torch.tensor(np.column_stack([np.log(rgb/(1-rgb)),np.log(rad),np.zeros(len(xyz))]),dtype=torch.float32)

def proj(xyz,v,k):
    h,w=v['target'].shape[:2]
    uv,z=projection(xyz,v)
    ok=np.flatnonzero(z>.01)
    y,x=np.indices((h,w))
    d,j=cKDTree(uv[ok]).query(np.column_stack([x.ravel(),y.ravel()]),k=k)
    ids=ok[j]
    order=np.argsort(z[ids],axis=1)
    ids=np.take_along_axis(ids,order,axis=1)
    d=np.take_along_axis(d,order,axis=1)
    # Le rayon projeté est approximé par f * rayon / profondeur.
    q=.5*(d*z[ids]/v['K'][0,0])**2
    return torch.from_numpy(ids.astype(np.int32)),torch.from_numpy(q.astype(np.float32))

def compose(param,ids,q):
    p=param[ids.long()]
    a=torch.sigmoid(p[:,:,4])*torch.exp(-q*torch.exp(-2*p[:,:,3]))
    t=torch.cumprod(1-a.clamp(max=.999),dim=1)
    weights=a*torch.cat([torch.ones_like(t[:,:1]),t[:,:-1]],dim=1)
    return (weights[:,:,None]*torch.sigmoid(p[:,:,:3])).sum(1)

def fit(xyz,train,steps=1200,k=16,batch=4096,device='cpu'):
    torch.manual_seed(42)
    rng=np.random.default_rng(42)
    param=torch.nn.Parameter(init(xyz,train).to(device))
    optim=torch.optim.Adam([param],lr=.045)
    cache=[(*proj(xyz,v,k),torch.from_numpy(v['target'].reshape(-1,3))) for v in train]
    hist=[]
    for i in range(steps):
        if i%len(train)==0:order=rng.permutation(len(train))
        ids,q,target=cache[order[i%len(train)]]
        subset=torch.randint(len(ids),(batch,))
        pred=compose(param,ids[subset].to(device),q[subset].to(device))
        err=pred-target[subset].to(device)
        loss=err.abs().mean()+.5*err.square().mean()
        optim.zero_grad(set_to_none=True)
        loss.backward()
        optim.step()
        if i==int(.75*steps):optim.param_groups[0]['lr']=.012
        if (i+1)%100==0 or i==0:
            hist.append([i+1,loss.item()])
            print(i+1,round(loss.item(),5),flush=True)
    return param.detach().cpu(),hist

def train_run(capture,alignement,out,steps=1200,k=16,W=256,device='cpu'):
    torch.set_num_threads(min(4,torch.get_num_threads()))
    out=Path(out)
    out.mkdir(exist_ok=True,parents=True)
    xyz,train,test,b=charger(capture,alignement,W)
    print(len(xyz),len(train),len(test),flush=True)
    start=time.perf_counter()
    param,hist=fit(xyz,train,steps,k,device=device)
    meta=dict(train_s=time.perf_counter()-start,steps=steps,k=k,W=W,device=device,torch=str(torch.__version__),alignment=b)
    (out/'config.json').write_text(json.dumps(meta,indent=2))
    np.savetxt(out/'loss.csv',hist,delimiter=',',header='iteration,perte_lot',comments='')
    keep=np.sort(np.argsort(param[:,4].numpy())[round(.2*len(xyz)):])
    for name,idx in [('complet',np.arange(len(xyz))),('allege',keep)]:
        np.savez(out/(name+'.npz'),xyz=xyz[idx],param=param[idx].numpy())
