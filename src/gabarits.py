"""Jeu procédural autonome pour tester la génération avant ModelNet10."""
import numpy as np


def furniture(label, rng, count=1024):
    w = rng.uniform(.85,1.15) if label == 0 else rng.uniform(1.9,2.6)
    d,h = rng.uniform(.86,1.12), rng.uniform(.78,1.12) if label == 0 else rng.uniform(.45,.7)
    t = rng.uniform(.09,.16) if label == 0 else rng.uniform(.29,.4)
    leg = rng.uniform(.66,.86) if label == 0 else rng.uniform(.08,.16)
    back = rng.uniform(.08,.14) if label == 0 else rng.uniform(.16,.25)
    blocks = [((0,0,-t/2),(w,d,t)), ((0,(d-back)/2,h/2),(w,back,h))]
    for sign in (-1,1):
        if label == 1:
            blocks.append(((sign*(w/2-.1),0,.15),(.2,d,.3)))
        for side in (-1,1):
            blocks.append(((sign*(w/2-.085),side*(d/2-.085),-t-leg/2),(.1,.1,leg)))
    center, dims = np.asarray(blocks).transpose(1,0,2)
    areas = (dims.prod(axis=1,keepdims=True)/dims).ravel()
    idx, axis = divmod(rng.choice(len(areas),count,p=areas/areas.sum()),3)
    u = rng.uniform(-.5,.5,(count,3))
    u[np.arange(count),axis] = rng.choice([-.5,.5],count)
    xyz = center[idx] + u*dims[idx]
    xyz -= xyz.mean(axis=0)
    return (xyz/np.linalg.norm(xyz,axis=1).max()).astype('float32')


def procedural(seed=42):
    rng = np.random.default_rng(seed)
    y = np.repeat([0,1],300)
    split = np.array((['train']*225+['val']*25+['test']*50)*2)
    return np.stack([furniture(k,rng) for k in y]), y, split
