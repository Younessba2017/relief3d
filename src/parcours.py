"""Rendu d'une trajectoire 3D et export WebM à images VP8 indépendantes."""
import math,struct,io
from pathlib import Path
from PIL import Image
import torch
import numpy as np
from src.qualite import read
from src.ellipsoides import project,raster


def block(key,data):
    n=len(data)
    k=max(1,(n+1).bit_length()//7+1)
    return bytes.fromhex(key)+((1<<(7*k))+n).to_bytes(k,'big')+data


def uint(key,n):
    return block(key,n.to_bytes(max(1,(n.bit_length()+7)//8),'big'))


def webm(frames,width,height,fps):
    head=block('1a45dfa3',uint('4286',1)+uint('42f7',1)+uint('42f2',4)+uint('42f3',8)+
               block('4282',b'webm')+uint('4287',2)+uint('4285',2))
    info=block('1549a966',uint('2ad7b1',1000000)+block('4d80',b'Relief3D')+
               block('5741',b'Relief3D')+block('4489',struct.pack('>d',1000*len(frames)/fps)))
    video=block('e0',uint('b0',width)+uint('ba',height))
    track=block('1654ae6b',block('ae',uint('d7',1)+uint('73c5',1)+uint('83',1)+uint('9c',0)+
                block('86',b'V_VP8')+uint('23e383',round(1e9/fps))+video))
    parts=[info,track]
    cues=[]
    for i in range(0,len(frames),fps):
        t=round(1000*i/fps)
        offset=sum(map(len,parts))
        cues.append(block('bb',uint('b3',t)+block('b7',uint('f7',1)+uint('f1',offset))))
        packets=[block('a3',struct.pack('>BhB',129,round(1000*j/fps),128)+f) for j,f in enumerate(frames[i:i+fps])]
        parts.append(block('1f43b675',uint('e7',t)+b''.join(packets)))
    return head+block('18538067',b''.join(parts)+block('1c53bb6b',b''.join(cues)))


def camera(t,w,h):
    a=math.radians(-9+14*math.cos(t))
    b=math.radians(2+12*math.sin(t-.7))
    c,s,v,r=math.cos(a),math.sin(a),math.cos(b),math.sin(b)
    R=np.array([[c,0,s],[s*r,v,-c*r],[-s*v,r,c*v]])
    T=np.array([0,0,10.28])-R@np.array([1.74,1.,7.56])
    f=w*910.0906105399057/1024
    return dict(pose=np.column_stack((R,T)),K=np.array([[f,0,w/2],[0,f,h/2],[0,0,1]]))


def video(w=640,h=360,fps=24,seconds=12):
    torch.set_num_threads(3)
    model=read(Path('outputs/dense/complet.npz'))
    frames=[]
    for i in range(fps*seconds):
        v=camera(2*math.pi*i/(fps*seconds),w,h)
        img=raster(project(*model,v).numpy(),w,h)[0]
        buf=io.BytesIO()
        Image.fromarray(np.rint(img.clip(0,1)*255).astype(np.uint8)).save(buf,'WEBP',quality=87,method=3)
        data=buf.getvalue()
        assert data[12:16]==b'VP8 '
        frames.append(data[20:20+int.from_bytes(data[16:20],'little')])
        if i%48==0:print(i,flush=True)
    dest=Path('demo/parcours.webm')
    dest.write_bytes(webm(frames,w,h,fps))
    print(dest,dest.stat().st_size)


if __name__=='__main__':
    video()
