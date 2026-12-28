from pathlib import Path
import zipfile,io,numpy as np, csv
from PIL import Image
from skimage.feature import SIFT
from scipy.spatial import cKDTree
from skimage.measure import ransac
from skimage.transform import FundamentalMatrixTransform
def get(i):
    with zipfile.ZipFile(archive) as z:
        im=Image.open(io.BytesIO(z.read('images/vue_%03d.jpg'%i))).convert('L')
    s=SIFT(upsampling=1,n_octaves=4,c_dog=.008)
    s.detect_and_extract(np.asarray(im))
    return s.keypoints[:,::-1].astype(float),s.descriptors
def compare(pair):
    i,j=pair
    p,a=features[i-1];q,b=features[j-1]
    d,k=cKDTree(b).query(a,k=2)
    good=(d[:,0]<.76*d[:,1])&(cKDTree(a).query(b)[1][k[:,0]]==np.arange(len(a)))
    p,q=p[good],q[k[good,0]]
    if len(p)<9:return i,j,len(p),0,0
    m,mask=ransac((p,q),FundamentalMatrixTransform,min_samples=8,residual_threshold=1.8,max_trials=150,rng=42)
    if m is None:return i,j,len(p),0,0
    mid=np.all(np.abs(p-[512,288])<[280,165],axis=1)
    return i,j,len(p),int(mask.sum()),int((mid&mask).sum())
if __name__=='__main__':
    from concurrent.futures import ThreadPoolExecutor
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('archive', type=Path)
    archive = parser.parse_args().archive
    Path('results/capture').mkdir(parents=True,exist_ok=True)
    with ThreadPoolExecutor(4) as e:
        features=list(e.map(get,range(1,73)))
        print('features',np.percentile([len(p) for p,a in features],[0,50,100]),flush=True)
        res=list(e.map(compare,[(i,i+1) for i in range(1,72)]))
        print(res,flush=True)
        with open('results/capture/liaisons.csv','w',newline='') as f:
            w=csv.writer(f);w.writerow(['vue_a','vue_b','mutuels','inliers','inliers_centraux']);w.writerows(res)
