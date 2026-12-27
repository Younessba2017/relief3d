"""Comparaison à un médoïde de classe et export des tirages."""
import csv
import json
from pathlib import Path
import numpy as np
import torch

if __package__:
    from .cvae import chamfer


@torch.no_grad()
def evaluate(model,X,y,split,folder,source,seed=2026):
    folder = Path(folder)
    device = next(model.parameters()).device
    def matrix(a,b):
        # Une ligne par objet de référence, une colonne par candidat.
        result = []
        for x in a:
            result.append(torch.cat([chamfer(x.expand_as(t),t) for t in b.split(8)]))
        return torch.stack(result)

    model.eval()
    torch.manual_seed(seed)
    rows, gallery = [], {}
    for k,name in enumerate(('Chaise','Canapé')):
        train,test = [torch.tensor(X[(y==k)&(split==s)],device=device) for s in ('train','test')]
        labels = torch.full((len(test),), k, dtype=torch.long,device=device)
        recon = model(test,labels)[0]
        gen = model.decode(torch.randn(len(test),32,device=device),labels)
        pool = train[:32]
        medoid = pool[matrix(pool,pool).mean(1).argmin()][None]
        for method, samples, matched in [('Medoid',medoid,medoid.expand_as(test)),('CVAE',gen,recon)]:
            distances = matrix(test,samples)
            mmd = distances.min(1).values.mean().item()
            coverage = distances.argmin(0).unique().numel()/len(test)
            paired = chamfer(test,matched).mean().item()
            rows.append([source,name,method,len(test),paired,mmd,coverage])
            print(name,method,'CD',round(paired,5),'MMD-CD',round(mmd,5),'couverture',round(coverage,2))
        for j in range(3):
            gallery[f'{name} · tirage {j+1}'] = np.round(gen[j].cpu().numpy().astype(float),5).tolist()
        gallery[f'{name} · référence'] = np.round(medoid[0].cpu().numpy().astype(float),5).tolist()
    with (folder/'scores.csv').open('w',encoding='utf8',newline='') as out:
        writer = csv.writer(out)
        writer.writerow(['source','classe','methode','n_test','cd_reconstruction','mmd_cd','couverture'])
        writer.writerows(rows)
    (folder/'nuages.json').write_text(json.dumps(gallery,allow_nan=False,separators=(',',':')),encoding='utf8')
    return gallery
