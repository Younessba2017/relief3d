"""VAE conditionnel de nuages de points. Entrées de forme (lot, 1024, 3)."""
from pathlib import Path
import csv
import time
import torch
from torch import nn
from torch.nn import functional as F


class CVAE(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(nn.Linear(3,64), nn.ReLU(), nn.Linear(64,128), nn.ReLU())
        self.latent = nn.Linear(130,64)
        self.decoder = nn.Sequential(nn.Linear(34,128),nn.ReLU(),nn.Linear(128,256),
                                     nn.ReLU(),nn.Linear(256,3072),nn.Tanh())

    def decode(self,z,y):
        return self.decoder(torch.cat((z,F.one_hot(y,2).float()),1)).view(-1,1024,3)

    def forward(self,x,y):
        summary = self.features(x).amax(dim=1)
        mu, logv = self.latent(torch.cat((summary,F.one_hot(y,2).float()),1)).chunk(2,1)
        logv = logv.clamp(-8,6)
        z = mu + torch.randn_like(mu)*(logv*.5).exp() if self.training else mu
        kl = .5*(mu.square()+logv.exp()-logv-1).sum(1)
        return self.decode(z,y), kl


def chamfer(a,b):
    # Les indices sont discrets. Recalculer les écarts appariés conserve les gradients.
    with torch.no_grad():
        dist = a.square().sum(2,keepdim=True) + b.square().sum(2)[:,None,:] - 2*torch.bmm(a,b.transpose(1,2))
        ab, ba = dist.min(2).indices, dist.min(1).indices
    def directed(x,y,index):
        nearest = y.gather(1,index.unsqueeze(2).expand(-1,-1,3))
        return (x-nearest).square().sum(2).mean(1)
    return directed(a,b,ab) + directed(b,a,ba)


def train_cvae(X,y,split,folder,epochs=25,batch=8,seed=42):
    folder = Path(folder)
    folder.mkdir(exist_ok=True,parents=True)
    torch.manual_seed(seed)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    if device == 'cuda':
        torch.cuda.reset_peak_memory_stats()
    x = torch.as_tensor(X,device=device,dtype=torch.float32)
    labels = torch.as_tensor(y,device=device,dtype=torch.long)
    assert x.shape == (len(labels),1024,3) and torch.isfinite(x).all()
    train, val = [torch.where(torch.as_tensor(split==k,device=device))[0] for k in ('train','val')]
    model = CVAE().to(device)
    optimizer = torch.optim.Adam(model.parameters(),lr=.001)
    best = float('inf')
    history = []
    start = time.perf_counter()
    for epoch in range(1,epochs+1):
        model.train()
        total = 0.
        for ids in train[torch.randperm(len(train),device=device)].split(batch):
            pred,kl = model(x[ids],labels[ids])
            cd = chamfer(pred,x[ids])
            loss = (cd+.001*kl).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total += cd.detach().sum().item()
        model.eval()
        with torch.no_grad():
            score = torch.cat([chamfer(model(x[i],labels[i])[0],x[i]) for i in val.split(batch)]).mean().item()
        if score < best:
            best = score
            torch.save(model.state_dict(),folder/'best.pt')
        peak = torch.cuda.max_memory_reserved()/1e9 if device=='cuda' else 0.
        history.append([epoch,total/len(train),score,round(time.perf_counter()-start,2),peak,device])
        with (folder/'courbes.csv').open('w',newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['epoch','train_cd','val_cd','elapsed_s','torch_reserved_peak_gb','device'])
            writer.writerows(history)
        print(epoch,device,'train',round(total/len(train),5),'val',round(score,5),flush=True)
        if peak > 12:
            raise RuntimeError('Pic mémoire supérieur à 12 Go. Réduire le lot.')
    model.load_state_dict(torch.load(folder/'best.pt',map_location=device,weights_only=True))
    return model.eval()
