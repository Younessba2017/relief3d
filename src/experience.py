"""Lancer depuis la racine avec python -m src.experience [--npz chemin]."""
from pathlib import Path
import argparse
import numpy as np
import torch
from .cvae import CVAE, train_cvae
from .evaluation import evaluate
from .gabarits import procedural


def run():
    p = argparse.ArgumentParser()
    p.add_argument('--npz',type=Path)
    p.add_argument('--epochs',type=int,default=12)
    p.add_argument('--evaluate-only',action='store_true')
    args = p.parse_args()
    torch.set_num_threads(min(4,torch.get_num_threads()))
    if args.npz:
        with np.load(args.npz,allow_pickle=False) as data:
            X,y,split = (data[key] for key in ('X','y','split'))
        source = 'ModelNet10'
    else:
        X,y,split = procedural()
        source = 'procedural'
    assert X.shape == (600,1024,3)
    for k in (0,1):
        assert [int(((y==k)&(split==s)).sum()) for s in ('train','val','test')] == [225,25,50]
    folder = Path('outputs')/source
    if args.evaluate_only:
        model = CVAE()
        model.load_state_dict(torch.load(folder/'best.pt',map_location='cpu',weights_only=True))
    else:
        model = train_cvae(X,y,split,folder,epochs=args.epochs)
    gallery = evaluate(model,X,y,split,folder,source)
    template = Path('src/vue.html').read_text(encoding='utf8')
    (folder/'galerie.html').write_text(viewer(template,gallery,source),encoding='utf8')


def viewer(template,gallery,source):
    import json
    title = 'Meubles procéduraux' if source == 'procedural' else 'ModelNet10'
    html = template.replace('Une chaise en points', 'Formes générées par le CVAE')
    html = html.replace('Explorer une chaise','Galerie 3D').replace('Fais glisser la chaise pour la tourner. Réduis le nombre de points et observe les pieds et le dossier.', 'Choisis une forme et fais-la tourner à la souris. La référence est un objet du jeu d’entraînement.')
    html = html.replace('<section>', '<label>Objet <select style="font:inherit;padding:6px;margin-bottom:14px" id="objet"></select></label><section>')
    html = html.replace('Illustration géométrique construite avec six blocs. Aucun modèle entraîné.', title+' · Tirages préenregistrés du modèle, sans forme d’entrée.')
    html = html.replace('const pts=/*XYZ*/[],c=', 'const bank='+json.dumps(gallery,allow_nan=False,separators=(',',':'))+""";
const menu=document.querySelector('#objet');
Object.keys(bank).forEach(key=>menu.add(new Option(key,key)));
let pts=bank[menu.value];
menu.onchange=()=>{pts=bank[menu.value];draw()};
const c=""")
    return html


if __name__ == '__main__':
    run()
