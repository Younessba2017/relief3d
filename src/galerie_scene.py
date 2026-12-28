"""Exporter une comparaison hors ligne des vues réservées."""
from pathlib import Path
import base64,io,json,csv
import numpy as np
from PIL import Image


def galerie(out):
    out=Path(out)
    m=json.loads((out/'metriques.json').read_text())
    with (out/'par_vue.csv').open(encoding='utf8') as f:
        rows=list(csv.DictReader(f))
    def encode(a):
        stream=io.BytesIO()
        Image.fromarray((a.clip(0,1)*255).round().astype('uint8')).save(stream,'PNG')
        return 'data:image/png;base64,'+base64.b64encode(stream.getvalue()).decode()
    imgs=[[encode(a) for a in col] for col in np.load(out/'comparaison.npy')]
    data=json.dumps(dict(meta=m,rows=rows,imgs=imgs))
    html="""<!doctype html><html lang="fr"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Relief3D · Rendus de la chaussure</title>
<style>
body{max-width:1160px;margin:4vh auto;padding:0 4%;background:#f2f5ef;color:#103439;font:16px/1.5 system-ui,sans-serif}
header,nav{display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap}header{padding-bottom:14px;border-bottom:1px solid #c6d5cf}strong{font-size:22px}small{color:#39665e}h1{font-size:clamp(27px,4vw,42px);letter-spacing:-.04em;margin:22px 0 6px}p{margin:4px 0 20px}
section{display:grid;grid-template-columns:repeat(3,1fr);gap:12px;margin-top:24px}
article{background:white;overflow:hidden;border-radius:14px}h2,article p{padding:0 14px}h2{font-size:18px}img{display:block;width:100%;margin-bottom:14px}
button{font:inherit;background:white;border:1px solid #b3ccc2;border-radius:24px;padding:7px 16px;cursor:pointer;margin:2px}
button[aria-pressed=true]{background:#125b51;color:white}footer{margin:24px 0;padding:20px;background:#e3ece5;border-radius:14px}
@media(max-width:820px){section{grid-template-columns:1fr}}
</style>
<header><strong>Relief3D</strong><small>Projet 6 &nbsp; / &nbsp; Reconstruction de scène</small></header>
<h1>La chaussure sous cinq angles</h1>
<p>Choisis une vue réservée pour comparer la photo et les deux rendus préenregistrés du même point de vue.</p>
<nav><div id="buttons"></div><small>256 × 144 pixels · Rendu sur CPU</small></nav>
<section><article><h2>Photo de référence</h2><img alt="Photo"><p id="ref"></p></article>
<article><h2>Modèle complet</h2><img alt="Rendu complet"><p id="complet"></p></article>
<article><h2>Modèle allégé</h2><img alt="Rendu allégé"><p id="allege"></p></article></section>
<footer id="summary"></footer>
<small>Les 44 poses ont été estimées avec COLMAP. Les couleurs, tailles et opacités ont été apprises sur 39 vues. Les angles manquants limitent la reconstruction de l’arrière.</small>
<script>
const {meta:m,rows,imgs}=DATASET;
const el=id=>document.getElementById(id), fmt=(x,n=2)=>Number(x).toFixed(n).replace('.',',');
function show(j){
document.querySelectorAll('button').forEach((b,i)=>b.setAttribute('aria-pressed',i===j));
document.querySelectorAll('img').forEach((a,i)=>a.src=imgs[i][j]);
el('ref').textContent=m.test[j]+' · Vue réservée';
for(const key of ['complet','allege']){
const r=rows.find(d=>d.modele===key&&d.vue===m.test[j]);
el(key).innerHTML=m[key].gaussiennes+' gaussiennes<br>PSNR '+fmt(r.psnr_db)+' dB · SSIM '+fmt(r.ssim,3);
}}
m.test.forEach((name,j)=>{let b=document.createElement('button');b.textContent='Vue '+name.slice(4,7);b.onclick=()=>show(j);el('buttons').append(b)});
el('summary').textContent='Le retrait des gaussiennes les moins opaques réduit la taille de '+fmt(m.reduction_pct,1)+' %. Sur les cinq vues, le PSNR moyen passe de '+fmt(m.complet.psnr_db)+' à '+fmt(m.allege.psnr_db)+' dB et le SSIM de '+fmt(m.complet.ssim,3)+' à '+fmt(m.allege.ssim,3)+'.';
show(0)
</script></html>"""
    (out/'reconstruction.html').write_text(html.replace('DATASET',data),encoding='utf8')
