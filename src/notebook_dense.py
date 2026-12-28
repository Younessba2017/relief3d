"""Assembler le notebook autonome depuis les modules testés."""
from pathlib import Path
import json


def build():
    files=['__init__.py','splat.py','ellipsoides.py','raster.cpp','compiler.py','qualite.py','evaluer_scene.py','exporter_scene.py','explorer.html']
    cells=[]
    def md(text):
        cells.append(dict(cell_type='markdown',metadata={},source=text.splitlines(True)))
    def code(text):
        compile(text,'cell','exec')
        cells.append(dict(cell_type='code',metadata={},execution_count=None,outputs=[],source=text.splitlines(True)))
    md("""# Relief3D • 05 — Reconstruction avec des gaussiennes anisotropes
**BACHAR YOUNESS, RIAHI ABOUBAKER, ZAHDAL EL MAHDI, ZARQANE JAMAL**

Utiliser une session Colab CPU vierge. Fournir le ZIP de la capture et le ZIP d’alignement de la chaussure. Ce notebook inclut le code Python et le moteur C++ pour reproduire la deuxième expérience. Le temps de calcul dépend du CPU. Les valeurs de débit sont propres à la machine utilisée.

Les 39 images d’apprentissage fournissent les couleurs et la perte. Les cinq vues réservées ont contribué à l’estimation de la géométrie COLMAP et servent à la comparaison des rendus. Elles ont déjà été examinées lors du prototype initial. Cette évaluation est exploratoire.""")
    md('## 1. Déposer les deux archives')
    code("""from google.colab import files
from pathlib import Path
import os, sys, tempfile, zipfile, json, shutil
root=Path(tempfile.mkdtemp(prefix='relief_'))
os.chdir(root)
sys.path.insert(0,str(root))
src=root/'src'
src.mkdir()
paths={}
for i,payload in enumerate(files.upload().values()):
    f=root/f'input{i}.zip'
    f.write_bytes(payload)
    with zipfile.ZipFile(f) as z:
        paths['align' if 'poses.json' in z.namelist() else 'photos']=f
assert set(paths)=={'align','photos'},'Sélectionner les deux archives simultanément.'
out=root/'outputs/dense'
""")
    md('## 2. Préparer les sources locales et compiler le moteur CPU\nLe code est copié depuis les fichiers du dépôt pour permettre une exécution autonome. La compilation utilise g++ avec OpenMP.')
    for name in files:
        s='' if name=='__init__.py' else (Path('src')/name).read_text(encoding='utf8')
        if name.endswith('.py'):
            compile(s,name,'exec')
        cells.append(dict(cell_type='code',metadata={},execution_count=None,outputs=[],
                          source=('%%writefile src/'+name+'\n'+s+'\n').splitlines(True)))
    code("""from src.compiler import build
build()
from src.ellipsoides import train
from src.qualite import run
""")
    md("""## 3. Apprendre la scène en quatre étapes

Le moteur ajuste les centres 3D, les trois axes de chaque ellipsoïde, les couleurs et l’opacité. La projection de la covariance utilise la jacobienne de la caméra. L’accumulation tient compte de la profondeur. Entre les étapes, les points dont le déplacement influe le plus sur la perte sont dédoublés.""")
    code("train(paths['photos'],paths['align'],out)")
    md("""## 4. Réduire le modèle et mesurer la qualité

Le calcul de l’importance repose sur l’opacité et les deux plus grandes valeurs singulières des axes. Les 20 % les moins importants sont supprimés. Les mesures utilisent les mêmes cinq caméras pour chaque version. Les temps de rendu excluent les lectures et écritures sur disque.""")
    code("""from IPython.display import Image as DisplayImage,display
m=run(paths['photos'],paths['align'],out)
display(DisplayImage(filename=str(out/'comparaison_512.png')))
print(json.dumps(m,indent=2))""")
    md("""## 5. Télécharger les résultats et la visionneuse

La visionneuse inclut les rendus du premier prototype uniquement pour permettre la comparaison visuelle. Les photos, modèles et mesures de la deuxième expérience proviennent du calcul précédent.""")
    code("""from src.exporter_scene import export
export(out,root/'initial.json',out/'reconstruction.html')
with zipfile.ZipFile('Relief3D_dense.zip','w',zipfile.ZIP_DEFLATED) as z:
    for f in out.iterdir():
        if f.suffix!='.npy' and not f.name.startswith('phase'):
            z.write(f,f.name)
files.download('Relief3D_dense.zip')""")
    html=Path('demo/reconstruction.html').read_text(encoding='utf8')
    payload=json.loads(html.split('const data=',1)[1].split(', $=s=>',1)[0])
    initial=json.dumps(dict(vues=payload['metrics']['vues'],images=payload['initial']))
    cells[-1]['source'].insert(0,"(root/'initial.json').write_text("+repr(initial)+",encoding='utf8')\n")
    doc=dict(cells=cells,nbformat=4,nbformat_minor=4,metadata=dict(kernelspec=dict(name='python3',display_name='Python 3',language='python')))
    Path('notebooks/05_reconstruction_dense.ipynb').write_text(json.dumps(doc,indent=1,ensure_ascii=False),encoding='utf8')

if __name__=='__main__':
    build()
