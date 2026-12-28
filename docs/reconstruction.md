# Reconstruction de la chaussure

## Reproduire le calcul

Utiliser le notebook autonome 05 dans Colab ou exécuter les commandes suivantes à la racine du dépôt. Les commandes supposent Python, NumPy, SciPy, Pillow, Matplotlib et PyTorch disponibles dans le même environnement. Le moteur utilise Visual C++ x64 sous Windows ou g++ avec OpenMP sous Linux. Les ZIP de la capture et du modèle COLMAP restent hors Git.

```powershell
$photos = "$HOME\Downloads\Relief3D_72_vues.zip"
$poses = "$HOME\Downloads\Relief3D_alignement.zip"
python -m src.compiler
python -m unittest discover -s tests -v
python -m src.ellipsoides $photos $poses
python -m src.qualite $photos $poses
python -m src.parcours
```

Pour réexporter la visionneuse avec le premier prototype, exécuter le notebook 04 et placer ses deux sorties `comparaison.npy` et `metriques.json` dans `outputs/chaussure` ou les reproduire localement avec les fonctions ci-dessous. Dans le notebook 04 le fichier NPY se trouve dans le répertoire de calcul avant la création du ZIP.

```python
from pathlib import Path
from src.splat import train_run
from src.evaluer_scene import evaluate
from src.exporter_scene import export

home = Path.home() / 'Downloads'
base = Path('outputs/chaussure')
args = home/'Relief3D_72_vues.zip', home/'Relief3D_alignement.zip', base
train_run(*args)
evaluate(*args)
export(Path('outputs/dense'), base, Path('demo/reconstruction.html'))
```

## Choix de calcul

Les 4 604 points de la composante principale servent d’amorçage. Le programme ignore les couleurs du PLY. Il utilise les couleurs médianes des projections dans les 39 vues d’apprentissage. Dans les zones clairsemées, il ajoute des points dont la profondeur initiale est estimée par la médiane de six voisins. Il s’agit d’une hypothèse susceptible d’être incorrecte sur les contours.

Chaque élément possède un centre de trois coordonnées, une matrice A de neuf valeurs, une couleur RVB et une opacité. La covariance vaut A Aᵀ. La jacobienne de la projection perspective transforme cette covariance en une ellipse dans l’image. Le moteur C++ traite des tuiles de 16 × 16 pixels avec cinq fils OpenMP. Les ellipses sont composées par ordre de profondeur, de l’avant vers l’arrière. Le test de gradient vérifie numériquement les dérivées locales à ordre et support constants.

PyTorch et Adam ajustent les paramètres sur quatre phases de 260, 260, 280 et 400 itérations aux largeurs de 256, 320, 384 et 512 pixels. La perte combine une erreur absolue lissée et une erreur quadratique. Chaque phase intermédiaire élimine les éléments très peu opaques ou sans gradient de position, puis dédouble une partie de ceux qui ont les plus forts gradients de position le long de leur axe principal. Les couleurs restent indépendantes de l’angle de vue.

Le retrait final conserve les 80 % d’éléments dont le score est le plus élevé. Le score est l’opacité multipliée par le produit des deux plus grandes valeurs singulières de A élevé à la puissance 0,32. Ce choix heuristique protège certaines grandes surfaces. Le nombre de points et les scores sont calculés avant et après ce retrait sans nouvel ajustement.

## Interpréter les mesures

Le PSNR est calculé en RVB sur des valeurs entre 0 et 1. Le SSIM utilise une fenêtre gaussienne de 11 pixels, un écart-type de 1,5 et une moyenne des canaux après suppression des marges. Les fichiers NPZ utilisent le même format float32 sans compression d’archive. Chaque série mesure cinq rendus complets sur CPU, avec le modèle déjà en mémoire. Le temps de chargement et l’affichage ne sont pas chronométrés. Les rendus de la visionneuse utilisent JavaScript sur CPU et, si disponible, WebGL 2 pendant le déplacement.

Le modèle décrit la partie observable de la chaussure et son décor. Les vues 27 à 54 n’appartiennent pas au même alignement. L’essai ne valide ni une reconstruction à 360° ni la généralisation à d’autres objets. Pour étendre la couverture, reprendre une séquence plus éloignée, avec davantage de vues intermédiaires autour du talon et de la pointe.

Référence scientifique — Kerbl et al., [3D Gaussian Splatting for Real-Time Radiance Field Rendering](https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/), 2023. L’implémentation du projet utilise sa propre heuristique de densification et des couleurs fixes.
