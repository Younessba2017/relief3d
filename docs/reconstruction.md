# Reconstruction de la chaussure

## Préparer le moteur CPU

Depuis la racine du dépôt, dans un environnement Python 3.10, utiliser Visual C++ x64 sous Windows ou g++ avec OpenMP sous Linux.

```powershell
python -m pip install -r requirements.txt
python -m src.compiler
python -m unittest discover -s tests -v
```

## Recalculer les dix variantes avec le dépôt public

```powershell
python -m src.reproduction
```

Le programme extrait les 18 155 gaussiennes de la [démo](../demo/reconstruction.html), recalcule les rendus des [cinq caméras de test](../configs/poses_test.json) et les compare aux JPEG intégrés. Il teste cinq niveaux d’élagage en 32 et 16 bits. Ce calcul utilise le modèle entraîné et fonctionne hors ligne après installation.

Chaque exécution crée un dossier distinct dans `outputs/` et affiche le chemin du tableau `compression/courbe.csv`. Pour le modèle complet en 32 bits, nous obtenons 23,75 dB et un SSIM de 0,806 avec ces JPEG. Leur réencodage explique l’écart avec les [mesures sur les originaux](../results/compression/courbe.csv), 23,76 dB et 0,809. Les nombres de gaussiennes et les tailles des dix fichiers sont identiques dans notre environnement.

## Refaire l’expérience avec les archives privées

Les images montrent un intérieur privé. Demander les deux ZIP à l’équipe pour une vérification autorisée. Les placer ensemble, sans les décompresser, dans le dossier indiqué par `--archives`. Le programme vérifie les empreintes SHA-256 des deux fichiers avant le calcul.

| Archive | Contenu |
|---|---|
| `Relief3D_72_vues.zip` | 72 images de la vidéo et répartition dans `vues.csv` |
| `Relief3D_alignement.zip` | Poses COLMAP, nuage de 4 604 points et bilan de l’alignement |

Pour vérifier le tableau du rapport en conservant les paramètres de la démo, exécuter la commande suivante dans PowerShell.

```powershell
python -m src.reproduction --archives "$HOME\Downloads"
```

Pour repartir de l’alignement COLMAP, réentraîner les quatre phases, évaluer les deux résolutions et recalculer la compression, ajouter l’option suivante.

```powershell
python -m src.reproduction --archives "$HOME\Downloads" --reentrainer
```

Les fichiers `mesures.json`, `par_vue.csv` et `pertes.csv` se trouvent dans le nouveau dossier de calcul. Les calculs parallèles peuvent légèrement varier malgré la graine fixe. Une seconde exécution a donné 18 154 gaussiennes et les mêmes scores arrondis à 512 × 288. Les cinq images réservées ont servi à l’alignement COLMAP. Seules les 39 autres vues alignées servent à l’optimisation.

### Alternative sur Colab

Importer le [notebook 05](../notebooks/05_reconstruction_dense.ipynb) sur un environnement CPU, exécuter toutes les cellules et sélectionner les deux ZIP ensemble à la demande. Le notebook entraîne et évalue la scène dense. Pour les dix variantes, utiliser les commandes locales ci-dessus. Les notebooks [03](../notebooks/03_alignement.ipynb) et [03b](../notebooks/03b_liaisons.ipynb) documentent l’alignement en amont.

## Réexporter la visionneuse séparément

Le bloc ci-dessous utilise le dossier d’un réentraînement complet. Remplacer `entrainement_XXXX` par son nom réel. La nouvelle page reste dans ce dossier de travail.

Les appels à `train_run` et `evaluate` reproduisent le premier prototype pour la comparaison. Pour réutiliser le [notebook 04](../notebooks/04_gaussian_splatting.ipynb), placer ses sorties `comparaison.npy` et `metriques.json` dans le sous-dossier `prototype` et omettre ces deux appels.

```python
from pathlib import Path
from src.splat import train_run
from src.evaluer_scene import evaluate
from src.exporter_scene import export

home = Path.home() / 'Downloads'
dense = Path('outputs/entrainement_XXXX')
base = dense / 'prototype'
args = home/'Relief3D_72_vues.zip', home/'Relief3D_alignement.zip', base
train_run(*args)
evaluate(*args)
export(dense, base, dense / 'reconstruction.html')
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
