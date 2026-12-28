# Données

## ModelNet10

Source scientifique — Wu et al., [3D ShapeNets](https://people.csail.mit.edu/khosla/papers/cvpr2015_wu.pdf), CVPR 2015. [Projet ModelNet](https://modelnet.cs.princeton.edu/). [Miroir proposé](https://huggingface.co/datasets/flybrid/BIM-CLIP-ModelNet/tree/main) pour l’archive ModelNet10.zip, environ 3,46 Go. Vérifier la provenance et les conditions du jeu original avant usage ou diffusion. La licence affichée par un miroir ne suffit pas à prouver les droits sur les objets. Ne pas republier les fichiers.

Le notebook propose le téléchargement sur Colab ou la lecture d’un ZIP déjà disponible. En local, la commande facultative `python data/download.py` télécharge dans data/raw. Les données ne sont pas comprises dans le dépôt. Les deux modes du notebook lisent le même ZIP sans le décompresser intégralement. Le pilote traite 8 objets. Le mode complet en traite 600.

Le fichier NPZ contient X de forme (N, 1024, 3), y (0 pour chair et 1 pour sofa) et split (train, val, test). Le manifeste CSV associe les lignes aux objets. La validation est extraite du train officiel, le test provient du test officiel. Pour chaque classe, 225 objets d’entraînement, 25 de validation et 50 de test. Les faces polygonales sont triangulées en éventail, ce qui est une approximation pour les polygones concaves. Vérifier les maillages atypiques et les éventuels doublons géométriques.

Le [format documenté par BIM-CLIP](https://huggingface.co/flybrid/BIM-CLIP/blob/main/README.md) fournit des nuages PLY de 1 024 points. Le lecteur privilégie le PLY, puis OFF et enfin OBJ. Il sélectionne un seul format pour les deux classes et toutes les partitions afin de ne pas compter plusieurs représentations du même objet. Pour les nuages déjà échantillonnés, les coordonnées sont centrées puis ramenées à un rayon maximal de 1.

## Photographies

La série de la chaussure comprend 72 vues extraites d’une vidéo de smartphone. Voir les [contrôles de capture](../results/capture/README.md) et le [protocole de reconstruction](../docs/reconstruction.md). Garder les originaux dans un espace privé.
