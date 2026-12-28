# Fiche des modèles

| Élément | Génération | Reconstruction |
|---|---|---|
| Usage prévu | Étudier la génération de chaises et de canapés | Explorer un objet fixe sous des angles proches de la capture |
| Entrée | Catégorie et graine | Position de caméra et version de la scène |
| Sortie | 1 024 points XYZ, sans échelle réelle | Image calculée à la demande |
| Méthode | CVAE de type PointNet, prior par mélange gaussien pour chaque classe | COLMAP, puis Gaussian Splatting avec un moteur C++ écrit pour le projet |
| Données | 600 objets de ModelNet10 | 39 images d'apprentissage, 5 de test |
| Taille | 2 millions de paramètres environ | 18 155 gaussiennes, 582 ko en 16 bits |
| Matériel | Processeur, 200 époques en 27 à 43 minutes selon la charge | Processeur, 161 secondes |
| Mémoire vidéo | Aucune pour la version corrigée, 0,25 Go réservé pour la première version sur Colab | Aucune |
| Limites | Pieds et bords irréguliers, deux catégories seulement | Talon et côté opposé absents |

## Versions du générateur

- **Première version** (`src/cvae.py`) : β = 0,001, tirage dans une loi normale. Espace latent effondré. Conservée comme point de comparaison.
- **Version corrigée** (`src/generateur.py`, `src/prior.py`) : β = 0,00001 avec montée progressive, réseaux plus larges, prior appris. Réglage choisi sur la validation, voir [les résultats](../results/generation/README.md).

## Usages déconseillés

Plans de fabrication, mesures de dimensions réelles, statistiques sur le mobilier, reconstruction de personnes ou de lieux privés. Voir la [réflexion éthique](ethique.md) et les [licences](licences.md).

## Références

- [COLMAP](https://colmap.github.io/tutorial.html)
- [3D Gaussian Splatting](https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/)
- [PointNet](https://stanford.edu/~rqi/pointnet/)
- [Auto-Encoding Variational Bayes](https://arxiv.org/abs/1312.6114)
- [Learning Representations and Generative Models for 3D Point Clouds](https://arxiv.org/abs/1707.02392)
