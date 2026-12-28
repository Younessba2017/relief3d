# Licences et provenance

## Bibliothèques

Licences déclarées dans les paquets installés, versions de [requirements.txt](../requirements.txt).

| Bibliothèque | Usage | Licence |
|---|---|---|
| PyTorch | Entraînement | BSD-3-Clause, avec composants tiers |
| NumPy, SciPy, scikit-learn, scikit-image | Calcul, voisins, mélange gaussien, contrôles | BSD |
| Matplotlib | Figures | Licence Matplotlib, de type PSF |
| Pillow | Images | MIT-CMU |
| COLMAP et PyCOLMAP | Poses de caméra | BSD, à confirmer sur le dépôt officiel |

## Données

| Source | Usage | Conditions |
|---|---|---|
| ModelNet10, Wu et al., CVPR 2015 | Apprentissage et évaluation du générateur | Usage universitaire. Droits des objets d'origine non garantis. Aucune donnée republiée, sauf quelques nuages de 1 024 points et images à titre d'illustration |
| Miroir Hugging Face `flybrid/BIM-CLIP-ModelNet` | Téléchargement | La licence du miroir ne remplace pas celle du jeu d'origine |
| Vidéo de la chaussure | Reconstruction | Produite pour le projet, originaux non publiés |

## Code du dépôt

Aucune licence n'est attribuée au code pour le moment. Sans licence, sa réutilisation par des tiers n'est pas autorisée par défaut.

## Méthodes reprises de la littérature

- VAE : Kingma et Welling, 2013. Encodeur par maximum : PointNet, Qi et al., 2017.
- Mélange gaussien sur des codes latents, couverture et MMD : Achlioptas et al., 2018.
- 1-NNA pour les nuages de points : Yang et al., PointFlow, 2019.
- Gaussian Splatting : Kerbl et al., 2023. Notre moteur est une version simplifiée écrite pour le projet.
