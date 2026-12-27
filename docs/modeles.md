# Fiche des modèles à compléter

| Élément | Génération | Reconstruction |
|---|---|---|
| Usage visé | Échantillonner une chaise ou un canapé | Explorer des vues d’un objet fixe |
| Entrée de démonstration | Classe et graine | Point de vue et version de la scène |
| Sortie | 1 024 triplets XYZ | Image rendue à la demande |
| Méthode à tester | VAE conditionnel | COLMAP puis Splatfacto |
| Limite à examiner | Copies ou faible diversité | Artefacts sur les angles peu observés |

Avant livraison, renseigner versions, licence de chaque dépendance et des poids, provenance des données, environnement, budget réel, mesures, échecs et restrictions de diffusion. Distinguer créations, reproductions et références.

- [COLMAP](https://colmap.github.io/tutorial.html)
- [Splatfacto dans Nerfstudio](https://docs.nerf.studio/nerfology/methods/splat.html)
- [PointNet](https://stanford.edu/~rqi/pointnet/)
- [Auto-Encoding Variational Bayes](https://arxiv.org/abs/1312.6114)
