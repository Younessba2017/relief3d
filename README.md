# Relief3D

**Projet 6 · IA générative visuelle · EMSI**

Comment créer de nouveaux meubles en 3D et reproduire les vues d’un objet photographié, avec au maximum 12 Go de mémoire vidéo ?

## Équipe

BACHAR YOUNESS, RIAHI ABOUBAKER, ZAHDAL EL MAHDI et ZARQANE JAMAL.

## Ouvrir la démonstration

Après extraction du ZIP, ouvrir **demo/index.html** dans Chrome ou Firefox. Toute la démonstration fonctionne hors ligne. Laisser les fichiers du dossier `demo` ensemble. Sous Windows avec Python, un double-clic sur `Lancer_Relief3D.cmd` démarre aussi un serveur local et ouvre le navigateur.

Dans **Générer**, choisir une classe et modifier la graine. Les deux décodeurs calculent les coordonnées dans le navigateur. Dans **Reconstruire**, faire glisser la chaussure et choisir **Comparer les rendus** pour examiner les cinq images de test. **Mesures** rassemble les résultats enregistrés. Le [parcours vidéo](demo/parcours.webm) permet de revoir la scène sans interaction.

[Rapport final de huit pages](report/Relief3D_rapport.pdf) · [Version Word et consignes d’édition](report/README.md) · [Diaporama avec notes](report/Relief3D_soutenance.pptx) · [Diaporama PDF](report/Relief3D_soutenance.pdf) · [Déroulé de la soutenance](report/plan.md)

## Tester le modèle et reproduire les expériences

- **Inférence rapide sur CPU.** Importer le [notebook 06](notebooks/06_generateur_corrige.ipynb) dans Colab, conserver `REENTRAINER = False` et exécuter toutes les cellules. À la demande, sélectionner `demo/index.html`. En local, le notebook trouve ce fichier automatiquement. NumPy et Matplotlib suffisent. Les sorties conservées proviennent du mode rapide exécuté sur Colab le 28 décembre 2026. Les deux décodeurs y ont généré les nuages de points. Les scores affichés viennent des expériences enregistrées sur le PC.
- **Réentraînement.** Le notebook 01 prépare ModelNet10. Le notebook 02 entraîne la première version en mode ModelNet10. Placer `Relief3D_ModelNet10.zip` à la racine ou extraire `best.pt` et `modelnet600.npz` dans `outputs/ModelNet10/`. Dans le projet local, passer `REENTRAINER` à `True` dans le notebook 06 pour refaire les six entraînements et l’évaluation dans un répertoire distinct. Prévoir plusieurs heures.
- **Reconstruction.** Après installation et compilation, `python -m src.reproduction` recalcule les dix variantes de compression avec le modèle et les cinq JPEG de la démo, hors ligne. La compression JPEG entraîne un léger écart de score. Pour utiliser les images originales ou réentraîner le modèle, voir le [protocole de reconstruction](docs/reconstruction.md).
- **Environnement local.** Sous Python 3.10, créer un environnement virtuel avec `python -m venv .venv`, l’activer, puis exécuter `python -m pip install -r requirements.txt`. Les notebooks demandent également un environnement Jupyter.
- **Contrôles.** Pour les deux tests natifs, compiler avec `python -m src.compiler` (Visual C++ x64 sous Windows ou g++ avec OpenMP sous Linux). Lancer `python -m unittest discover -s tests -v`. Sans compilation, ces deux tests sont ignorés.

Les archives de données et les fichiers d’entraînement restent hors Git. Les pages interactives embarquent les paramètres nécessaires à la démonstration. Voir [la fiche des données](data/README.md).

## Résultats principaux

![Avant, après et vrais objets](results/generation/formes.png)

| Test ModelNet10, 50 objets par classe | Première version | Version corrigée | Vrais objets |
|---|---:|---:|---:|
| Couverture, chaises | 4,8 % | **35,9 ± 1,0 %** | 56,0 % |
| Couverture, canapés | 5,2 % | **28,3 ± 1,9 %** | 44,8 % |
| 1-NNA, chaises (idéal 50 %) | 78,4 % | **60,8 %** | 48,4 % |
| 1-NNA, canapés (idéal 50 %) | 81,8 % | **59,2 %** | 50,0 % |

Le code latent avait peu d’influence sur la première version. Le modèle corrigé utilise un réseau plus large, une pénalité KL réduite et une distribution apprise par classe. Nous avons choisi le réglage sur la validation. La couverture moyenne des deux classes passe de 5,0 % à 32,1 % sur trois entraînements. Le modèle de la démonstration (graine 42) atteint 30,8 %. Les formes restent proches des objets d’apprentissage et leurs pieds sont irréguliers. Voir [le détail et les limites](results/generation/README.md).

Pour la chaussure, le stockage sur 16 bits réduit le fichier de 1 163 à 582 ko. Le PSNR varie d’environ 0,0005 dB et reste à 23,76 dB après arrondi. L’élagage de 20 % des gaussiennes accélère le rendu CPU de 19 % à 512 × 288, au prix de 1,01 dB. Voir [la comparaison](results/compression/courbe.csv).

## Expérience préliminaire sur des formes procédurales

Ouvrir `demo/generation.html` dans un navigateur pour comparer les tirages du modèle et le représentant de chaque catégorie. Les tirages sont enregistrés à l’avance.

![Trois tirages par catégorie et un exemple de référence](results/procedural/formes.png)

Le jeu de contrôle contient 600 meubles construits en faisant varier les dimensions de blocs. Il comprend 450 objets pour l’apprentissage, 50 pour la validation et 100 pour le test. Le CVAE a été entraîné sur CPU pendant 12 époques, par lots de 8, avec Adam à 0,001 et une pénalité KL de 0,001. Le meilleur score de validation a été obtenu à la douzième époque.

| Catégorie | MMD-CD de référence ↓ | MMD-CD du CVAE ↓ | Couverture de référence ↑ | Couverture du CVAE ↑ |
|---|---:|---:|---:|---:|
| Chaises | 0,00457 | 0,00386 | 2 % | 12 % |
| Canapés | 0,00586 | 0,00499 | 2 % | 8 % |

Pour chaque catégorie, 50 tirages sont comparés à 50 objets de test. Les tirages sont en moyenne plus proches du jeu de test que la référence répétée, mais ils couvrent peu de configurations. Sur la tâche distincte de reconstruction des chaises, le score du CVAE est moins bon que celui de la référence. Voir les [scores complets](results/procedural/scores.csv) et les [courbes](results/procedural/courbes.png).

### Reproduction locale

Dans un environnement Python avec NumPy et PyTorch, exécuter `python -m src.experience --epochs 12`. Les sorties sont écrites dans `outputs/procedural`. Versions testées sur CPU — NumPy 2.2.6 et PyTorch 2.14.1. Les graines sont 42 pour les formes et l’entraînement, 2026 pour les tirages. Les résultats peuvent varier selon le matériel.

## Reconstruction partielle de la chaussure

Ouvrir `demo/reconstruction.html` dans Chrome. **Explorer en 3D** recalcule les projections quand la caméra se déplace. **Comparer les rendus** permet de placer la photo ou le premier prototype à gauche du séparateur et la version complète ou allégée à droite. Les cinq comparaisons sont préenregistrées. La vidéo `demo/parcours.webm` suit une trajectoire calculée sur le modèle complet.

COLMAP a aligné 44 vues sur 72 et produit 4 604 points avec une erreur moyenne de reprojection de 0,7399 pixel. Les vues 27 à 54 sont absentes de cette composante. La reconstruction couvre surtout un côté et la pointe. Les images de test contribuent à la géométrie COLMAP. Seules les 39 images d’entraînement alignées fournissent les couleurs pour l’initialisation et l’optimisation du modèle.

### Deuxième expérience avec gaussiennes orientées

La deuxième version apprend les positions, les covariances 3D, les couleurs et les opacités. Elle ajoute des points dans les zones peu couvertes et dédouble certains ellipsoïdes pendant l’apprentissage. À résolution égale de 256 × 144, le PSNR moyen passe de 19,54 à 23,75 dB et le SSIM de 0,582 à 0,824 sur les cinq mêmes vues. Ce gain s’accompagne d’un modèle plus volumineux. Le moteur de rendu et le nombre de fils de calcul ont également changé.

| Version à 512 × 288 | Gaussiennes | Octets NPZ | PSNR | SSIM | Images/s CPU |
|---|---:|---:|---:|---:|---:|
| Complète | 18 155 | 1 162 900 | 23,76 dB | 0,809 | 11,76 |
| Allégée | 14 524 | 930 516 | 22,75 dB | 0,777 | 14,00 |

Les débits médians proviennent de huit séries alternées après échauffement avec le moteur natif, hors écritures disque. La vitesse dans le navigateur dépend du matériel. L’allègement réduit le fichier de 19,98 % avec une baisse de fidélité visible sur certains bords. Les variations d’éclairage et les détails fins du bois restent difficiles. Les cinq photos de test ont déjà servi à examiner le premier prototype. La comparaison reste exploratoire et concerne cet objet.

Pour reproduire cette expérience, exécuter `notebooks/05_reconstruction_dense.ipynb` sur Colab CPU avec les deux ZIP. Voir [le protocole local](docs/reconstruction.md), [les cinq vues](results/dense/comparaison_512.png), [les scores individuels](results/dense/par_vue.csv) et [les chronométrages](results/dense/mesures.json).

### Première expérience avec gaussiennes isotropes

Le prototype PyTorch du notebook 04 projette des gaussiennes isotropes à centres fixes. Il apprend les couleurs, rayons et opacités durant 1 200 itérations. Chaque pixel utilise les 16 centres projetés les plus proches, composés par profondeur.

| Modèle | Gaussiennes | Octets NPZ | PSNR moyen | SSIM moyen | Images/s CPU |
|---|---:|---:|---:|---:|---:|
| Complet | 4 604 | 147 830 | 19,54 dB | 0,582 | 6,51 |
| Allégé | 3 683 | 118 358 | 19,28 dB | 0,570 | 5,10 |

Retirer les 921 gaussiennes les moins opaques réduit la taille de 19,94 %. La vitesse médiane baisse sur cette exécution et les durées varient entre séries. Aucun gain de vitesse démontré.

Les mesures portent sur cinq vues de 256 × 144 pixels. Après échauffement, six séries alternent l’ordre de passage. Les temps incluent la projection, la recherche des voisins et la composition sur quatre fils CPU, hors écritures de fichiers. Voir [les rendus](results/chaussure/comparaison.png), [les mesures par vue](results/chaussure/par_vue.csv) et [les chronométrages](results/chaussure/metriques.json).

## Limites et suites

- Reprendre la capture pour couvrir le talon et le côté opposé de la chaussure.
- Utiliser tous les objets de ModelNet10 et une perte qui contrôle la répartition des points.
- Comparer le moteur 3D à une implémentation de référence.

## Repères

- [Évaluation](docs/evaluation.md) et [plan de restitution](report/plan.md).
- [Origine des données](data/README.md) et [documentation des modèles](docs/modeles.md).
- Réglages du générateur corrigé dans `configs/generation.json`. `configs/depart.json` décrit le cadrage initial.
- [Réflexion éthique](docs/ethique.md), [licences](docs/licences.md) et [rapport](report/Relief3D_rapport.pdf).
