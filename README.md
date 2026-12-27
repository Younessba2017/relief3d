# Relief3D

**Projet 6 · IA générative visuelle · EMSI**

Comment créer de nouveaux meubles en 3D et reproduire les vues d’un objet photographié, avec au maximum 12 Go de mémoire vidéo ?

## Équipe

BACHAR YOUNESS, RIAHI ABOUBAKER, ZAHDAL EL MAHDI et ZARQANE JAMAL.

## Démarrage

1. Dans Chrome ou Firefox, utiliser Ctrl + O pour ouvrir `demo/apercu.html` et faire pivoter la chaise. Le dessin est un exemple géométrique, sans apprentissage.
2. Avec NumPy installé, exécuter `python -m unittest discover -s tests -v` puis `python src/forme.py` à la racine du projet. Le second script régénère un aperçu local dans results.
3. Ouvrir [Google Colab](https://colab.research.google.com/) avec GPU et importer `notebooks/02_generation.ipynb`. Ce notebook autonome intègre la préparation des données, l’entraînement, l’évaluation et la galerie. Le notebook 01 permet de vérifier uniquement les données.
4. En parallèle, réaliser le test photo de [la fiche de capture](docs/capture.md).
5. Suivre [les tâches à créer sur GitHub](docs/equipe.md). Chaque membre utilise son compte, documente ses essais et fait relire ses changements.

## Deux expériences

- **Génération** — commencer avec 300 chaises et 300 canapés de ModelNet10, 1 024 points XYZ chacun. Comparer une référence simple (un objet représentatif de chaque classe) et un VAE conditionnel compact. Une forme générée doit pouvoir provenir d’un tirage aléatoire et d’une classe, sans objet fourni en entrée.
- **Reconstruction** — photographier un objet fixe, retrouver les positions des caméras avec COLMAP, puis entraîner Splatfacto. Comparer la scène complète et une version allégée sur les mêmes vues. Une reconstruction par gaussiennes permet de rendre de nouvelles vues. Elle ne fournit pas directement un maillage fermé imprimable.

La chaise réelle et les chaises de ModelNet10 peuvent illustrer le même thème. Les photos forment un jeu séparé. Aucune correspondance exacte entre une photo et un objet du catalogue n’est nécessaire.

## Première expérience sur des formes procédurales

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

### Travaux à terminer

Les chiffres ci-dessus concernent exclusivement le jeu procédural. Les expériences ModelNet10 et la reconstruction photographique par Gaussian Splatting restent à réaliser.

## Repères

- Guide étudiant, pages 2–3 et 9. Remise attendue avec historique GitHub hebdomadaire, mesures et images, démo interactive et courte vidéo, rapport de 6 à 8 pages et oral de 10 minutes.
- [Évaluation](docs/evaluation.md) et [plan de restitution](report/plan.md).
- [Origine des données](data/README.md) et [documentation des modèles](docs/modeles.md).
- Paramètres proposés dans `configs/depart.json`. Le notebook autonome inclut ses propres valeurs par défaut. Synchroniser les changements avant chaque expérience.
