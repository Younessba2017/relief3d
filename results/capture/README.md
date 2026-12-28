# Contrôle de la capture vidéo

Le jeu extrait contient 72 JPEG distincts de 1 024 × 576 pixels. Les 63 vues d’entraînement et les 9 vues de test sont identifiées dans le CSV du ZIP. Les vues de test portent les numéros 4, 12, 20, 28, 36, 44, 52, 60 et 68.

La pointe, les deux côtés et le talon sont visibles. Les angles ne sont pas répartis uniformément. Certaines prises rapprochées coupent le talon ou la pointe. Il ne faut pas présenter cette séquence comme trois tours complets à hauteur constante.

## Contrôle des correspondances

Sur les 71 paires successives, le nombre médian de correspondances retenues est de 130. Parmi ces paires, 65 atteignent le repère exploratoire de 20 correspondances. Les plus fragiles relient les vues 47 et 48 (9), puis 26 et 27 (12). Autour du talon, les paires 51–52, 53–54, 54–55 et 55–56 sont également sous ce repère.

Les points communs peuvent se trouver sur la table et le décor. Une paire peu liée peut rester exploitable par correspondance avec une vue plus éloignée. Toutes les vues sont donc conservées pour le premier calcul COLMAP. Ces résultats ne permettent pas de déduire le nombre de caméras alignées.

Depuis la racine du dépôt, avec NumPy, SciPy, Pillow et scikit-image 0.25.2, exécuter `python -m src.controle_vues "chemin/Relief3D_72_vues.zip"`. Les [mesures](liaisons.csv) utilisent des descripteurs SIFT, un test de rapport de 0,76, une vérification mutuelle et une matrice fondamentale estimée par RANSAC avec un seuil de 1,8 pixel. La colonne « inliers_centraux » compte les correspondances retenues dans la région centrale de la première vue, sans segmentation de la chaussure.

## Étape suivante

Importer `notebooks/03_alignement.ipynb` dans Google Colab et fournir le ZIP original. Conserver le bilan, le modèle géométrique et les listes de vues. Rapporter le nombre réellement aligné et les vues de test disponibles avant de lancer le Gaussian Splatting.
