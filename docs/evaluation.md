# Protocole expérimental proposé

## 1. Génération de formes

**Référence.** Choisir une forme représentative par classe parmi les objets d’entraînement, par exemple celle dont la distance de Chamfer moyenne aux 31 autres objets d’un sous-ensemble fixe de 32 est la plus faible. La référence répète cette forme. Elle fournit un repère simple, sans diversité.

**Modèle.** Encoder les coordonnées avec des couches partagées et un maximum sur les points (principe de PointNet). Un VAE conditionnel apprend une moyenne et une variance latentes. Le décodeur reçoit un vecteur latent et la classe. Commencer avec 32 dimensions latentes, un lot de 8, 1 024 points et une perte Chamfer symétrique au carré + β × KL. Surveiller la mémoire et les courbes. Tester d’abord la reconstruction de 16 exemples, puis travailler sur la totalité du train. Choisir β et le nombre d’époques sur validation.

**Deux tests distincts**

- Reconstruction d’un objet connu en entrée. Comparer les points reconstruits à l’entrée de test avec la distance de Chamfer, somme des deux moyennes des distances au carré au plus proche voisin.
- Génération libre. Tirer 50 vecteurs normaux par classe sans forme d’entrée. Comparer au même nombre de sorties de la référence. Pour chaque objet de test, calculer la distance à la génération de même classe la plus proche et faire la moyenne (MMD-CD au sens de minimum matching distance). Mesurer aussi la couverture, fraction des objets de test choisis au moins une fois comme plus proche voisin d’une génération. Examiner les plus proches voisins du train pour repérer des copies. Montrer une grille avec les mêmes angles, des exemples ratés et plusieurs graines si possible.

Calculer les distances par blocs pour limiter la mémoire. Ne pas utiliser une comparaison arbitraire entre deux objets sans correspondance.

## 2. Reconstruction photographique

1. Vérifier les poses COLMAP et le nombre de vues alignées. Documenter si les vues réservées participent à l’estimation des poses. Leurs couleurs cibles ne doivent pas servir à l’optimisation des gaussiennes.
2. Tester Splatfacto standard avec une résolution modérée, par exemple 960 pixels sur le plus grand côté. Ajuster les paramètres intrinsèques en cas de redimensionnement. Noter GPU, versions, résolution, itérations et pic de VRAM mesuré. Réduire résolution et densification pour respecter 12 Go.
3. Garder une copie intacte. Sur une copie, retirer par exemple les 20 % de gaussiennes les moins opaques, en conservant les attributs restants. Vérifier le rendu. Évaluer avec le même moteur et le même format d’export.
4. Mesurer nombre de gaussiennes, taille du fichier en Mo, FPS, PSNR et SSIM sur les mêmes vues réservées. Utiliser la même résolution et le même GPU. Après échauffement, synchroniser le GPU avant et après chaque série chronométrée, sans écriture de fichiers. Rapporter la médiane de trois séries et préciser le nombre de rendus.
5. Calculer la réduction de taille avec 100 × (1 − taille allégée / taille initiale). Comparer les détails perdus avec un gros plan. Ne pas présumer d’un gain en FPS.

Consigner chaque essai dans results/experiences.csv. Versions de référence, essais et résultats définitifs doivent rester identifiables.
