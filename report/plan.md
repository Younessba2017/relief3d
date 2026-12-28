# Soutenance de Relief3D

Le [diaporama](Relief3D_soutenance.pptx) contient les notes de chaque intervenant. La [version PDF](Relief3D_soutenance.pdf) permet de présenter sans PowerPoint. La répartition ci-dessous est une proposition pour l’oral.

| Temps | Diapositives | Intervenant | Sujet |
|---|---|---|---|
| 0:00 à 0:35 | 1 | Youness | Présenter la chaise générée et la chaussure filmée |
| 0:35 à 2:30 | 2 et 3 | Aboubaker | Expliquer les points, les données et les 32 dimensions latentes |
| 2:30 à 4:25 | 4 et 5 | El Mahdi | Montrer les répétitions, la correction et la couverture |
| 4:25 à 7:25 | 6 à 8 | Jamal | Présenter COLMAP, le rendu et les deux méthodes de compression |
| 7:25 à 9:20 | 9 | Youness | Démonstration en direct |
| 9:20 à 10:00 | 10 | Youness | Limites et suites |

## Démonstration

Avant l’oral, ouvrir la page de démonstration dans le navigateur, rétablir le zoom à 100 % et charger la scène. Revenir à l’accueil et passer au diaporama. À la diapositive 9, utiliser Alt + Tab.

1. **Générer, 45 secondes.** Faire tourner les chaises, cliquer sur Nouvelle forme et comparer les dossiers. Choisir Canapé. Déplacer le curseur pour interpoler deux codes latents.
2. **Reconstruire, 45 secondes.** Cliquer sur Vers la pointe et Recentrer. Passer du modèle complet au modèle allégé. Dans Comparer les rendus, déplacer le séparateur sur la semelle.
3. **Mesures, 25 secondes.** Distinguer les résultats de la graine 42 de la moyenne des trois entraînements. Revenir à la conclusion.

En cas de problème de rendu, annoncer que le [parcours de secours](../demo/parcours.webm) est préenregistré.

## Questions possibles

**Comment savez-vous que le générateur apprend autre chose que la classe ?** Avec la première version, annuler le code change peu l’erreur. Dans la version corrigée, la couverture augmente et les silhouettes varient. Les distances aux voisins d’entraînement montrent que les formes restent proches des exemples connus.

**Pourquoi 32,1 % sur l’accueil et 30,8 % dans la démo ?** L’accueil résume les graines d’entraînement 42, 43 et 44. La démonstration utilise le modèle 42. Sa couverture vaut (34,8 + 26,8) / 2. La graine réglable dans la page commande le tirage du code, sans réentraîner le réseau.

**À quoi sert la KL ?** Elle rapproche la distribution des codes de la loi normale standard. Si son poids est excessif, le réseau peut ignorer les variations du code. Le mélange gaussien appris permet ensuite de tirer des codes plus représentatifs de chaque classe.

**Que signifie 1-NNA proche de 50 % ?** Sur deux groupes équilibrés, le plus proche voisin distingue difficilement les vraies formes des générations. Cela ne prouve pas l’originalité de chaque tirage.

**Pourquoi la chaussure ne tourne-t-elle pas complètement ?** COLMAP a positionné 44 images sur 72. Le talon et le côté opposé manquent de points de vue reliés au reste de la scène. Il faudrait reprendre la capture avec davantage de recouvrement.

**Les cinq images de test sont-elles indépendantes ?** Elles ont participé à l’alignement et à la géométrie. Leurs couleurs ne servent pas à l’optimisation des gaussiennes. Les scores restent exploratoires pour cette scène.

**Quelle version accélère le rendu ?** L’élagage de 20 % fait passer le débit natif de 11,76 à 14,00 images/s. La conversion en 16 bits réduit surtout le stockage. Le moteur relit les valeurs en 32 bits.

**Quel calcul a utilisé le GPU ?** Le notebook 02 a réservé au maximum 0,254 Go dans PyTorch sur Colab. Le générateur corrigé et le moteur de rendu ont fonctionné sur CPU. La mémoire réservée par PyTorch ne mesure pas toute la mémoire du système.
