# Photographier la scène au smartphone

## Choisir le sujet

Une chaise en tissu à motifs, sans roulettes, est un bon premier choix si on peut en faire le tour. Une chaussure de sport en tissu avec lacets et plusieurs couleurs convient aussi. Préférer une forme asymétrique et des détails distinctifs. Éviter le verre, le métal poli, les surfaces unies et les motifs trop répétitifs. Ne pas photographier de personnes, documents ou écrans privés.

## Essai rapide

1. Installer l’objet immobile en lumière diffuse. Garder un arrière-plan simple avec quelques repères fixes et un sol texturé. Laisser assez de place pour tourner.
2. Utiliser le même téléphone, l’objectif principal à 1×, la même orientation et le même format. Éviter flash, zoom, portrait et filtres. Stabiliser exposition et mise au point si possible.
3. Faire un tour de 24 photos à hauteur moyenne, soit une vue tous les 15°. Déplacer le téléphone autour de l’objet. Laisser l’objet et le décor en place. Cadrer l’objet entier avec une marge. Deux vues voisines doivent montrer largement les mêmes détails.
4. Examiner la netteté en zoomant sur les images. Si possible, essayer l’alignement COLMAP. Notre repère de départ est au moins 20 vues sur 24 dans un même ensemble cohérent. C’est un seuil de travail proposé par l’équipe.
5. Si une zone décroche, reprendre cette portion avec des angles plus proches, plus de texture et moins de flou. En cas de changement de lumière ou de déplacement, refaire la série.

## Série finale

Réaliser trois tours de 24 images, bas, moyen et haut, en visant toujours l’objet. Réutiliser le premier tour uniquement si la scène reste inchangée. Conserver 72 originaux hors Git, sans compression de messagerie. Les nommer par anneau et par ordre, par exemple `milieu_01.jpg`. Retirer les données GPS des copies partagées, sans perdre les paramètres optiques utiles.

Réserver trois vues espacées par tour pour l’évaluation, par exemple les numéros 04, 12 et 20. Utiliser les 63 autres pour l’optimisation des gaussiennes si toutes sont alignées. Noter les vues réellement alignées, les exclusions et la procédure d’estimation des poses. La même liste de test doit servir pour les deux versions. Ne pas laisser un second découpage automatique remplacer cette liste.

[Conseils de prise de vue COLMAP](https://colmap.github.io/tutorial.html#structure-from-motion)
