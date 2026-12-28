# Réflexion éthique

## Données et droits

- **ModelNet10.** Les objets proviennent de modèles 3D collectés en ligne par les auteurs du jeu. Nous l'utilisons uniquement pour un travail universitaire. Les nuages préparés et les archives ne sont pas republiés dans le dépôt. La licence affichée par un miroir ne prouve pas les droits sur chaque objet.
- **Vidéo de la chaussure.** Elle a été filmée pour ce projet. Elle ne contient ni visage ni document. Les originaux restent hors du dépôt, car une vidéo de téléphone peut contenir une position GPS et montre un intérieur privé.
- **Marques et modèles déposés.** La chaussure reconstruite est un produit commercial. La reconstruction sert à étudier une méthode, pas à reproduire ou vendre l'objet.

## Biais

Le générateur apprend seulement des chaises et des canapés de ModelNet10. Il reproduit les formes les plus fréquentes de ce jeu, surtout des meubles de bureau et de salon standards. Les formes rares sont mal représentées. Il ne faut pas présenter ses sorties comme un échantillon du mobilier réel.

## Originalité des formes générées

Un générateur peut recopier ses données d'apprentissage. Nous mesurons donc la distance de chaque forme générée à l'objet d'entraînement le plus proche, et nous la comparons à la même distance pour de vrais objets de test. Voir [les résultats](../results/generation/README.md).

## Usages à éviter

- Présenter un objet généré ou reconstruit comme un relevé exact. Les dimensions réelles sont perdues à la normalisation, et la reconstruction n'a pas d'échelle métrique.
- Utiliser une forme générée pour fabriquer un meuble sans étude de résistance.
- Reconstruire un lieu privé ou une personne sans consentement. La technique utilisée ici fonctionne avec une simple vidéo de téléphone.

## Transparence

- Les formes générées sont signalées comme telles dans la démonstration.
- Les résultats décevants sont conservés, dont la première version du générateur et les 28 vues non alignées.
- Les cinq vues de test de la chaussure ont participé au calcul des poses, et elles ont été regardées pendant le développement. Les scores de reconstruction sont donc exploratoires.

## Coût de calcul

Les modèles finaux s'entraînent sur un processeur d'ordinateur portable ou sur un GPU gratuit. Les durées mesurées figurent avec les résultats. Nous avons préféré de petits modèles et des essais courts à une recherche d'hyperparamètres étendue.
