# Résultats du générateur

Première version : β = 0,001, tirage dans une loi normale. Version corrigée : β = 0,00001 avec montée progressive, réseaux plus larges et prior appris par classe.

## Test, 50 objets par classe

| Classe | Méthode | Couverture ↑ | 1-NNA (idéal 50 %) | Diversité | MMD-CD ↓ |
|---|---|---:|---:|---:|---:|
| Chaise | Première version | 4,8 ± 1,1 % | 78,4 % | 0,0022 | 0,0154 |
| Chaise | **Version corrigée** | **35,9 ± 1,0 %** | **60,8 %** | 0,0179 | 0,0111 |
| Chaise | 50 vrais objets du train | 56,0 ± 4,5 % | 48,4 % | 0,0471 | 0,0154 |
| Canapé | Première version | 5,2 ± 1,1 % | 81,8 % | 0,0025 | 0,0132 |
| Canapé | **Version corrigée** | **28,3 ± 1,9 %** | **59,2 %** | 0,0120 | 0,0103 |
| Canapé | 50 vrais objets du train | 44,8 ± 3,4 % | 50,0 % | 0,0292 | 0,0115 |

- Version corrigée : moyenne et écart-type de trois entraînements (graines 42, 43, 44), chacun mesuré sur cinq séries de 50 tirages.
- Première version et vrais objets : moyenne et écart-type sur cinq séries. Un seul entraînement pour la première version.
- Le 4 % publié au départ venait d'une seule série de tirages. Cinq séries donnent environ 5 %.
- Détail par entraînement : [tableau.csv](tableau.csv) et [evaluation_test.json](evaluation_test.json).

## Choix du réglage, sur la validation seule

Critère : couverture moyenne des deux classes avec le prior appris. β = 0,00001 obtient 39 %, contre 35 % pour 0,00003, 32 % pour 0,0001 et 19 % pour 0,001. Voir [validation.csv](validation.csv) et [les courbes](courbes.png). La validation ne compte que 25 objets par classe : ses pourcentages ne se comparent pas à ceux du test.

Le prior appris est indispensable avec un β faible. Avec une loi normale, la couverture du test retombe entre 7 et 16 %.

## Originalité

Distance de chaque tirage à l'objet d'entraînement le plus proche, pour le modèle de graine 42.

| Classe | Tirages, médiane | Objets de test, médiane | Tirages, minimum | Objets de test, minimum |
|---|---:|---:|---:|---:|
| Chaise | 0,0056 | 0,0093 | 0,0025 | 0,0041 |
| Canapé | 0,0053 | 0,0086 | 0,0035 | 0,0051 |

Les tirages sont plus proches du train que ne le sont de vrais objets nouveaux. Le modèle produit donc surtout des variantes d'objets connus. Ce n'est pas une copie point par point, mais son originalité est limitée.

## Limites

- Diversité encore environ 2,5 fois plus faible que celle des vrais objets.
- Pieds et bords irréguliers, avec des amas de points au centre.
- Plusieurs changements ont été faits ensemble entre les deux versions. À architecture et durée égales, seule la comparaison des β sur la validation isole l'effet de la KL.
