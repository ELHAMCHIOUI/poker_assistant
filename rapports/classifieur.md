# Classifieur de cartes

Exemples : 388 glyphes de rang et 318 symboles d'enseigne, tires de 16 captures annotees lues a 6 echelles (plus les modeles de rangs valides).

Validation croisee par capture (4 plis) : les glyphes d'une meme capture ne sont jamais a la fois a l'entrainement et au test.

- Rangs : **100.0 %** (318/318)
- Enseignes : **100.0 %** (318/318)

Rangs absents ou rares dans les captures : .

## Matrice de confusion des rangs

| attendu \\ lu | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | J | Q | K | A |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **2** | 6 | · | · | · | · | · | · | · | · | · | · | · | · |
| **3** | · | 30 | · | · | · | · | · | · | · | · | · | · | · |
| **4** | · | · | 24 | · | · | · | · | · | · | · | · | · | · |
| **5** | · | · | · | 30 | · | · | · | · | · | · | · | · | · |
| **6** | · | · | · | · | 48 | · | · | · | · | · | · | · | · |
| **7** | · | · | · | · | · | 12 | · | · | · | · | · | · | · |
| **8** | · | · | · | · | · | · | 18 | · | · | · | · | · | · |
| **9** | · | · | · | · | · | · | · | 12 | · | · | · | · | · |
| **10** | · | · | · | · | · | · | · | · | 6 | · | · | · | · |
| **J** | · | · | · | · | · | · | · | · | · | 36 | · | · | · |
| **Q** | · | · | · | · | · | · | · | · | · | · | 12 | · | · |
| **K** | · | · | · | · | · | · | · | · | · | · | · | 24 | · |
| **A** | · | · | · | · | · | · | · | · | · | · | · | · | 60 |

## Matrice de confusion des enseignes

| attendu \\ lu | c | d | h | s |
|---|---|---|---|---|
| **c** | 78 | · | · | · |
| **d** | · | 66 | · | · |
| **h** | · | · | 102 | · |
| **s** | · | · | · | 72 |
