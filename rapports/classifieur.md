# Classifieur de cartes

Exemples : 3877 glyphes de rang et 3812 symboles d'enseigne, tires de 161 captures annotees lues a 6 echelles (plus les modeles de rangs valides).

Validation croisee par capture (4 plis) : les glyphes d'une meme capture ne sont jamais a la fois a l'entrainement et au test.

- Rangs : **100.0 %** (3812/3812)
- Enseignes : **100.0 %** (3812/3812)

Rangs absents ou rares dans les captures : .

## Matrice de confusion des rangs

| attendu \\ lu | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | J | Q | K | A |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **2** | 216 | · | · | · | · | · | · | · | · | · | · | · | · |
| **3** | · | 336 | · | · | · | · | · | · | · | · | · | · | · |
| **4** | · | · | 228 | · | · | · | · | · | · | · | · | · | · |
| **5** | · | · | · | 426 | · | · | · | · | · | · | · | · | · |
| **6** | · | · | · | · | 300 | · | · | · | · | · | · | · | · |
| **7** | · | · | · | · | · | 348 | · | · | · | · | · | · | · |
| **8** | · | · | · | · | · | · | 282 | · | · | · | · | · | · |
| **9** | · | · | · | · | · | · | · | 240 | · | · | · | · | · |
| **10** | · | · | · | · | · | · | · | · | 312 | · | · | · | · |
| **J** | · | · | · | · | · | · | · | · | · | 294 | · | · | · |
| **Q** | · | · | · | · | · | · | · | · | · | · | 146 | · | · |
| **K** | · | · | · | · | · | · | · | · | · | · | · | 336 | · |
| **A** | · | · | · | · | · | · | · | · | · | · | · | · | 348 |

## Matrice de confusion des enseignes

| attendu \\ lu | c | d | h | s |
|---|---|---|---|---|
| **c** | 1028 | · | · | · |
| **d** | · | 1026 | · | · |
| **h** | · | · | 810 | · |
| **s** | · | · | · | 948 |
