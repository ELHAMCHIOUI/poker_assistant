# OpenGTO-Hero

Projet de fin d'études : un assistant d'analyse de poker (No-Limit Hold'em 6-max,
100 BB). Il lit une capture d'écran d'une table (OpenCV, classifieur de cartes,
Tesseract pour les montants), reconstruit l'état de la main, puis un moteur de
décision recommande une action.

Le projet sert à montrer qu'un programme peut jouer correctement et à comparer
ses décisions à celles d'un joueur humain. Il fonctionne en **mode revue** :
la décision se calcule sur une capture, après la main (`live_decision` est
désactivé par défaut). Les parties du banc d'essai sont simulées hors ligne.

## Installation

```
python -m pip install -r requirements-dev.txt
```

Il faut aussi le binaire Tesseract-OCR
(Windows : https://github.com/UB-Mannheim/tesseract/wiki). Il est détecté dans
`C:\Program Files\Tesseract-OCR` ou via la variable `TESSERACT_CMD`.

## Lancement

```
python run.py --image "captures/Capture d’écran (33).png" --bb 0.05   # revue d'une capture
python run.py --window "Betclic"                                     # vision seule sur une fenêtre
```

Puis ouvrir http://127.0.0.1:8000.

Lancement rapide : double-cliquer sur `Lancer OpenGTO-Hero.bat`. Les réglages
choisis dans l'interface (fenêtre suivie, big blind, enregistrement) sont
retenus dans `opengto_settings.json`. En vision sur une fenêtre, les captures
bien calibrées (fenêtre ≥ 900 px, feutre et cartes lus) sont enregistrées
automatiquement dans `captures/`, à chaque main et street, ou à chaque action
(`--save-mode action` ou le menu du panneau Capture) ; `--no-save` les coupe.

## Organisation

| Dossier | Rôle |
|---|---|
| `backend/vision/` | lecture de la table : cartes, pot, mises et tapis par siège, bouton donneur. Zones et couleurs dans `profiles/*.json` |
| `backend/hand_state.py` | suivi de main : street, actions, ligne préflop, mise à payer, tapis effectif |
| `backend/gto_engine/` | `ranges.py` charts préflop, `rangecalc.py` équité combo par combo, `postflop.py` ranges filtrées et stratégie, `river_cfr.py` solveur river, `solver.py` point d'entrée |
| `backend/sim/` | simulateur de parties et joueurs de référence (dont le moteur d'origine, gardé pour comparaison) |
| `tools/` | évaluation, entraînement, calibrage, banc d'essai, quiz |
| `rapports/` | résultats produits par les outils |

## Tests

```
python -m pytest -m "not vision and not lent"   # moteur de décision (~1 min)
python -m pytest -m vision                      # non-régression vision sur captures/labels.json
python -m pytest                                # tout
```

## Outils

```
python tools/evaluate.py --cold                 # précision de la vision, champ par champ
python tools/evaluate.py --cards ocr            # idem avec une seule méthode de lecture des cartes
python tools/train_cards.py                     # ré-entraîne le classifieur de cartes
python tools/calibrate.py capture.png           # dessine les zones du profil sur une capture
python tools/validate_templates.py              # valide les modèles de rangs proposés par l'OCR
python tools/benchmark.py --deals 1500          # robot contre adversaires de référence (BB/100)
python tools/quiz.py --name Prenom              # un humain répond aux mêmes spots que le robot
```

## Résultats mesurés

Vision, 16 captures annotées lues à trois échelles (`tools/evaluate.py --cold`) :
cartes du board 69/69, cartes du héros 90/90, pot 48/48, position 42/42,
mises par siège 198/198, tapis par siège 89/90. Classifieur de cartes :
318/318 en validation croisée par capture (`rapports/classifieur.md`). Le jeu
de captures est petit et vient d'un seul client : ces chiffres ne garantissent
rien sur un autre skin.

Solveur river : exploitabilité d'environ 0,3 % du pot en 2,5 s sur des ranges
réelles ; solutions connues retrouvées sur les jeux jouets (`tests/test_river_cfr.py`).

Banc d'essai (`rapports/benchmark.md`, tête-à-tête, 1500 données dupliquées) :

| Joueur | Adversaire | BB/100 | IC 95 % |
|---|---|---|---|
| moteur actuel | aléatoire | +147,7 | [+85,3 ; +210,1] |
| moteur actuel | calling station | +378,5 | [+294,3 ; +462,7] |
| moteur actuel | serré-agressif | +16,5 | [−4,0 ; +36,9] |
| moteur actuel | moteur d'origine | +8,5 | [−24,9 ; +41,9] |
| moteur d'origine | aléatoire | +274,7 | [+213,0 ; +336,5] |
| moteur d'origine | calling station | +264,0 | [+218,8 ; +309,1] |
| moteur d'origine | serré-agressif | +50,1 | [+18,7 ; +81,5] |

Lecture : le moteur actuel gagne plus que l'ancien contre la calling station,
mais moins contre le joueur aléatoire, et le face-à-face direct n'est pas
concluant. Cause identifiée contre le joueur aléatoire : le moteur actuel
suppose qu'une mise adverse représente une range forte, donc il se couche face
aux grosses mises (16,5 % des mains, −111 BB/100), alors que ce joueur mise au
hasard. Le moteur ne s'adapte pas encore au profil de l'adversaire.

## Limites connues

- Postflop hors river : heuristique construite sur les principes d'équilibre,
  pas un solveur ; les EV affichées sont des estimations.
- Aucune adaptation à l'adversaire (voir ci-dessus).
- Banc d'essai en tête-à-tête seulement, avec des charts préflop 6-max.
- Multiway : équité approchée par le produit des équités tête-à-tête.
- Le quiz compare un joueur au robot, pas à la vérité du poker.
- Profil de table : Betclic 6-max uniquement.
