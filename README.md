# OpenGTO-Hero

Projet de fin d'études : un assistant d'analyse de poker (No-Limit Hold'em 6-max,
100 BB). Il lit une capture d'écran d'une table (OpenCV + Tesseract), reconstruit
l'état de la main, puis un moteur de décision recommande une action.

Le projet sert à montrer qu'un programme peut jouer correctement et à comparer
ses décisions à celles d'un joueur humain. Il fonctionne en **mode revue** :
la décision se calcule sur une capture, après la main (`live_decision` est
désactivé par défaut).

## Installation

```
python -m pip install -r requirements-dev.txt
```

Il faut aussi le binaire Tesseract-OCR
(Windows : https://github.com/UB-Mannheim/tesseract/wiki). Il est détecté dans
`C:\Program Files\Tesseract-OCR` ou via la variable `TESSERACT_CMD`.

## Lancement

```
python run.py --image "captures/Capture d’écran (33).png"   # revue d'une capture
python run.py --window "Betclic"                            # vision seule sur une fenêtre
```

Puis ouvrir http://127.0.0.1:8000.

## Tests

```
python -m pytest -m "not vision"      # moteur de décision (rapide)
python -m pytest -m vision            # non-régression vision sur captures/labels.json
python tools/evaluate.py              # précision de la vision, champ par champ
```
