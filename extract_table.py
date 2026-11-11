"""Extraction de l'etat d'une table de poker a partir d'une capture d'ecran.

    python extract_table.py                 # lit table1.png
    python extract_table.py table2.png --debug

--debug ecrit un calque annote (_debug_overlay.png) pour recalibrer vite si le
client change de skin ou de resolution.
"""
import argparse
import sys
from collections import Counter

import cv2
import numpy as np
import pytesseract

# Si Tesseract n'est pas dans le PATH sous Windows, decommentez :
# pytesseract.pytesseract.tesseract_cmd = r'C:\Program Files\Tesseract-OCR\tesseract.exe'

# ---------------------------------------------------------------- reperes couleur
# Feutre vert de la table : sert d'ancre, tout le reste est mesure par rapport a lui.
FELT_LO, FELT_HI = (60, 40, 40), (100, 255, 200)
# Blanc des cartes face visible.
WHITE_LO, WHITE_HI = (0, 0, 190), (180, 45, 255)
# Rouge SPECIFIQUE du dos des cartes (teinte ~174, rose-carmin).
# Volontairement etroit : il exclut le rouge pur (H 0-10) des coeurs/carreaux
# et des boutons Fold/Raise, qui etaient la source des faux positifs.
BACK_LO, BACK_HI = (167, 150, 165), (179, 235, 255)

# ROI du libelle "Total Pot", en fractions DU FEUTRE.
POT_ROI = (0.34, 0.52, 0.20, 0.40)


def find_felt(img):
    """bbox (x, y, w, h) du feutre ; se replie sur l'image entiere si introuvable."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, FELT_LO, FELT_HI)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE,
                            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31)))
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    h, w = img.shape[:2]
    if not cnts:
        return 0, 0, w, h
    x, y, cw, ch = cv2.boundingRect(max(cnts, key=cv2.contourArea))
    if cw * ch < 0.08 * w * h:          # detection douteuse
        return 0, 0, w, h
    return x, y, cw, ch


def _sub(img, felt, x0, x1, y0, y1):
    """Decoupe une ROI exprimee en fractions du feutre (et non de l'image)."""
    fx, fy, fw, fh = felt
    return img[int(fy + fh * y0):int(fy + fh * y1),
               int(fx + fw * x0):int(fx + fw * x1)]


# ---------------------------------------------------------------- pot
def detect_pot(img, felt):
    """Lit le montant du pot central.

    L'ancienne ROI (0.40-0.60 de la largeur IMAGE) englobait aussi le compteur
    de jetons a droite de l'icone : Tesseract lisait "13501350", puis rendait
    None. La ROI est desormais calee sur le feutre et bornee au seul libelle
    "Total Pot". Plusieurs pretraitements votent, ce qui absorbe les variations
    de fond et les echecs ponctuels d'un psm donne.
    """
    roi = _sub(img, felt, *POT_ROI)
    if roi.size == 0:
        return None
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    # Agrandissement ADAPTATIF : Tesseract decroche sous ~20 px de hauteur de
    # glyphe. Un facteur fixe (x4) echouait sur les captures en petite
    # resolution ; on vise une ROI d'environ 200 px de haut.
    scale = max(2.0, 200.0 / max(1, gray.shape[0]))
    big = cv2.resize(gray, (0, 0), fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)

    variants = [
        cv2.threshold(big, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1],
        cv2.threshold(big, 180, 255, cv2.THRESH_BINARY)[1],
        cv2.threshold(cv2.GaussianBlur(big, (3, 3), 0), 0, 255,
                      cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1],
    ]
    votes = Counter()
    for th in variants:
        for psm in (6, 7, 11):
            txt = pytesseract.image_to_string(
                th, config=f'--psm {psm} -c tessedit_char_whitelist=0123456789').strip()
            for token in txt.split():
                digits = "".join(c for c in token if c.isdigit())
                if digits and len(digits) <= 9:
                    votes[int(digits)] += 1
    return votes.most_common(1)[0][0] if votes else None


# ---------------------------------------------------------------- board
def detect_board_cards(img, felt):
    """Cartes du board (face visible) et street deduite.

    Ajouts par rapport a la version precedente : les candidats sont filtres par
    rapport a la taille MEDIANE des cartes trouvees (un jeton ou un reflet blanc
    ne compte plus pour une carte), et les cartes du hero -- bande large et
    plate en bas du feutre -- sont ecartees par le ratio hauteur/largeur.
    """
    fx, fy, fw, fh = felt
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, WHITE_LO, WHITE_HI)
    mask[:fy, :] = 0
    mask[fy + fh:, :] = 0
    mask[:, :fx] = 0
    mask[:, fx + fw:] = 0

    n, _, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    min_area = 0.004 * fw * fh
    cand = []
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if area < min_area or w == 0:
            continue
        if not 1.15 < h / float(w) < 1.85:      # une carte debout
            continue
        if area / float(w * h) < 0.55:          # rectangle plein, pas un lisere
            continue
        cand.append((x, y, w, h))

    if cand:                                     # coherence de taille entre cartes
        med = np.median([w * h for _, _, w, h in cand])
        cand = [c for c in cand if 0.5 * med < c[2] * c[3] < 1.8 * med]

    cand.sort(key=lambda c: c[0])
    street = {0: "Preflop", 3: "Flop", 4: "Turn", 5: "River"}.get(
        len(cand), f"Indetermine ({len(cand)} cartes)")
    return street, cand


# ---------------------------------------------------------------- joueurs
def detect_opponents(img):
    """Sieges adverses encore en jeu, via le dos rouge des cartes.

    L'ancienne version dilatait un masque rouge LARGE (H 0-10 et 170-180) sur
    toute l'image : elle comptait les coeurs et carreaux du board, les cheveux
    roux d'un avatar, et chaque carte separement -- 17 "joueurs" au lieu de 8.
    Ici le masque cible la teinte propre au dos de carte, et les blobs restants
    sont regroupes par siege.
    """
    h, w = img.shape[:2]
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, BACK_LO, BACK_HI)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE,
                            cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7)))

    n, _, stats, cent = cv2.connectedComponentsWithStats(mask, 8)
    img_area = float(h * w)
    seats = []
    for i in range(1, n):
        x, y, bw, bh, area = stats[i]
        if not (0.0003 * img_area < area < 0.01 * img_area):
            continue
        if bh == 0 or not 0.9 < bw / float(bh) < 4.0:   # paire de dos : large et basse
            continue
        if area / float(bw * bh) < 0.55:
            continue
        if y > 0.78 * h:                                 # barre d'actions (Fold/Raise)
            continue
        seats.append((x, y, bw, bh, cent[i]))

    # Fusion des blobs proches : les deux cartes d'un meme siege = un seul joueur.
    merge_d = 0.045 * w
    seats.sort(key=lambda s: (s[4][1], s[4][0]))
    groups = []
    for s in seats:
        for g in groups:
            if (abs(g[-1][4][0] - s[4][0]) < merge_d
                    and abs(g[-1][4][1] - s[4][1]) < merge_d):
                g.append(s)
                break
        else:
            groups.append([s])
    return [g[0][:4] for g in groups]


# ---------------------------------------------------------------- lecture des cartes
# Rang + enseigne. Le rang passe par Tesseract (vote sur plusieurs psm, filtre
# sur les rangs valides) ; l'enseigne par la forme, car l'OCR ne lit pas les
# symboles. Format de sortie compatible poker_assistant.py : "Kh", "Ts", ...
RANK_SET = {"A", "2", "3", "4", "5", "6", "7", "8", "9", "10", "J", "Q", "K"}
SUIT_NAME = {"h": "coeur", "d": "carreau", "c": "trefle", "s": "pique"}


def _ink_mask(patch):
    """Encre (sombre) sur fond de carte blanc, seuil relatif au blanc local."""
    gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY) if patch.ndim == 3 else patch
    level = np.percentile(gray, 85)              # niveau du blanc de la carte
    return (gray < 0.72 * level).astype(np.uint8) * 255


def _largest_blob(mask):
    """Plus grande composante connexe, recadree ; None si vide."""
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    if n < 2:
        return None
    i = 1 + int(np.argmax(stats[1:, 4]))
    x, y, w, h, _ = stats[i]
    return (lab[y:y + h, x:x + w] == i).astype(np.uint8)


def _width_profile(blob, bands=12):
    """Largeur moyenne normalisee sur `bands` tranches horizontales.

    C'est la signature qui distingue les 4 enseignes :
      coeur   large en haut puis pointe      -> prof[0] eleve
      carreau symetrique haut/bas            -> prof[0] ~ prof[-1]
      trefle  taille marquee (3 lobes)       -> creux dans le profil, pied fin
      pique   elargissement monotone, pied large
    """
    bh, bw = blob.shape
    out = []
    for k in range(bands):
        a = int(bh * k / bands)
        b = max(a + 1, int(bh * (k + 1) / bands))
        out.append(blob[a:b].sum(axis=1).mean() / float(bw))
    return out


def _is_red(patch):
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV).reshape(-1, 3)
    red = ((hsv[:, 0] < 12) | (hsv[:, 0] > 168)) & (hsv[:, 1] > 110)
    return red.mean() > 0.08


def _classify_suit(patch):
    """Enseigne d'un symbole isole ('h', 'd', 'c', 's') ou None."""
    big = cv2.resize(patch, (0, 0), fx=10, fy=10, interpolation=cv2.INTER_CUBIC)
    blob = _largest_blob(_ink_mask(big))
    if blob is None or blob.shape[0] < 8 or blob.shape[1] < 8:
        return None
    p = _width_profile(blob)
    top, bottom = p[0], p[-1]
    if _is_red(patch):
        # coeur : nettement plus large en haut qu'en bas. carreau : symetrique.
        return "h" if top > 2.0 * max(bottom, 0.03) else "d"
    # pique : pied large (botW ~0.28). trefle : pied fin (~0.12).
    return "s" if bottom >= 0.20 else "c"


def _ocr_rank(patch):
    """Rang d'une carte ('A', '10', 'K', ...) ou None, par vote multi-psm."""
    ink = _ink_mask(patch)
    n, _, stats, _ = cv2.connectedComponentsWithStats(ink, 8)
    if n < 2:
        return None
    biggest = stats[1:, 4].max()
    keep = [i for i in range(1, n) if stats[i, 4] > 0.15 * biggest]
    if not keep:
        return None
    x0 = min(stats[i, 0] for i in keep)
    y0 = min(stats[i, 1] for i in keep)
    x1 = max(stats[i, 0] + stats[i, 2] for i in keep)
    y1 = max(stats[i, 1] + stats[i, 3] for i in keep)
    glyph = ink[y0:y1, x0:x1]
    if glyph.size == 0 or glyph.shape[0] < 4:
        return None

    scale = 90.0 / glyph.shape[0]
    glyph = cv2.resize(glyph, (0, 0), fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    glyph = cv2.threshold(glyph, 127, 255, cv2.THRESH_BINARY)[1]
    glyph = cv2.copyMakeBorder(255 - glyph, 30, 30, 30, 30,
                               cv2.BORDER_CONSTANT, value=255)

    votes = Counter()
    for psm in (6, 7, 8, 10, 13):
        txt = pytesseract.image_to_string(
            glyph, config=f'--psm {psm} -c tessedit_char_whitelist=0123456789AJQK')
        token = "".join(c for c in txt if c.isalnum()).upper()
        if token in RANK_SET:
            votes[token] += 1
    return votes.most_common(1)[0][0] if votes else None


def read_board_card(img, box):
    """Lit une carte du board. Renvoie (code, rang, enseigne)."""
    x, y, w, h = box
    card = img[y:y + h, x:x + w]
    rank = _ocr_rank(card[int(h * 0.03):int(h * 0.47), int(w * 0.02):int(w * 0.98)])
    # Gros symbole du bas : le plus propre. Repli sur le petit pip si besoin.
    suit = _classify_suit(card[int(h * 0.48):int(h * 0.97), int(w * 0.10):int(w * 0.95)])
    if suit is None:
        suit = _classify_suit(card[int(h * 0.44):int(h * 0.66), int(w * 0.06):int(w * 0.46)])
    code = (rank + suit) if (rank and suit) else None
    return code, rank, suit


def detect_hero_cards(img):
    """Lit les deux cartes du hero (en bas, inclinees et partiellement masquees).

    Les deux cartes se chevauchent et l'avatar recouvre le gros symbole : on ne
    tente donc pas de les decouper. On localise les glyphes DANS la silhouette
    blanche, on les repartit en deux colonnes, et dans chaque colonne le glyphe
    le plus haut est le rang, le suivant le petit pip d'enseigne.
    """
    h, w = img.shape[:2]
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    white = cv2.inRange(hsv, WHITE_LO, WHITE_HI)
    white[:int(h * 0.60), :] = 0
    white[int(h * 0.88):, :] = 0
    white[:, :int(w * 0.30)] = 0
    white[:, int(w * 0.70):] = 0

    n, lab, stats, _ = cv2.connectedComponentsWithStats(white, 8)
    if n < 2 or stats[1:, 4].max() < 0.002 * h * w:
        return []
    i = 1 + int(np.argmax(stats[1:, 4]))
    X, Y, BW, BH, _ = stats[i]

    # Silhouette pleine des cartes. Enveloppe convexe et non fermeture
    # morphologique : un glyphe colle au bord de la carte (le Q du hero) forme
    # une encoche OUVERTE, qu'une fermeture ne peut pas combler et qui amputait
    # le haut de la lettre.
    comp = (lab == i).astype(np.uint8) * 255
    cnts, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    shape = np.zeros_like(comp)
    cv2.drawContours(shape, [cv2.convexHull(np.vstack(cnts))], -1, 255, -1)
    top_h = int(BH * 0.55)                       # sous cette ligne : plaque de nom
    region = img[Y:Y + top_h, X:X + BW]
    inside = shape[Y:Y + top_h, X:X + BW]
    ink = cv2.bitwise_and(_ink_mask(region), inside)

    # L'enveloppe convexe rattrape aussi des coins de feutre/avatar (les cartes
    # sont inclinees) : on ne garde que ce qui a la forme d'un glyphe.
    n2, _, st2, ce2 = cv2.connectedComponentsWithStats(ink, 8)
    comps = []
    for j in range(1, n2):
        cx, cy, cw, ch, area = st2[j]
        if not (0.0015 * BW * BH < area < 0.06 * BW * BH):
            continue
        if cw == 0 or not 0.45 < ch / float(cw) < 2.5:   # glyphe ~ carre
            continue
        if ch > 0.55 * top_h:                            # trop haut : fond, pas un glyphe
            continue
        comps.append((cx, cy, cw, ch, ce2[j][0]))
    if len(comps) < 2:
        return []

    # Deux colonnes = deux cartes : coupure au plus grand ecart en x.
    comps.sort(key=lambda c: c[4])
    gaps = [(comps[k + 1][4] - comps[k][4], k) for k in range(len(comps) - 1)]
    gap, cut = max(gaps)
    columns = [comps[:cut + 1], comps[cut + 1:]] if gap > 0.12 * BW else [comps]

    cards = []
    for col in columns:
        col.sort(key=lambda c: c[1])             # de haut en bas
        if len(col) < 2:
            continue
        (rx, ry, rw, rh, _), (sx, sy, sw, sh, _) = col[0], col[1]
        pad = 2
        rank = _ocr_rank(region[max(0, ry - pad):ry + rh + pad,
                                max(0, rx - pad):rx + rw + pad])
        suit = _classify_suit(region[max(0, sy - pad):sy + sh + pad,
                                     max(0, sx - pad):sx + sw + pad])
        code = (rank + suit) if (rank and suit) else None
        cards.append((code, rank, suit, (X + rx, Y + ry, rw, rh)))
    return cards


# ---------------------------------------------------------------- orchestration
def read_table(img):
    felt = find_felt(img)
    street, board = detect_board_cards(img, felt)
    opponents = detect_opponents(img)
    read = [read_board_card(img, b) for b in board]
    hero = detect_hero_cards(img)
    return {
        "felt": felt,
        "pot": detect_pot(img, felt),
        "street": street,
        "board_cards": len(board),
        "board_boxes": board,
        "board": [c for c, _, _ in read],          # ex. ['Kh', '5c', '2c', 'Jd', 'Ts']
        "hero": [c for c, _, _, _ in hero],        # ex. ['Ah', 'Qc']
        "hero_boxes": [b for _, _, _, b in hero],
        "opponents": len(opponents),
        "opponent_boxes": opponents,
        "players_in_hand": len(opponents) + 1,     # + le hero
    }


def write_overlay(img, st, path):
    out = img.copy()
    fx, fy, fw, fh = st["felt"]
    cv2.rectangle(out, (fx, fy), (fx + fw, fy + fh), (0, 255, 255), 2)
    for (x, y, w, h), code in zip(st["board_boxes"], st["board"]):
        cv2.rectangle(out, (x, y), (x + w, y + h), (255, 0, 0), 2)
        cv2.putText(out, code or "??", (x, y - 5), cv2.FONT_HERSHEY_SIMPLEX,
                    0.55, (255, 0, 0), 2)
    for (x, y, w, h), code in zip(st["hero_boxes"], st["hero"]):
        cv2.rectangle(out, (x, y), (x + w, y + h), (255, 120, 0), 2)
        cv2.putText(out, code or "??", (x - 4, y - 5), cv2.FONT_HERSHEY_SIMPLEX,
                    0.55, (255, 120, 0), 2)
    for i, (x, y, w, h) in enumerate(st["opponent_boxes"], 1):
        cv2.rectangle(out, (x, y), (x + w, y + h), (0, 0, 255), 2)
        cv2.putText(out, str(i), (x, y - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
    x0, x1, y0, y1 = POT_ROI
    cv2.rectangle(out, (int(fx + fw * x0), int(fy + fh * y0)),
                  (int(fx + fw * x1), int(fy + fh * y1)), (0, 255, 0), 2)
    cv2.imwrite(path, out)


def main():
    ap = argparse.ArgumentParser(description="Lecture d'une table de poker")
    ap.add_argument("image", nargs="?", default="table1.png")
    ap.add_argument("--debug", action="store_true", help="ecrit un calque annote")
    a = ap.parse_args()

    img = cv2.imread(a.image)
    if img is None:
        sys.exit(f"Erreur : image introuvable ({a.image})")

    st = read_table(img)

    def show(cards):
        return " ".join(c if c else "??" for c in cards) or "-"

    print("--- ETAT DE LA TABLE ---")
    print(f"Pot total            : {st['pot'] if st['pot'] is not None else 'Non detecte'}")
    print(f"Etape / Street       : {st['street']} ({st['board_cards']} cartes au board)")
    print(f"Board                : {show(st['board'])}")
    print(f"Main du hero         : {show(st['hero'])}")
    print(f"Adversaires en jeu   : {st['opponents']}")
    print(f"Joueurs dans le coup : {st['players_in_hand']}")

    if a.debug:
        write_overlay(img, st, "_debug_overlay.png")
        print(f"\n[debug] feutre  : {st['felt']}")
        print("[debug] calque  : _debug_overlay.png")


if __name__ == "__main__":
    main()
