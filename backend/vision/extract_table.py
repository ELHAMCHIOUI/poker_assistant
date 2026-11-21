"""Extraction de l'etat d'une table de poker a partir d'une capture d'ecran.

    python -m backend.vision.extract_table table1.png --debug

--debug ecrit un calque annote (_debug_overlay.png) pour recalibrer vite si le
client change de skin ou de resolution.

Les fonctions de detection sont celles du script valide `extract_table.py` ;
ce module y ajoute :
  - la classe `TableExtractor` (etat JSON-serialisable, calque, cache OCR,
    lecture des cartes du board en parallele) utilisee par la boucle temps reel ;
  - la normalisation du rang "10" en "T" (format standard "Ts").
"""
import argparse
import hashlib
import json
import os
import re
import shutil
import sys
import threading
from collections import Counter, OrderedDict
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import pytesseract

from . import card_classifier


def _locate_tesseract():
    """Trouve tesseract.exe : variable TESSERACT_CMD, PATH, puis emplacements Windows."""
    cands = [os.environ.get("TESSERACT_CMD"), shutil.which("tesseract"),
             r"C:\Program Files\Tesseract-OCR\tesseract.exe",
             r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
             os.path.expandvars(r"%LOCALAPPDATA%\Programs\Tesseract-OCR\tesseract.exe")]
    for c in cands:
        if c and os.path.isfile(c):
            return c
    return None


_TESS = _locate_tesseract()
if _TESS:
    pytesseract.pytesseract.tesseract_cmd = _TESS
# Un processus Tesseract par vote, lances en parallele : on evite que chacun
# ouvre en plus son propre pool OpenMP (sur-souscription des coeurs).
os.environ.setdefault("OMP_THREAD_LIMIT", "1")

# Chaque appel Tesseract coute surtout le demarrage du processus (~0.3-0.5 s
# sous Windows) : les votes multi-psm sont lances simultanement. Pool dedie,
# distinct de celui de TableExtractor, pour ne jamais s'auto-bloquer.
TESS_POOL = ThreadPoolExecutor(max_workers=max(4, min(16, (os.cpu_count() or 4))),
                               thread_name_prefix="tess")


def _tess_many(jobs):
    """[(image, config)] -> textes, executes en parallele."""
    futs = [TESS_POOL.submit(pytesseract.image_to_string, im, config=cfg) for im, cfg in jobs]
    return [f.result() for f in futs]


# ---------------------------------------------------------------- cache OCR
# Chaque appel Tesseract lance un processus (~50-100 ms). Le board et le pot
# restent identiques pendant de longues secondes : on memorise le resultat par
# empreinte de l'image d'entree. C'est ce qui rend 2-4 Hz tenables.
class _OcrCache:
    def __init__(self, size=512):
        self.size = size
        self.data = OrderedDict()
        self.lock = threading.Lock()
        self.hits = self.misses = 0

    @staticmethod
    def key(tag, patch):
        p = np.ascontiguousarray(patch)
        h = hashlib.blake2b(p.tobytes(), digest_size=16)
        h.update(repr((tag, p.shape)).encode())
        return h.digest()

    def get(self, k):
        with self.lock:
            if k in self.data:
                self.data.move_to_end(k)
                self.hits += 1
                return True, self.data[k]
            self.misses += 1
            return False, None

    def put(self, k, v):
        with self.lock:
            self.data[k] = v
            self.data.move_to_end(k)
            while len(self.data) > self.size:
                self.data.popitem(last=False)


OCR_CACHE = _OcrCache()


def _cached(tag):
    def deco(fn):
        def wrapper(patch, *args):
            if patch is None or getattr(patch, "size", 0) == 0:
                return fn(patch, *args)
            k = OCR_CACHE.key(tag, patch)
            found, val = OCR_CACHE.get(k)
            if found:
                return val
            val = fn(patch, *args)
            OCR_CACHE.put(k, val)
            return val
        wrapper.__name__ = fn.__name__
        wrapper.__doc__ = fn.__doc__
        return wrapper
    return deco


def _norm_rank(rank):
    return "T" if rank == "10" else rank

# ---------------------------------------------------------------- profil de table
# Tout ce qui depend du client (couleurs, zones, sieges) vit dans un fichier
# JSON : backend/vision/profiles/<nom>.json. Changer de client ou de format de
# table = ecrire un profil, sans toucher au code. Le profil est choisi par la
# variable POKER_PROFILE (nom ou chemin) ou par `load_profile()`.
PROFILE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "profiles")
PROFILE_KEYS = ("FELT_LO", "FELT_HI", "WHITE_LO", "WHITE_HI", "BACK_LO", "BACK_HI",
                "POT_ROI", "POT_BAND", "BOARD_BAND", "CARD_RATIO", "HERO_ROI", "SEATS_ROI",
                "SEAT_ANCHORS", "DEALER_SPOTS", "BET_SPOTS", "BET_HALF", "STACK_ROIS",
                "ACTION_ORDER")
PROFILE = {}


def _tuples(v):
    return tuple(_tuples(x) for x in v) if isinstance(v, list) else v


def load_profile(name="betclic_6max"):
    """Charge un profil (nom dans profiles/ ou chemin) et l'applique au module."""
    path = name if os.path.isfile(name) else os.path.join(PROFILE_DIR, name + ".json")
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    missing = [k for k in PROFILE_KEYS if k not in data]
    if missing:
        raise ValueError(f"profil {path} incomplet : {missing}")
    n = len(data["SEAT_ANCHORS"])
    for k in ("DEALER_SPOTS", "BET_SPOTS", "STACK_ROIS"):
        if len(data[k]) != n:
            raise ValueError(f"profil {path} : {k} doit avoir {n} sieges")
    for k in PROFILE_KEYS:
        globals()[k] = list(data[k]) if k == "ACTION_ORDER" else _tuples(data[k])
    PROFILE.clear()
    PROFILE.update(data, path=path)
    return data


load_profile(os.environ.get("POKER_PROFILE", "betclic_6max"))


def find_felt(img):
    """bbox (x, y, w, h) du feutre ; se replie sur l'image entiere si introuvable."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, FELT_LO, FELT_HI)
    h, w = img.shape[:2]
    # Noyau proportionnel a la largeur (31 px a 1920 px) : a taille fixe, il
    # fusionnait le feutre avec les motifs verts du decor sur une petite fenetre.
    k = max(5, int(round(w * 31 / 1920.0)) | 1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE,
                            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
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
    return _ocr_pot(roi)


@_cached("pot")
def _ocr_pot(roi):
    """OCR du libelle de pot (vote multi-pretraitements x multi-psm)."""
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
    jobs = [(th, f'--psm {psm} -c tessedit_char_whitelist=0123456789')
            for th in variants for psm in (6, 7, 11)]
    for txt in _tess_many(jobs):
        for token in txt.strip().split():
            digits = "".join(c for c in token if c.isdigit())
            if digits and len(digits) <= 9:
                votes[int(digits)] += 1
    return votes.most_common(1)[0][0] if votes else None


# ---------------------------------------------------------------- pot (montant en euros)
_AMOUNT_RE = re.compile(r"(\d{1,6})[,.](\d{2})")


def detect_pot_amount(img, felt):
    """Montant du pot au format Betclic ("Pot total 0,70 EUR" ou "1,45 EUR").

    Le texte blanc de la bande centrale est decoupe en lignes ; chaque ligne
    est lue (en parallele) avec une liste blanche chiffres + virgule, et la
    premiere qui contient un montant "x,yy" l'emporte. Contrairement a
    `detect_pot`, la virgule est conservee : "1,45" vaut 1.45 et non 145.
    Renvoie un float (euros) ou None.
    """
    roi = _sub(img, felt, *POT_BAND)
    if roi.size == 0:
        return None
    return _ocr_amount(roi)


def _text_lines(text):
    """Lignes de texte = paquets de rangees consecutives contenant du blanc."""
    rows = np.where(text.sum(axis=1) > 0)[0]
    if rows.size == 0:
        return []
    lines, start = [], rows[0]
    for a, b in zip(rows[:-1], rows[1:]):
        if b - a > 2:
            lines.append((start, a + 1))
            start = b
    lines.append((start, rows[-1] + 1))
    return lines


def _text_blocks(text):
    """Blocs de texte separes horizontalement par un large vide (colonnes).

    Necessaire car une icone de jetons, plus haute qu'une ligne, peut couvrir
    a la fois la rangee du libelle "Pot total" et celle du montant : la
    decoupe en lignes seule fusionnait alors tout en une ligne.
    """
    cols = np.where(text.sum(axis=0) > 0)[0]
    if cols.size == 0:
        return []
    gap = max(8, int(0.05 * text.shape[1]))
    blocks, start = [], cols[0]
    for a, b in zip(cols[:-1], cols[1:]):
        if b - a > gap:
            blocks.append((start, a + 1))
            start = b
    blocks.append((start, cols[-1] + 1))
    return blocks


@_cached("amount")
def _ocr_amount(roi):
    """Montant ecrit en blanc sur le feutre (pot, mises)."""
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    text = ((hsv[:, :, 2] > 160) & (hsv[:, :, 1] < 80)).astype(np.uint8)
    return _read_amount(text)


@_cached("amount_plaque")
def _ocr_amount_plaque(roi):
    """Montant d'une plaque de joueur : texte clair sur fond sombre, ou l'inverse
    (joueur actif). Le texte est la classe minoritaire d'un seuillage d'Otsu."""
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    if gray.size == 0 or int(gray.max()) - int(gray.min()) < 40:
        return None
    # Petite fenetre : les chiffres font ~12 px. On agrandit AVANT de seuiller,
    # sinon la virgule disparait et les boucles des chiffres se referment.
    scale = max(1.0, 120.0 / gray.shape[0])
    if scale > 1.0:
        gray = cv2.resize(gray, (0, 0), fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    _, th = cv2.threshold(gray, 0, 1, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    text = th if th.mean() < 0.5 else 1 - th
    return _read_amount(text.astype(np.uint8))


def _read_amount(text):
    """Montant lu dans un masque binaire de texte (1 = encre). float ou None."""
    min_h = max(6, 0.06 * text.shape[0])
    # Ordre de priorite des blocs : d'abord celui qui a un libelle au-dessus
    # d'un montant ("Pot total" / "0,79 EUR"), puis les autres du plus central
    # au plus excentre (jetons + montant seuls, apres le preflop).
    blocks = []
    for bx0, bx1 in _text_blocks(text):
        sub = text[:, bx0:bx1]
        lines = [ln for ln in _text_lines(sub) if ln[1] - ln[0] >= min_h]
        labelled = any(lines[k][0] - lines[k - 1][1] < 1.5 * (lines[k][1] - lines[k][0])
                       for k in range(1, len(lines)))
        centre = abs((bx0 + bx1) / 2.0 - text.shape[1] / 2.0)
        blocks.append((not labelled, centre, bx0, sub, lines))
    blocks.sort(key=lambda b: (b[0], b[1]))

    jobs, metas = [], []
    for _, _, bx0, sub, lines in blocks:
        # Du bas vers le haut : le pot est sous les mises et les tapis des
        # joueurs du haut, qui peuvent deborder dans la bande.
        for li in range(len(lines) - 1, -1, -1):
            y0, y1 = lines[li]
            # Libelle juste au-dessus : le montant du pot est le groupe de
            # chiffres aligne sous lui.
            prefer_x = None
            if li > 0:
                ya, yb = lines[li - 1]
                if y0 - yb < 1.5 * (y1 - y0):
                    above = np.where(sub[ya:yb].sum(axis=0) > 0)[0]
                    prefer_x = (above[0] + above[-1]) / 2.0
            glyphs, comma_x = _line_glyphs(sub[y0:y1], prefer_x)
            if not glyphs:
                continue
            x0, x1 = glyphs[0][0], glyphs[-1][0] + glyphs[-1][2]
            crop = 255 - sub[y0:y1, x0:x1] * 255
            scale = 64.0 / crop.shape[0]
            crop = cv2.resize(crop, (0, 0), fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
            crop = cv2.copyMakeBorder(crop, 20, 20, 20, 20, cv2.BORDER_CONSTANT, value=255)
            jobs.append((crop, "--psm 7 -c tessedit_char_whitelist=0123456789,."))
            metas.append((glyphs, comma_x))
    for txt, (glyphs, comma_x) in zip(_tess_many(jobs), metas):
        txt = txt.replace(" ", "").strip()
        m = _AMOUNT_RE.search(txt)
        if m:
            return float(f"{m.group(1)}.{m.group(2)}")
        digits = "".join(c for c in txt if c.isdigit())
        if not digits:
            continue
        # Tesseract perd souvent la virgule (2-3 px). On la retrouve par la
        # geometrie : nombre de chiffres a droite de la petite tache sous la
        # ligne de base. Sans virgule, le montant est entier ("5 EUR").
        if comma_x is not None:
            n_dec = sum(1 for g in glyphs if g[0] > comma_x and not g[4])
            if 1 <= n_dec <= 2 and len(digits) > n_dec:
                return float(f"{digits[:-n_dec]}.{digits[-n_dec:]}")
        n_digit = sum(1 for g in glyphs if not g[4])
        if len(digits) == n_digit:
            return float(digits)
    return None


def _line_glyphs(band, prefer_x=None):
    """Glyphes d'une ligne de texte : (x, y, w, h, est_symbole) tries en x.

    Retire les icones (jetons : plus hautes que le texte ou rondes et larges)
    et le symbole EUR (dernier glyphe, plus large qu'un chiffre isole n'est pas
    fiable : on marque seulement le dernier glyphe s'il suit un espace).
    Renvoie aussi l'abscisse de la virgule si une petite tache basse est vue.
    """
    n, _, st, _ = cv2.connectedComponentsWithStats(band, 8)
    comps = [tuple(int(v) for v in st[i][:5]) for i in range(1, n) if st[i][4] >= 2]
    if not comps:
        return [], None
    big = [c for c in comps if c[3] >= 0.45 * band.shape[0]]
    if not big:
        return [], None
    text_h = float(np.median([c[3] for c in big]))
    # Icones de jetons : plus hautes que le texte, ou nettement plus larges que hautes.
    keep = [c for c in comps if c[3] <= 1.25 * text_h and not (c[2] > 1.3 * c[3] and c[3] > 0.6 * text_h)]
    big = [c for c in keep if c[3] >= 0.5 * text_h]
    if not big:
        return [], None
    # Chiffres alignes sur le haut du texte : ecarte les fragments d'icone de
    # jeton, decales vers le bas quand la fenetre est petite.
    top = float(np.median([c[1] for c in big if c[3] >= 0.8 * text_h] or [c[1] for c in big]))
    big = sorted([c for c in big if abs(c[1] - top) <= 0.25 * text_h], key=lambda c: c[0])
    if not big:
        return [], None
    # Les jetons sont a gauche du texte, separes par un ecart : on garde le
    # dernier groupe de glyphes jointifs (ecart < 0.8 x hauteur de texte).
    groups, cur = [], [big[0]]
    for c in big[1:]:
        if c[0] - (cur[-1][0] + cur[-1][2]) > 0.8 * text_h:
            groups.append(cur)
            cur = [c]
        else:
            cur.append(c)
    groups.append(cur)
    if prefer_x is not None:
        glyphs = min(groups, key=lambda g: abs((g[0][0] + g[-1][0] + g[-1][2]) / 2.0 - prefer_x))
    else:
        glyphs = max(groups, key=lambda g: sum(c[2] * c[3] for c in g))
    # Symbole EUR : dernier glyphe precede d'un espace net.
    out = [list(c[:4]) + [False] for c in glyphs]
    if len(out) >= 2 and out[-1][0] - (out[-2][0] + out[-2][2]) > 0.18 * text_h:
        out[-1][4] = True
    base = max(c[1] + c[3] for c in glyphs)
    gx0, gx1 = glyphs[0][0], glyphs[-1][0] + glyphs[-1][2]
    comma_x = None
    for c in keep:
        x, y, w, h, a = c
        if (h < 0.5 * text_h and w < 0.5 * text_h and gx0 < x < gx1
                and y + h >= base - 0.15 * text_h):
            comma_x = x
    return [tuple(c) for c in out], comma_x


# ---------------------------------------------------------------- mises et tapis par siege
def _roi_px(img, felt, cx, cy, hw, hh):
    """Decoupe centree en (cx, cy), demi-tailles (hw, hh), en fractions du feutre."""
    fx, fy, fw, fh = felt
    h, w = img.shape[:2]
    x0, x1 = int(max(0, fx + (cx - hw) * fw)), int(min(w, fx + (cx + hw) * fw))
    y0, y1 = int(max(0, fy + (cy - hh) * fh)), int(min(h, fy + (cy + hh) * fh))
    return img[y0:y1, x0:x1]


def _bet_job(img, felt, k):
    cx, cy = BET_SPOTS[k]
    roi = _roi_px(img, felt, cx, cy, *BET_HALF)
    if roi.size == 0:
        return None
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    white = (hsv[:, :, 2] > 200) & (hsv[:, :, 1] < 50)
    if white.mean() < 0.02:                     # pas de texte : aucune mise posee
        return None
    return _ocr_amount(roi)


def _stack_job(img, felt, k):
    cx, cy, hw, hh = STACK_ROIS[k]
    roi = _roi_px(img, felt, cx, cy, hw, hh)
    return _ocr_amount_plaque(roi) if roi.size else None


def detect_bets(img, felt, pool=None):
    """Mise posee devant chaque siege (euros, None = aucune), siege 0 = hero."""
    n = len(BET_SPOTS)
    if pool is None:
        return [_bet_job(img, felt, k) for k in range(n)]
    return [f.result() for f in [pool.submit(_bet_job, img, felt, k) for k in range(n)]]


def detect_stacks(img, felt, pool=None):
    """Tapis restant de chaque siege (euros, None = illisible ou siege vide)."""
    n = len(STACK_ROIS)
    if pool is None:
        return [_stack_job(img, felt, k) for k in range(n)]
    return [f.result() for f in [pool.submit(_stack_job, img, felt, k) for k in range(n)]]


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
    # Bande centrale du feutre uniquement : les plaques blanches des joueurs
    # (sur le bord du feutre) ne peuvent plus passer pour une carte.
    bx0, bx1, by0, by1 = BOARD_BAND
    keep = np.zeros_like(mask)
    ya, yb = max(0, int(fy + fh * by0)), int(fy + fh * by1)
    xa, xb = max(0, int(fx + fw * bx0)), int(fx + fw * bx1)
    keep[ya:yb, xa:xb] = mask[ya:yb, xa:xb]
    mask = keep

    n, _, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    min_area = 0.004 * fw * fh
    cand = []
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if area < min_area or w == 0 or h < 0.18 * fh:
            continue
        if area / float(w * h) < 0.55:          # rectangle plein, pas un lisere
            continue
        if 1.15 < h / float(w) < 1.85:          # une carte debout
            cand.append((x, y, w, h))
            continue
        # Cartes jointives (Betclic les colle parfois) : un seul bloc blanc de
        # k largeurs de carte, decoupe en k cartes egales.
        cw = h / CARD_RATIO
        k = int(round(w / cw))
        if 2 <= k <= 5 and abs(w - k * cw) < 0.12 * k * cw:
            step = w / float(k)
            for j in range(k):
                cand.append((int(x + j * step), y, int(step), h))

    if cand:                                     # coherence de taille entre cartes
        med = np.median([w * h for _, _, w, h in cand])
        cand = [c for c in cand if 0.5 * med < c[2] * c[3] < 1.8 * med]

    cand.sort(key=lambda c: c[0])
    street = {0: "Preflop", 3: "Flop", 4: "Turn", 5: "River"}.get(
        len(cand), f"Indetermine ({len(cand)} cartes)")
    return street, cand


# ---------------------------------------------------------------- joueurs
def detect_opponents(img, felt=None):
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
    if felt is not None:
        # Gabarit Betclic : tailles et zone relatives au feutre. Exclut les
        # badges rouges du client (solde "+8,50 EUR"), hors de la zone des sieges.
        fx, fy, fw, fh = felt
        sx0, sx1, sy0, sy1 = SEATS_ROI
        lo, hi = 0.0008 * fw * fh, 0.02 * fw * fh
    else:
        lo, hi = 0.0003 * img_area, 0.01 * img_area
    seats = []
    for i in range(1, n):
        x, y, bw, bh, area = stats[i]
        if not (lo < area < hi):
            continue
        if felt is not None:
            cx, cy = cent[i]
            if not (fx + fw * sx0 < cx < fx + fw * sx1 and fy + fh * sy0 < cy < fy + fh * sy1):
                continue
        if bh == 0 or not 0.9 < bw / float(bh) < 4.0:   # paire de dos : large et basse
            continue
        # Sur les sieges lateraux de Betclic, les deux dos sont decales et en
        # partie caches par la plaque du nom : remplissage mesure 0.49. La zone
        # des sieges (SEATS_ROI) filtre deja les faux positifs, d'ou le seuil
        # plus bas avec le gabarit.
        if area / float(bw * bh) < (0.55 if felt is None else 0.40):
            continue
        if felt is None and y > 0.78 * h:                # barre d'actions (Fold/Raise)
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


# ---------------------------------------------------------------- bouton donneur et positions
def detect_dealer_button(img, felt):
    """Bouton "D" : petit disque gris clair contenant un D sombre.

    Signature mesuree : rayon ~1.2 % de la largeur du feutre, circularite
    0.74-0.78, 24-31 % de pixels sombres (le D). Les icones de jetons ont la
    meme taille mais contiennent du rouge sature : elles sont ecartees.
    Renvoie (cx, cy, r, siege) ou None ; siege = index dans SEAT_ANCHORS.
    """
    fx, fy, fw, fh = felt
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    light = ((hsv[:, :, 1] < 60) & (hsv[:, :, 2] > 150)).astype(np.uint8) * 255
    light = cv2.morphologyEx(light, cv2.MORPH_CLOSE,
                             cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    cnts, _ = cv2.findContours(light, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best = None
    for c in cnts:
        (cx, cy), r = cv2.minEnclosingCircle(c)
        if not (0.008 * fw < r < 0.018 * fw):
            continue
        rx, ry = (cx - fx) / fw, (cy - fy) / fh
        if not (-0.10 < rx < 1.10 and -0.15 < ry < 1.00):      # sur le bord du feutre
            continue
        if cv2.contourArea(c) / (np.pi * r * r) < 0.65:       # un disque
            continue
        disk = np.zeros(light.shape, np.uint8)
        cv2.circle(disk, (int(cx), int(cy)), max(1, int(r * 0.8)), 255, -1)
        inside = hsv[disk > 0]
        dark = float((inside[:, 2] < 120).mean())
        red = float(((inside[:, 1] > 100) & (inside[:, 2] > 100)).mean())
        if not (0.12 < dark < 0.50) or red > 0.10:            # le "D", pas un jeton
            continue
        seat, dist = min(((k, (rx - sx) ** 2 + (ry - sy) ** 2)
                          for k, (sx, sy) in enumerate(DEALER_SPOTS)), key=lambda t: t[1])
        if dist > 0.12 ** 2:
            continue
        if best is None or dist < best[4]:
            best = (int(cx), int(cy), int(r), seat, dist)
    return best[:4] if best else None


def detect_seats(img, felt):
    """Sieges occupes : une plaque de nom contient du texte (blanc ou grise).

    Densite de pixels de texte autour de chaque SEAT_ANCHORS : 0.13 a 1.0
    pour un siege occupe (meme un joueur couche, plaque grisee), 0.0 pour un
    siege vide. Le siege du hero (index 0) est toujours occupe.
    """
    fx, fy, fw, fh = felt
    h, w = img.shape[:2]
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    text = (hsv[:, :, 2] > 110) & (hsv[:, :, 1] < 60)
    occupied = []
    for k, (ax, ay) in enumerate(SEAT_ANCHORS):
        cx, cy = fx + ax * fw, fy + ay * fh
        x0, x1 = int(max(0, cx - 0.055 * fw)), int(min(w, cx + 0.055 * fw))
        y0, y1 = int(max(0, cy - 0.05 * fh)), int(min(h, cy + 0.05 * fh))
        dens = float(text[y0:y1, x0:x1].mean()) if x1 > x0 and y1 > y0 else 0.0
        occupied.append(k == 0 or dens > 0.06)
    return occupied


def assign_positions(occupied, dealer_seat):
    """Positions de chaque siege a partir du donneur, dans le sens horaire.

    Le donneur est BTN, le suivant SB, puis BB, puis UTG, HJ, CO selon le
    nombre de joueurs (on garde les n dernieres places de ACTION_ORDER).
    En tete-a-tete, le donneur est BTN (et petite blinde), l'autre BB.
    Renvoie une liste (position ou None par siege), ou None si le donneur
    n'est pas sur un siege occupe.
    """
    if dealer_seat is None or not occupied[dealer_seat]:
        return None
    n_seats = len(occupied)
    seats = [(dealer_seat + k) % n_seats for k in range(n_seats)]
    seats = [s_ for s_ in seats if occupied[s_]]            # du donneur, sens horaire
    n = len(seats)
    if n < 2:
        return None
    names = ["BTN", "BB"] if n == 2 else ACTION_ORDER[-n:]
    i = names.index("BTN")
    names = names[i:] + names[:i]                           # BTN, SB, BB, UTG...
    out = [None] * n_seats
    for s_, name in zip(seats, names):
        out[s_] = name
    return out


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


# Lecture des cartes : "auto" = classifieur si son modele existe et qu'il est
# sur de lui, sinon modeles de rangs, sinon Tesseract / regles geometriques.
# Les autres modes isolent une methode, pour la comparer (tools/evaluate.py).
CARD_MODE = "auto"                       # auto | classifier | templates | ocr
CLASSIFIER = card_classifier.load()
CLASSIFIER_MIN_RANK = 0.90               # confiance minimale pour accepter le classifieur
CLASSIFIER_MIN_SUIT = 0.80
CARD_STATS = {"rank_classifier": 0, "suit_classifier": 0, "suit_rules": 0}
# Si c'est une liste, chaque lecture y depose (type, glyphe binaire, rouge ?) :
# c'est ainsi que tools/train_cards.py recolte ses exemples.
TAP = None


def suit_blob(patch):
    """Symbole d'enseigne isole (masque binaire recadre) ou None."""
    big = cv2.resize(patch, (0, 0), fx=10, fy=10, interpolation=cv2.INTER_CUBIC)
    blob = _largest_blob(_ink_mask(big))
    if blob is None or blob.shape[0] < 8 or blob.shape[1] < 8:
        return None
    return blob


def rank_glyph(patch):
    """Glyphe du rang isole (masque binaire recadre) ou None."""
    ink = _ink_mask(patch)
    n, _, stats, _ = cv2.connectedComponentsWithStats(ink, 8)
    if n < 2:
        return None
    big = 1 + int(np.argmax(stats[1:, 4]))
    biggest = stats[big, 4]
    top, bottom = stats[big, 1], stats[big, 1] + stats[big, 3]

    def same_line(i):
        # Le haut du symbole d'enseigne (les deux lobes d'un coeur) se trouve
        # juste sous le rang : sans ce filtre il entrait dans le glyphe, et le
        # classifieur avait appris "lobes dessous = 2" (5 de coeur lu 2 de
        # coeur). On ne garde que l'encre sur la ligne du rang ; le "1" et le
        # "0" d'un 10, cote a cote, restent ensemble.
        y, h = stats[i, 1], stats[i, 3]
        return min(y + h, bottom) - max(y, top) >= 0.5 * h

    keep = [i for i in range(1, n) if stats[i, 4] > 0.15 * biggest and same_line(i)]
    if not keep:
        return None
    x0 = min(stats[i, 0] for i in keep)
    y0 = min(stats[i, 1] for i in keep)
    x1 = max(stats[i, 0] + stats[i, 2] for i in keep)
    y1 = max(stats[i, 1] + stats[i, 3] for i in keep)
    glyph = ink[y0:y1, x0:x1]
    if glyph.size == 0 or glyph.shape[0] < 4:
        return None
    return glyph


def _cached_mode(tag):
    """Comme _cached, mais la cle depend du mode de lecture (les resultats different)."""
    def deco(fn):
        def wrapper(patch, *args):
            if patch is None or getattr(patch, "size", 0) == 0:
                return fn(patch, *args)
            k = OCR_CACHE.key((tag, CARD_MODE, TAP is not None), patch)
            found, val = OCR_CACHE.get(k)
            if found and TAP is None:
                return val
            val = fn(patch, *args)
            OCR_CACHE.put(k, val)
            return val
        wrapper.__name__, wrapper.__doc__ = fn.__name__, fn.__doc__
        return wrapper
    return deco


@_cached_mode("suit")
def _classify_suit(patch):
    """Enseigne d'un symbole isole ('h', 'd', 'c', 's') ou None."""
    blob = suit_blob(patch)
    if blob is None:
        return None
    red = _is_red(patch)
    if TAP is not None:
        TAP.append(("suit", blob.copy(), red))
    if CLASSIFIER is not None and CARD_MODE in ("auto", "classifier"):
        suit, conf = CLASSIFIER.predict_suit(blob, red)
        if conf >= CLASSIFIER_MIN_SUIT or CARD_MODE == "classifier":
            CARD_STATS["suit_classifier"] += 1
            return suit
    CARD_STATS["suit_rules"] += 1
    p = _width_profile(blob)
    top, bottom = p[0], p[-1]
    if red:
        # Le carreau est pointu en haut (2e tranche ~0.25 de large), le coeur a
        # deja ses deux lobes (~0.8). Ce critere tient meme quand la pointe du
        # bas est coupee (cartes du hero masquees par la plaque du nom), ce qui
        # mettait en defaut l'ancien test "haut > 2 x bas".
        return "h" if p[1] > 0.55 or top > 2.0 * max(bottom, 0.03) and p[1] > 0.45 else "d"
    # Pique : pointe en haut puis elargissement regulier (tranches 2 -> 4 :
    # 0.33 -> 0.66). Trefle : lobe du haut rond, de largeur quasi constante
    # (0.44 -> 0.53). Ecart mesure : 0.26-0.35 (pique) contre 0.06-0.11
    # (trefle). Comme pour le coeur, ce critere ne regarde que le haut du
    # symbole : l'ancien test sur le pied ("pied large = pique") echouait sur
    # les cartes du hero, dont la tige du trefle est coupee par la plaque.
    return "s" if p[3] - p[1] >= 0.20 else "c"


# ---------------------------------------------------------------- modeles de rangs appris
# Un modele = glyphe binaire d'un rang, normalise en 24 x 32. Une lecture par
# correlation normalisee coute ~1 ms au lieu de 5 processus Tesseract
# (~400 ms). Chaque rang lu par Tesseract avec une majorite nette (>= 3 votes
# sur 5) est PROPOSE comme nouveau modele, dans un dossier d'attente : il n'est
# utilise qu'apres validation humaine.
TEMPLATE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "templates", "ranks")
# Un modele appris automatiquement n'est PAS utilise tel quel : une mauvaise
# lecture polluerait toutes les suivantes. Il attend dans ce dossier d'etre
# valide (python tools/validate_templates.py).
PENDING_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "templates", "pending")
TEMPLATE_SIZE = (24, 32)                 # largeur, hauteur
TEMPLATE_MIN_SCORE = 0.86                # correlation minimale pour accepter
TEMPLATE_MAX_PER_RANK = 6
TEMPLATE_STATS = {"template": 0, "ocr": 0, "learned": 0}


class _RankTemplates:
    def __init__(self, folder, pending=None):
        self.folder = folder
        self.pending = pending or PENDING_DIR
        self.lock = threading.Lock()
        self.items = []                  # (rang, glyphe float32 centre-reduit)
        if os.path.isdir(folder):
            for name in sorted(os.listdir(folder)):
                if name.endswith(".png"):
                    im = cv2.imdecode(np.fromfile(os.path.join(folder, name), np.uint8),
                                      cv2.IMREAD_GRAYSCALE)
                    if im is not None:
                        self.items.append((name.split("_")[0], self._prep(im)))

    @staticmethod
    def norm(glyph_bin):
        """Glyphe binaire (encre = 255) recadre -> image 24 x 32 uint8."""
        return cv2.resize(glyph_bin, TEMPLATE_SIZE, interpolation=cv2.INTER_AREA)

    @staticmethod
    def _prep(img):
        v = img.astype(np.float32)
        v -= v.mean()
        n = np.linalg.norm(v)
        return v / n if n > 0 else v

    def match(self, glyph_bin):
        """-> (rang, score) du meilleur modele, ou (None, 0)."""
        g = self._prep(self.norm(glyph_bin))
        best, score = None, 0.0
        with self.lock:
            for rank, t in self.items:
                s = float((g * t).sum())             # correlation normalisee
                if s > score:
                    best, score = rank, s
        return best, score

    def learn(self, rank, glyph_bin):
        """Propose un nouveau modele : ecrit dans le dossier d'attente, sans l'activer."""
        im = self.norm(glyph_bin)
        p = self._prep(im)
        with self.lock:
            same = [t for r, t in self.items if r == rank]
            # inutile de proposer un quasi-doublon, ni plus de N modeles par rang
            if len(same) >= TEMPLATE_MAX_PER_RANK or any(float((p * t).sum()) > 0.97 for t in same):
                return False
        name = f"{rank}_{hashlib.blake2b(im.tobytes(), digest_size=4).hexdigest()}.png"
        path = os.path.join(self.pending, name)
        if os.path.exists(path):
            return False
        os.makedirs(self.pending, exist_ok=True)
        ok, buf = cv2.imencode(".png", im)
        if ok:
            buf.tofile(path)
        return bool(ok)

    def accept(self, name, rank=None):
        """Valide un modele en attente (eventuellement avec un rang corrige) et l'active."""
        src = os.path.join(self.pending, name)
        im = cv2.imdecode(np.fromfile(src, np.uint8), cv2.IMREAD_GRAYSCALE)
        if im is None:
            raise FileNotFoundError(src)
        rank = rank or name.split("_")[0]
        os.makedirs(self.folder, exist_ok=True)
        dst = os.path.join(self.folder, f"{rank}_{name.split('_', 1)[1]}")
        os.replace(src, dst)
        with self.lock:
            self.items.append((rank, self._prep(im)))
        return dst

    def reject(self, name):
        os.remove(os.path.join(self.pending, name))

    def pending_names(self):
        if not os.path.isdir(self.pending):
            return []
        return sorted(n for n in os.listdir(self.pending) if n.endswith(".png"))


RANK_TEMPLATES = _RankTemplates(TEMPLATE_DIR)


@_cached_mode("rank")
def _ocr_rank(patch):
    """Rang d'une carte ('A', '10', 'K', ...) ou None.

    Classifieur s'il est sur de lui ; sinon modele appris si la correlation
    est suffisante ; sinon vote multi-psm Tesseract (qui propose alors un
    nouveau modele, a valider).
    """
    glyph = rank_glyph(patch)
    if glyph is None:
        return None
    raw_glyph = glyph.copy()
    if TAP is not None:
        TAP.append(("rank", raw_glyph.copy(), None))
    if CLASSIFIER is not None and CARD_MODE in ("auto", "classifier"):
        rank, conf = CLASSIFIER.predict_rank(raw_glyph)
        if conf >= CLASSIFIER_MIN_RANK or CARD_MODE == "classifier":
            CARD_STATS["rank_classifier"] += 1
            return rank
    if CARD_MODE in ("auto", "templates"):
        rank, score = RANK_TEMPLATES.match(raw_glyph)
        if rank is not None and score >= TEMPLATE_MIN_SCORE:
            TEMPLATE_STATS["template"] += 1
            return rank

    scale = 90.0 / glyph.shape[0]
    glyph = cv2.resize(glyph, (0, 0), fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    glyph = cv2.threshold(glyph, 127, 255, cv2.THRESH_BINARY)[1]
    glyph = cv2.copyMakeBorder(255 - glyph, 30, 30, 30, 30,
                               cv2.BORDER_CONSTANT, value=255)

    votes = Counter()
    jobs = [(glyph, f'--psm {psm} -c tessedit_char_whitelist=0123456789AJQK')
            for psm in (6, 7, 8, 10, 13)]
    for txt in _tess_many(jobs):
        token = "".join(c for c in txt if c.isalnum()).upper()
        if token in RANK_SET:
            votes[token] += 1
    TEMPLATE_STATS["ocr"] += 1
    if not votes:
        return None
    best, n_votes = votes.most_common(1)[0]
    if n_votes >= 3 and CARD_MODE == "auto" and RANK_TEMPLATES.learn(best, raw_glyph):
        TEMPLATE_STATS["learned"] += 1
    return best


def read_board_card(img, box):
    """Lit une carte du board. Renvoie (code, rang, enseigne)."""
    x, y, w, h = box
    card = img[y:y + h, x:x + w]
    rank = _ocr_rank(card[int(h * 0.03):int(h * 0.47), int(w * 0.02):int(w * 0.98)])
    # Gros symbole du bas : le plus propre. Repli sur le petit pip si besoin.
    suit = _classify_suit(card[int(h * 0.48):int(h * 0.97), int(w * 0.10):int(w * 0.95)])
    if suit is None:
        suit = _classify_suit(card[int(h * 0.44):int(h * 0.66), int(w * 0.06):int(w * 0.46)])
    code = (_norm_rank(rank) + suit) if (rank and suit) else None
    return code, rank, suit


def detect_hero_cards(img, felt=None):
    """Lit les deux cartes du hero (en bas, inclinees et partiellement masquees).

    Les deux cartes se chevauchent et l'avatar recouvre le gros symbole : on ne
    tente donc pas de les decouper. On localise les glyphes DANS la silhouette
    blanche, on les repartit en deux colonnes, et dans chaque colonne le glyphe
    le plus haut est le rang, le suivant le petit pip d'enseigne.
    """
    h, w = img.shape[:2]
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    white = cv2.inRange(hsv, WHITE_LO, WHITE_HI)
    if felt is None:
        # Ancien cadrage : fractions de l'IMAGE (capture serree sur la table).
        y0, y1, x0, x1 = int(h * 0.60), int(h * 0.88), int(w * 0.30), int(w * 0.70)
        top_max = h
    else:
        # Gabarit Betclic : les cartes du hero debordent SOUS le feutre ; la
        # zone est mesuree en fractions du feutre, donc independante du cadrage.
        fx, fy, fw, fh = felt
        hx0, hx1, hy0, hy1 = HERO_ROI
        y0, y1 = max(0, int(fy + fh * hy0)), min(h, int(fy + fh * hy1))
        x0, x1 = max(0, int(fx + fw * hx0)), min(w, int(fx + fw * hx1))
        top_max = fy + fh * 1.0      # la plaque du nom commence sous cette ligne
    roi = np.zeros_like(white)
    roi[y0:y1, x0:x1] = white[y0:y1, x0:x1]
    white = roi

    n, lab, stats, _ = cv2.connectedComponentsWithStats(white, 8)
    ok = [j for j in range(1, n)
          if stats[j, 1] < top_max and stats[j, 4] >= 0.002 * h * w]
    if not ok:
        return []
    i = max(ok, key=lambda j: stats[j, 4])
    X, Y, BW, BH, _ = stats[i]

    # Silhouette pleine des cartes. Enveloppe convexe et non fermeture
    # morphologique : un glyphe colle au bord de la carte (le Q du hero) forme
    # une encoche OUVERTE, qu'une fermeture ne peut pas combler et qui amputait
    # le haut de la lettre.
    comp = (lab == i).astype(np.uint8) * 255
    cnts, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    shape = np.zeros_like(comp)
    cv2.drawContours(shape, [cv2.convexHull(np.vstack(cnts))], -1, 255, -1)
    # Sous cette ligne : plaque de nom. Sur Betclic, la plaque coupe deja les
    # cartes (silhouette courte) : on garde presque toute la hauteur, sinon le
    # rang parait "trop haut" et le petit symbole de couleur est perdu.
    top_h = int(BH * (0.55 if felt is None else 0.92))
    # Pour la meme raison, un rang Betclic occupe une plus grande part de la silhouette.
    max_area = 0.06 if felt is None else 0.10
    region = img[Y:Y + top_h, X:X + BW]
    inside = shape[Y:Y + top_h, X:X + BW]
    ink = cv2.bitwise_and(_ink_mask(region), inside)

    # L'enveloppe convexe rattrape aussi des coins de feutre/avatar (les cartes
    # sont inclinees) : on ne garde que ce qui a la forme d'un glyphe.
    n2, _, st2, ce2 = cv2.connectedComponentsWithStats(ink, 8)
    comps = []
    for j in range(1, n2):
        cx, cy, cw, ch, area = st2[j]
        if not (0.0015 * BW * BH < area < max_area * BW * BH):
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
        # Le rang "10" est fait de DEUX glyphes cote a cote ("1" et "0") : tout
        # glyphe dont le haut est sur la meme ligne que le plus haut appartient
        # au rang, et la boite du rang est leur union. Sans ce regroupement, le
        # "0" etait lu comme rang et le "1" comme couleur.
        top = col[0]
        rank_line = [c for c in col if c[1] < top[1] + 0.5 * top[3]]
        below = [c for c in col if c not in rank_line]
        if not below:
            continue
        rx = min(c[0] for c in rank_line)
        ry = min(c[1] for c in rank_line)
        rw = max(c[0] + c[2] for c in rank_line) - rx
        rh = max(c[1] + c[3] for c in rank_line) - ry
        sx, sy, sw, sh, _ = below[0]
        pad = 2
        rank = _ocr_rank(region[max(0, ry - pad):ry + rh + pad,
                                max(0, rx - pad):rx + rw + pad])
        suit = _classify_suit(region[max(0, sy - pad):sy + sh + pad,
                                     max(0, sx - pad):sx + sw + pad])
        code = (_norm_rank(rank) + suit) if (rank and suit) else None
        cards.append((code, rank, suit, (X + rx, Y + ry, rw, rh)))
    return cards


# ---------------------------------------------------------------- orchestration
def read_table(img):
    felt = find_felt(img)
    street, board = detect_board_cards(img, felt)
    opponents = detect_opponents(img, felt)
    read = [read_board_card(img, b) for b in board]
    hero = detect_hero_cards(img, felt)
    return {
        "felt": felt,
        "pot": detect_pot_amount(img, felt),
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


def draw_overlay(img, st, copy=True):
    """Dessine le calque de detection et renvoie l'image annotee.

    `st` peut venir d'une frame anterieure : la boucle temps reel redessine les
    dernieres detections sur chaque frame du flux, a la cadence video.
    """
    out = img.copy() if copy else img
    t = max(2, out.shape[1] // 700)               # traits lisibles apres reduction
    fs = 0.55 * t / 2
    fx, fy, fw, fh = st["felt"]
    cv2.rectangle(out, (fx, fy), (fx + fw, fy + fh), (0, 255, 255), t)
    for (x, y, w, h), code in zip(st["board_boxes"], st["board"]):
        cv2.rectangle(out, (x, y), (x + w, y + h), (255, 0, 0), t)
        cv2.putText(out, code or "??", (x, y - 5), cv2.FONT_HERSHEY_SIMPLEX,
                    fs, (255, 0, 0), t)
    for (x, y, w, h), code in zip(st["hero_boxes"], st["hero"]):
        cv2.rectangle(out, (x, y), (x + w, y + h), (255, 120, 0), t)
        cv2.putText(out, code or "??", (x - 4, y - 5), cv2.FONT_HERSHEY_SIMPLEX,
                    fs, (255, 120, 0), t)
    for i, (x, y, w, h) in enumerate(st["opponent_boxes"], 1):
        cv2.rectangle(out, (x, y), (x + w, y + h), (0, 0, 255), t)
        cv2.putText(out, str(i), (x, y - 4), cv2.FONT_HERSHEY_SIMPLEX, fs, (0, 0, 255), t)
    x0, x1, y0, y1 = POT_BAND                     # la zone reellement lue par detect_pot_amount
    cv2.rectangle(out, (int(fx + fw * x0), int(fy + fh * y0)),
                  (int(fx + fw * x1), int(fy + fh * y1)), (0, 255, 0), t)
    d = st.get("dealer")
    if d:
        cv2.circle(out, (d["x"], d["y"]), d["r"] + 3 * t, (255, 0, 255), t)
        label = st.get("hero_position") or "?"
        cv2.putText(out, f"D  hero={label}", (d["x"] + d["r"] + 4 * t, d["y"] + 4 * t),
                    cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 0, 255), t)
    for k, b in enumerate(st.get("bets") or []):
        if b is not None and k < len(BET_SPOTS):
            cx, cy = BET_SPOTS[k]
            hw, hh = BET_HALF
            cv2.rectangle(out, (int(fx + fw * (cx - hw)), int(fy + fh * (cy - hh))),
                          (int(fx + fw * (cx + hw)), int(fy + fh * (cy + hh))), (0, 200, 255), t)
            cv2.putText(out, f"{b:g}", (int(fx + fw * (cx - hw)), int(fy + fh * (cy - hh)) - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, fs, (0, 200, 255), t)
    pot = st.get("pot")
    cv2.putText(out, f"POT {pot if pot is not None else '?'}",
                (int(fx + fw * x0), int(fy + fh * y0) - 6),
                cv2.FONT_HERSHEY_SIMPLEX, fs, (0, 255, 0), t)
    return out


def write_overlay(img, st, path):
    cv2.imwrite(path, draw_overlay(img, st))


# ---------------------------------------------------------------- classe reutilisable
STREETS = {0: "preflop", 3: "flop", 4: "turn", 5: "river"}


class TableExtractor:
    """Pipeline d'extraction reutilisable par la boucle temps reel.

    - meme logique que `read_table`, mais les cartes du board sont lues en
      parallele (chaque lecture = plusieurs processus Tesseract) ;
    - cache OCR partage : une carte deja lue n'est jamais re-OCRisee ;
    - sortie JSON-serialisable (entiers Python, listes) + horodatage des etapes.
    """

    def __init__(self, workers=4):
        self.pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="ocr")
        if not _TESS:
            print("[vision] ATTENTION : tesseract introuvable (TESSERACT_CMD, PATH)",
                  file=sys.stderr)

    @staticmethod
    def tesseract_available():
        return _TESS is not None

    def analyze(self, img):
        import time
        t0 = time.perf_counter()
        felt = find_felt(img)
        street, board = detect_board_cards(img, felt)
        opponents = detect_opponents(img, felt)
        dealer = detect_dealer_button(img, felt)
        occupied = detect_seats(img, felt)
        positions = assign_positions(occupied, dealer[3] if dealer else None)
        f_board = [self.pool.submit(read_board_card, img, b) for b in board]
        f_hero = self.pool.submit(detect_hero_cards, img, felt)
        f_pot = self.pool.submit(detect_pot_amount, img, felt)
        f_bets = [self.pool.submit(_bet_job, img, felt, k) for k in range(len(BET_SPOTS))]
        # Tapis : seulement les sieges occupes (un siege vide n'a pas de plaque).
        f_stacks = [self.pool.submit(_stack_job, img, felt, k) if occupied[k] else None
                    for k in range(len(STACK_ROIS))]
        read = [f.result() for f in f_board]
        hero = f_hero.result()
        pot = f_pot.result()
        bets = [f.result() for f in f_bets]
        stacks = [f.result() if f is not None else None for f in f_stacks]
        h, w = img.shape[:2]

        def box(b):
            return [int(v) for v in b[:4]]

        board_codes = [c for c, _, _ in read]
        hero_codes = [c for c, _, _, _ in hero]
        return {
            "image_size": [int(w), int(h)],
            "felt": box(felt),
            "pot": pot,                                   # euros (float) ou None
            "street": street,
            "street_key": STREETS.get(len(board), "unknown"),
            "board_cards": len(board),
            "board_boxes": [box(b) for b in board],
            "board": board_codes,
            "hero": hero_codes,
            "hero_boxes": [box(b) for _, _, _, b in hero],
            "opponents": len(opponents),
            "opponent_boxes": [box(b) for b in opponents],
            "dealer": None if dealer is None else {"x": dealer[0], "y": dealer[1],
                                                    "r": dealer[2], "seat": dealer[3]},
            "seats": [{"seat": k, "occupied": occupied[k],
                       "position": positions[k] if positions else None,
                       "bet": bets[k], "stack": stacks[k]}
                      for k in range(len(occupied))],
            "bets": bets,                                 # mise posee par siege (euros ou None)
            "stacks": stacks,                             # tapis par siege (euros ou None)
            "hero_position": positions[0] if positions else None,
            "players_in_hand": len(opponents) + 1,
            "board_complete": all(board_codes) and len(board_codes) in (0, 3, 4, 5),
            "hero_complete": len(hero_codes) == 2 and all(hero_codes),
            "analysis_ms": round((time.perf_counter() - t0) * 1000, 1),
            "ocr_cache": {"hits": OCR_CACHE.hits, "misses": OCR_CACHE.misses},
        }

    def annotate(self, img, st, copy=True):
        return draw_overlay(img, st, copy=copy)

    def close(self):
        self.pool.shutdown(wait=False, cancel_futures=True)


def main():
    ap = argparse.ArgumentParser(description="Lecture d'une table de poker")
    ap.add_argument("image", nargs="?", default="table1.png")
    ap.add_argument("--debug", action="store_true", help="ecrit un calque annote")
    a = ap.parse_args()

    img = cv2.imdecode(np.fromfile(a.image, dtype=np.uint8), cv2.IMREAD_COLOR)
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
