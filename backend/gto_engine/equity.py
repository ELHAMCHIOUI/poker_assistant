"""Evaluateur 7 cartes vectorise (NumPy) + equite Monte Carlo.

Encodage des cartes : entier 0..51, rang = c // 4 (0 = deux ... 12 = as),
couleur = c % 4 (0 = c, 1 = d, 2 = h, 3 = s). Une main de 7 cartes recoit un
score entier : plus grand = meilleure main. Le score encode la categorie sur
les bits hauts puis 5 departages de 4 bits chacun.

Evaluer 100 000 mains de 7 cartes prend ~30-60 ms : une simulation de 10 000
tirages a 3 adversaires reste bien sous 100 ms.
"""
import numpy as np

RANKS = "23456789TJQKA"
SUITS = "cdhs"
CAT_NAMES = ["Hauteur", "Paire", "Deux paires", "Brelan", "Quinte",
             "Couleur", "Full", "Carré", "Quinte flush"]


def card_to_int(code):
    """'Ah' -> 50. Accepte '10h'."""
    code = code.strip()
    if code[:2] == "10":
        code = "T" + code[2:]
    return RANKS.index(code[0].upper()) * 4 + SUITS.index(code[1].lower())


def int_to_card(c):
    return RANKS[c // 4] + SUITS[c % 4]


# ---------------------------------------------------------------- tables de 8192 masques
def _build_tables():
    straight = np.full(8192, -1, dtype=np.int32)    # rang haut de la meilleure quinte
    top5 = np.zeros(8192, dtype=np.int32)           # 5 rangs les plus hauts, encodes
    for m in range(8192):
        for hi in range(12, 3, -1):
            need = ((1 << 5) - 1) << (hi - 4)
            if m & need == need:
                straight[m] = hi
                break
        else:
            if m & 0b1000000001111 == 0b1000000001111:   # roue A-2-3-4-5
                straight[m] = 3
        ranks = [r for r in range(12, -1, -1) if m >> r & 1][:5]
        v = 0
        for r in ranks:
            v = v * 16 + r
        v <<= 4 * (5 - len(ranks))
        top5[m] = v
    return straight, top5


STRAIGHT_HI, TOP5 = _build_tables()
_SHIFT = 16 ** 5


def rank_score(ranks):
    """Score SANS couleur d'une main donnee par ses rangs. ranks : (N, k) -> (N,) int64.

    Sert seul quand la couleur est traitee a part (rangecalc) : le score ne
    depend que du multi-ensemble des rangs.
    """
    ranks = np.asarray(ranks).astype(np.int32)
    n, k = ranks.shape
    rows = np.arange(n)

    # Comptages par rang : k affectations indexees, pas de tenseur (N, k, 13).
    counts = np.zeros((n, 13), dtype=np.int32)
    rmask = np.zeros(n, dtype=np.int32)
    for j in range(k):
        counts[rows, ranks[:, j]] += 1
        rmask |= 1 << ranks[:, j]

    # Groupes tries par (multiplicite, rang) decroissants.
    key = np.where(counts > 0, counts * 16 + np.arange(13, dtype=np.int32), -1)
    key = -np.sort(-key, axis=1)[:, :5]
    valid = key >= 0
    c = np.where(valid, key >> 4, 0).astype(np.int64)
    r = np.where(valid, key & 15, 0).astype(np.int64)
    c0, c1 = c[:, 0], c[:, 1]
    r0, r1, r2, r3 = r[:, 0], r[:, 1], r[:, 2], r[:, 3]
    P4, P3, P2 = 16 ** 4, 16 ** 3, 16 ** 2

    # Apres un carre / deux paires, le departage est le plus haut rang restant,
    # quel que soit son groupe ; ailleurs les groupes restants sont des cartes
    # isolees deja triees par rang.
    best_rest1 = np.max(np.where(valid[:, 1:], r[:, 1:], 0), axis=1)
    best_rest2 = np.max(np.where(valid[:, 2:], r[:, 2:], 0), axis=1)

    score = TOP5[rmask].astype(np.int64)                                  # hauteur
    score = np.where((c0 == 2) & (c1 < 2), _SHIFT + r0 * P4 + r1 * P3 + r2 * P2 + r3 * 16, score)
    score = np.where((c0 == 2) & (c1 == 2), 2 * _SHIFT + r0 * P4 + r1 * P3 + best_rest2 * P2, score)
    score = np.where((c0 == 3) & (c1 < 2), 3 * _SHIFT + r0 * P4 + r1 * P3 + r2 * P2, score)
    score = np.where((c0 == 3) & (c1 >= 2), 6 * _SHIFT + r0 * P4 + r1 * P3, score)
    score = np.where(c0 == 4, 7 * _SHIFT + r0 * P4 + best_rest1 * P3, score)

    sh = STRAIGHT_HI[rmask]
    return np.maximum(score, np.where(sh >= 0, 4 * _SHIFT + sh.astype(np.int64) * P4, 0))


def flush_score(fmask):
    """Score d'une couleur (ou quinte flush) d'apres le masque des rangs de la couleur."""
    fsh = STRAIGHT_HI[fmask].astype(np.int64)
    return np.where(fsh >= 0, 8 * _SHIFT + fsh * 16 ** 4, 5 * _SHIFT + TOP5[fmask])


def evaluate(cards):
    """cards : (N, k) int, k = 5..7 -> scores (N,) int64 (plus grand = meilleur)."""
    cards = np.asarray(cards)
    n, k = cards.shape
    ranks = (cards // 4).astype(np.int32)
    suits = (cards % 4).astype(np.int32)
    rows = np.arange(n)
    score = rank_score(ranks)

    suit_cnt = np.zeros((n, 4), dtype=np.int32)
    for j in range(k):
        suit_cnt[rows, suits[:, j]] += 1
    fsuit = np.argmax(suit_cnt, axis=1)
    has_flush = suit_cnt[rows, fsuit] >= 5
    if has_flush.any():
        fr = np.nonzero(has_flush)[0]
        in_suit = suits[fr] == fsuit[fr, None]
        fmask = np.bitwise_or.reduce(np.where(in_suit, 1 << ranks[fr], 0), axis=1)
        score[fr] = np.maximum(score[fr], flush_score(fmask))
    return score


def category(score):
    return int(score) // _SHIFT


# ---------------------------------------------------------------- Monte Carlo
def _complete(rng, used_mask, need):
    """Pour chaque ligne, tire `need` cartes parmi celles non utilisees.

    used_mask : (S, 52) bool. Methode : cles aleatoires, cartes utilisees
    repoussees a la fin, argpartition -> sans boucle Python.
    """
    keys = rng.random(used_mask.shape)
    keys[used_mask] = 2.0
    if need == 0:
        return np.zeros((used_mask.shape[0], 0), dtype=np.int64)
    idx = np.argpartition(keys, need - 1, axis=1)[:, :need]
    return idx.astype(np.int64)


def simulate(hero, board, n_opp=1, villain=None, rng=None):
    """Resultats de S confrontations.

    hero    : (S, 2) cartes du hero (une ligne par tirage ; peut varier par ligne)
    board   : liste de cartes connues (0..5)
    n_opp   : nb d'adversaires aleatoires (ignore si `villain` est fourni)
    villain : (S, 2) mains adverses deja tirees (dans une range) -> heads-up
    Renvoie (S,) parts de pot gagnees (1, 0.5, 1/3 ... ou 0) et un masque des
    lignes valides (sans collision de cartes).
    """
    rng = rng or np.random.default_rng()
    hero = np.asarray(hero, dtype=np.int64)
    S = hero.shape[0]
    board = np.asarray(list(board), dtype=np.int64)
    used = np.zeros((S, 52), dtype=bool)
    rows = np.arange(S)[:, None]
    used[rows, hero] = True
    if board.size:
        used[:, board] = True

    valid = np.ones(S, dtype=bool)
    if villain is not None:
        villain = np.asarray(villain, dtype=np.int64)
        valid &= ~used[rows, villain].any(axis=1)
        valid &= villain[:, 0] != villain[:, 1]
        used[rows, villain] = True
        n_opp = 1

    need_board = 5 - board.size
    need = need_board + (0 if villain is not None else 2 * n_opp)
    drawn = _complete(rng, used, need)
    full_board = np.concatenate([np.broadcast_to(board, (S, board.size)),
                                 drawn[:, :need_board]], axis=1)

    hero_sc = evaluate(np.concatenate([hero, full_board], axis=1))
    if villain is not None:
        opp_hands = [villain]
    else:
        opp = drawn[:, need_board:]
        opp_hands = [opp[:, 2 * i:2 * i + 2] for i in range(n_opp)]
    opp_sc = np.stack([evaluate(np.concatenate([h, full_board], axis=1))
                       for h in opp_hands], axis=1)          # (S, n)
    best = opp_sc.max(axis=1)
    ties = (opp_sc == hero_sc[:, None]).sum(axis=1)
    share = np.where(hero_sc > best, 1.0,
                     np.where(hero_sc == best, 1.0 / (ties + 1), 0.0))
    return share, valid


def combos_of(hand_class):
    """'AKs' -> liste de paires d'entiers ; 'QQ' -> 6 combos ; 'AKo' -> 12."""
    r1, r2 = RANKS.index(hand_class[0]), RANKS.index(hand_class[1])
    out = []
    if r1 == r2:
        for a in range(4):
            for b in range(a + 1, 4):
                out.append((r1 * 4 + a, r2 * 4 + b))
    elif hand_class.endswith("s"):
        out = [(r1 * 4 + s, r2 * 4 + s) for s in range(4)]
    else:
        out = [(r1 * 4 + a, r2 * 4 + b) for a in range(4) for b in range(4) if a != b]
    return out


def range_combos(weights, dead=()):
    """weights {classe: poids} -> (combos (M,2), proba (M,)) sans cartes mortes."""
    dead = set(dead)
    cs, ws = [], []
    for hc, w in weights.items():
        if w <= 0:
            continue
        for a, b in combos_of(hc):
            if a in dead or b in dead:
                continue
            cs.append((a, b))
            ws.append(w)
    if not cs:
        return None, None
    ws = np.asarray(ws, dtype=np.float64)
    return np.asarray(cs, dtype=np.int64), ws / ws.sum()


def equity(hero_cards, board=(), n_opp=1, villain_range=None, iters=8000, rng=None):
    """Equite du hero (0..1). hero_cards/board en codes ('Ah') ou entiers.

    villain_range : dict {classe: poids} -> heads-up contre cette range ;
    sinon contre `n_opp` mains aleatoires.
    """
    rng = rng or np.random.default_rng()
    h = [card_to_int(c) if isinstance(c, str) else int(c) for c in hero_cards]
    b = [card_to_int(c) if isinstance(c, str) else int(c) for c in board]
    hero = np.tile(np.asarray(h, dtype=np.int64), (iters, 1))
    villain = None
    if villain_range:
        combos, p = range_combos(villain_range, dead=h + b)
        if combos is not None:
            villain = combos[rng.choice(len(combos), size=iters, p=p)]
    share, valid = simulate(hero, b, max(1, int(n_opp)), villain, rng)
    share = share[valid]
    return float(share.mean()) if share.size else 0.5


def class_equities(board, n_opp=1, villain_range=None, iters_per_class=160,
                   classes=None, rng=None):
    """Equite de chacune des 169 classes de mains sur un board donne.

    Un seul gros lot vectorise : chaque ligne tire un combo de la classe
    compatible avec le board, puis l'adversaire et la fin du board.
    -> {classe: equite ou None si la classe est impossible sur ce board}
    """
    from .ranges import ALL_HANDS
    rng = rng or np.random.default_rng()
    classes = classes or ALL_HANDS
    b = [card_to_int(c) if isinstance(c, str) else int(c) for c in board]
    dead = set(b)
    hero_rows, cls_idx, ok_classes = [], [], []
    for i, hc in enumerate(classes):
        cs = [c for c in combos_of(hc) if c[0] not in dead and c[1] not in dead]
        if not cs:
            continue
        cs = np.asarray(cs, dtype=np.int64)
        hero_rows.append(cs[rng.integers(0, len(cs), iters_per_class)])
        cls_idx.append(np.full(iters_per_class, len(ok_classes)))
        ok_classes.append(hc)
    if not ok_classes:
        return {hc: None for hc in classes}
    hero = np.concatenate(hero_rows)
    idx = np.concatenate(cls_idx)
    villain = None
    if villain_range:
        combos, p = range_combos(villain_range, dead=b)
        if combos is not None:
            villain = combos[rng.choice(len(combos), size=len(hero), p=p)]
    share, valid = simulate(hero, b, max(1, int(n_opp)), villain, rng)
    tot = np.bincount(idx[valid], weights=share[valid], minlength=len(ok_classes))
    cnt = np.bincount(idx[valid], minlength=len(ok_classes))
    res = {hc: None for hc in classes}
    for j, hc in enumerate(ok_classes):
        res[hc] = float(tot[j] / cnt[j]) if cnt[j] else None
    return res


# ---------------------------------------------------------------- lecture de la main
RANK_ONE = ["2", "3", "4", "5", "6", "7", "8", "9", "10", "Valet", "Dame", "Roi", "As"]
RANK_MANY = ["2", "3", "4", "5", "6", "7", "8", "9", "10", "Valets", "Dames", "Rois", "As"]


def _of(r):
    """'de Rois', 'd'As' : article devant un rang au pluriel."""
    return "d'As" if r == 12 else f"de {RANK_MANY[r]}"


def hand_rank(hero_cards, board=()):
    """Nom precis de la main du hero, a chaque street.

    -> {"category": 0..8 (-1 preflop), "name": "Full",
        "detail": "Full aux 6 par les 8", "board_plays": bool, "draws": [...]}
    Le detail se lit dans le score de evaluate() : categorie puis rangs de
    departage (r0 = rang principal, r1 = second, etc.).
    """
    h = [card_to_int(c) for c in hero_cards]
    b = [card_to_int(c) for c in board]
    if len(b) < 3:
        r1, r2 = sorted((h[0] // 4, h[1] // 4), reverse=True)
        suited = h[0] % 4 == h[1] % 4
        if r1 == r2:
            return {"category": -1, "name": "Paire servie",
                    "detail": f"Paire servie {_of(r1)}", "board_plays": False, "draws": []}
        return {"category": -1, "name": "Hauteur",
                "detail": f"{RANK_ONE[r1]}-{RANK_ONE[r2]} {'assorties' if suited else 'dépareillées'}",
                "board_plays": False, "draws": []}
    sc = int(evaluate(np.asarray([h + b]))[0])
    cat = category(sc)
    d = [(sc // 16 ** (4 - i)) % 16 for i in range(5)]      # rangs de departage
    detail = {
        0: lambda: f"Hauteur {RANK_ONE[d[0]]}",
        1: lambda: f"Paire {_of(d[0])}",
        2: lambda: f"Deux paires, {RANK_MANY[d[0]]} et {RANK_MANY[d[1]]}",
        3: lambda: f"Brelan {_of(d[0])}",
        4: lambda: f"Quinte hauteur {RANK_ONE[d[0]]}",
        5: lambda: f"Couleur hauteur {RANK_ONE[d[0]]}",
        6: lambda: f"Full aux {RANK_MANY[d[0]]} par les {RANK_MANY[d[1]]}",
        7: lambda: f"Carré {_of(d[0])}",
        8: lambda: "Quinte flush royale" if d[0] == 12 else f"Quinte flush hauteur {RANK_ONE[d[0]]}",
    }[cat]()
    # Le board joue seul : les cartes du hero n'ameliorent pas la main du board.
    board_sc = int(evaluate(np.asarray([b]))[0])
    out = {"category": cat, "name": CAT_NAMES[cat], "detail": detail,
           "board_plays": sc == board_sc and cat > 0, "draws": []}
    out["draws"] = describe_hand(hero_cards, board)["draws"]
    return out


def _straight_hi(ranks):
    """Rang haut de la meilleure quinte contenue dans un ensemble de rangs, ou -1."""
    m = 0
    for r in ranks:
        m |= 1 << r
    return int(STRAIGHT_HI[m])


def _straight_draw(all_ranks, board_ranks):
    """Type de tirage quinte, d'apres les rangs qui completent VRAIMENT une quinte.

    Un rang ne compte que si la quinte obtenue depasse celle que le board
    ferait seul avec la meme carte (sinon le tirage appartient a tout le monde).
    2 rangs gagnants + 4 cartes consecutives = bilateral ; 2 rangs sans
    4 consecutives = double ventral ; 1 rang = ventral (AKQJ et A234 compris :
    une seule carte les complete).
    """
    outs = [r for r in range(13) if r not in all_ranks
            and _straight_hi(all_ranks | {r}) > _straight_hi(board_ranks | {r})]
    if not outs:
        return None
    if len(outs) == 1:
        return "Tirage quinte ventral"
    consecutive = any(all(r in all_ranks for r in range(lo, lo + 4)) for lo in range(0, 10))
    return "Tirage quinte bilatéral" if consecutive else "Tirage quinte double ventral"


def describe_hand(hero_cards, board):
    """Categorie de la main faite + tirages, pour l'affichage."""
    h = [card_to_int(c) for c in hero_cards]
    b = [card_to_int(c) for c in board]
    if len(b) < 3:
        r1, r2 = sorted((h[0] // 4, h[1] // 4), reverse=True)
        return {"made": "Paire servie" if r1 == r2 else "Main preflop", "draws": []}
    sc = evaluate(np.asarray([h + b]))[0]
    made = CAT_NAMES[category(sc)]
    draws = []
    if len(b) < 5:
        allc = h + b
        suits = [c % 4 for c in allc]
        for s in range(4):
            if suits.count(s) == 4 and any(c % 4 == s for c in h):
                draws.append("Tirage couleur")
        if category(sc) < 4:
            d = _straight_draw({c // 4 for c in allc}, {c // 4 for c in b})
            if d:
                draws.append(d)
    return {"made": made, "draws": draws}


def board_texture(board):
    """Texture du board : appariement, couleurs, connexite -> score d'humidite 0..1."""
    if len(board) < 3:
        return {"label": "-", "wet": 0.0}
    b = [card_to_int(c) for c in board]
    ranks = sorted({c // 4 for c in b}, reverse=True)
    suits = [c % 4 for c in b]
    max_suit = max(suits.count(s) for s in range(4))
    paired = len(ranks) < len(b)
    span_hits = 0
    for lo in range(-1, 9):
        win = set(range(lo, lo + 5))
        rr = set(ranks) | ({-1} if 12 in ranks else set())
        span_hits = max(span_hits, len(win & rr))
    wet = 0.0
    wet += {1: 0.0, 2: 0.35, 3: 0.6}.get(min(max_suit, 3), 0.6)
    wet += {1: 0.0, 2: 0.15, 3: 0.4}.get(min(span_hits, 3), 0.5) if span_hits < 4 else 0.5
    if paired:
        wet -= 0.15
    wet = float(min(1.0, max(0.0, wet)))
    parts = []
    parts.append("monotone" if max_suit >= 3 else "bicolore" if max_suit == 2 else "rainbow")
    if paired:
        parts.append("paire")
    if span_hits >= 3:
        parts.append("connecte")
    parts.append("humide" if wet >= 0.5 else "sec")
    return {"label": ", ".join(parts), "wet": wet}
