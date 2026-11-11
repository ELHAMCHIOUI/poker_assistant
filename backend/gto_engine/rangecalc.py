"""Calcul range contre range au niveau des 1326 combos.

`BoardCalc` evalue les 1326 mains de depart sur un board et sur ses fins
possibles (river : 1 board ; turn : les 46-48 rivers, exact ; flop : toutes
les fins ou un echantillon reproductible). Il en tire, pour CHAQUE combo,
l'equite contre une range adverse ponderee, cartes mortes comprises.

Methode (par fin de board) : tri des combos par force, sommes cumulees des
poids adverses -> "poids battu" et "poids a egalite" de chaque combo ; puis
correction d'inclusion-exclusion pour retirer les combos adverses qui
partagent une carte avec le hero (meme tri, restreint aux 51 combos de chaque
carte). Cout : O(N log N) par board au lieu de O(N^2), sans boucle Python.
"""
import zlib

import numpy as np

from . import equity as eq
from .ranges import ALL_HANDS

# ---------------------------------------------------------------- tables des combos
COMBOS = np.array([(a, b) for a in range(52) for b in range(a + 1, 52)], dtype=np.int64)
N = len(COMBOS)                                             # 1326
COMBO_INDEX = {(int(a), int(b)): i for i, (a, b) in enumerate(COMBOS)}
_CLASS_ID = {h: i for i, h in enumerate(ALL_HANDS)}


def _class_of(a, b):
    ra, rb = a // 4, b // 4
    hi, lo = max(ra, rb), min(ra, rb)
    name = eq.RANKS[hi] + eq.RANKS[lo]
    if hi != lo:
        name += "s" if a % 4 == b % 4 else "o"
    return _CLASS_ID[name]


COMBO_CLASS = np.array([_class_of(int(a), int(b)) for a, b in COMBOS], dtype=np.int64)
# CARD_COMBOS[c] = les 51 combos contenant la carte c ; POS_A / POS_B = rang du
# combo dans la liste de sa premiere / seconde carte.
CARD_COMBOS = np.array([[i for i, (a, b) in enumerate(COMBOS) if c in (a, b)]
                        for c in range(52)], dtype=np.int64)
_pos = {(c, int(i)): k for c in range(52) for k, i in enumerate(CARD_COMBOS[c])}
CA, CB = COMBOS[:, 0], COMBOS[:, 1]
POS_A = np.array([_pos[(int(a), i)] for i, a in enumerate(CA)], dtype=np.int64)
POS_B = np.array([_pos[(int(b), i)] for i, b in enumerate(CB)], dtype=np.int64)
CARD_MASK = np.zeros((52, N), dtype=bool)                   # CARD_MASK[c, i] : le combo i contient c
for _c in range(52):
    CARD_MASK[_c, CARD_COMBOS[_c]] = True


def cards_to_ints(cards):
    return [eq.card_to_int(c) if isinstance(c, str) else int(c) for c in cards]


def combo_index(c1, c2):
    a, b = sorted(cards_to_ints([c1, c2]))
    return COMBO_INDEX[(a, b)]


def class_to_combo_weights(weights):
    """{classe: poids} -> vecteur (1326,). None -> range uniforme (toutes les mains)."""
    if weights is None:
        return np.ones(N)
    w = np.zeros(len(ALL_HANDS))
    for h, v in weights.items():
        w[_CLASS_ID[h]] = v
    return w[COMBO_CLASS]


def disjoint_mask(i):
    """Combos qui ne partagent aucune carte avec le combo i."""
    return ~(CARD_MASK[CA[i]] | CARD_MASK[CB[i]])


def board_mask(board):
    """Combos compatibles avec le board (aucune carte commune)."""
    m = np.ones(N, dtype=bool)
    for c in cards_to_ints(board):
        m &= ~CARD_MASK[c]
    return m


def class_mean(values, mask=None, weights=None):
    """Moyenne par classe (169) d'une grandeur par combo. -> {classe: valeur ou None}.

    values : (N,) ou (N, k). Les combos hors `mask` (ou NaN) sont ignores.
    """
    v = np.asarray(values, dtype=np.float64)
    flat = v.ndim == 1
    if flat:
        v = v[:, None]
    ok = ~np.isnan(v).any(axis=1)
    if mask is not None:
        ok &= mask
    w = np.where(ok, 1.0 if weights is None else weights, 0.0)
    cnt = np.bincount(COMBO_CLASS, weights=w, minlength=len(ALL_HANDS))
    out = {}
    cols = [np.bincount(COMBO_CLASS, weights=w * np.where(ok, v[:, k], 0.0),
                        minlength=len(ALL_HANDS)) for k in range(v.shape[1])]
    for j, h in enumerate(ALL_HANDS):
        if cnt[j] <= 0:
            out[h] = None
        else:
            vals = [float(c[j] / cnt[j]) for c in cols]
            out[h] = vals[0] if flat else vals
    return out


# ---------------------------------------------------------------- sommes par rang
def _sort_groups(S):
    """Tri le long du dernier axe. -> (ordre, debut de groupe, fin de groupe + 1).

    Les deux derniers tableaux sont dans l'ordre D'ORIGINE : pour chaque
    element, l'indice trie du premier element de meme score, et celui qui suit
    le dernier. Avec une somme cumulee prefixee d'un zero, ils donnent
    directement le poids des elements plus faibles / plus faibles ou egaux.
    """
    n = S.shape[-1]
    order = np.argsort(S, axis=-1, kind="stable")
    ss = np.take_along_axis(S, order, -1)
    idx = np.broadcast_to(np.arange(n), S.shape)
    new = np.ones(S.shape, dtype=bool)
    new[..., 1:] = ss[..., 1:] != ss[..., :-1]
    last = np.ones(S.shape, dtype=bool)
    last[..., :-1] = new[..., 1:]
    gstart = np.maximum.accumulate(np.where(new, idx, 0), axis=-1)
    gend = np.minimum.accumulate(np.where(last, idx, n - 1)[..., ::-1], axis=-1)[..., ::-1]
    inv = np.argsort(order, axis=-1, kind="stable")
    return (order, np.take_along_axis(gstart, inv, -1),
            np.take_along_axis(gend, inv, -1) + 1)


# Paires de rangs des deux cartes privees : le score hors couleur d'un combo ne
# depend que d'elles (91 cas au lieu de 1326 par board).
_PAIRS = np.array([(a, b) for a in range(13) for b in range(a + 1)], dtype=np.int64)
_PAIR_ID = {(int(a), int(b)): k for k, (a, b) in enumerate(_PAIRS)}
COMBO_PAIR = np.array([_PAIR_ID[(max(a // 4, b // 4), min(a // 4, b // 4))]
                       for a, b in COMBOS.tolist()], dtype=np.int64)
# Par couleur : masque des rangs et nombre de cartes privees de cette couleur.
_HOLE_MASK = np.zeros((4, N), dtype=np.int64)
_HOLE_CNT = np.zeros((4, N), dtype=np.int64)
for _i, (_a, _b) in enumerate(COMBOS.tolist()):
    for _c in (_a, _b):
        _HOLE_MASK[_c % 4, _i] |= 1 << (_c // 4)
        _HOLE_CNT[_c % 4, _i] += 1


def _scores(boards):
    """Scores (R, 1326) des combos sur R boards complets (5 cartes).

    Rapide : le score hors couleur est evalue pour les 91 paires de rangs,
    puis les couleurs sont ajoutees pour les seuls boards qui en permettent.
    Les combos incompatibles avec le board recoivent un score sans valeur :
    l'appelant les masque.
    """
    boards = np.asarray(boards, dtype=np.int64)
    R = len(boards)
    br = boards // 4
    ranks = np.concatenate([np.tile(_PAIRS, (R, 1)), np.repeat(br, len(_PAIRS), axis=0)], axis=1)
    S = eq.rank_score(ranks).reshape(R, len(_PAIRS))[:, COMBO_PAIR]
    bs = boards % 4
    for s in range(4):
        cnt = (bs == s).sum(axis=1)
        rows = np.nonzero(cnt >= 3)[0]
        if rows.size == 0:
            continue
        bmask = np.bitwise_or.reduce(np.where(bs[rows] == s, 1 << br[rows], 0), axis=1)
        ok = cnt[rows][:, None] + _HOLE_CNT[s][None, :] >= 5
        fl = eq.flush_score(bmask[:, None] | _HOLE_MASK[s][None, :])
        S[rows] = np.where(ok, np.maximum(S[rows], fl), S[rows])
    return S


def _seed(*parts):
    return zlib.crc32(repr(parts).encode())


class BoardCalc:
    """Forces des 1326 combos sur un board (3 a 5 cartes) et ses fins possibles."""

    FLOP_RUNOUTS = 300          # fins de board echantillonnees au flop (None = les 1081)

    def __init__(self, board, max_runouts="defaut"):
        self.board = cards_to_ints(board)
        if not 3 <= len(self.board) <= 5 or len(set(self.board)) != len(self.board):
            raise ValueError(f"board invalide : {board}")
        if max_runouts == "defaut":
            max_runouts = self.FLOP_RUNOUTS
        self.now = board_mask(self.board)                    # combos possibles maintenant
        self.boards = self._runouts(max_runouts)             # (R, 5)
        R = len(self.boards)
        self.valid = np.ones((R, N), dtype=bool)
        for k in range(5):
            self.valid &= ~CARD_MASK[self.boards[:, k]]
        S = _scores(self.boards)
        self.S = np.where(self.valid, S, -1)
        self.exact = len(self.board) >= 4 or max_runouts is None or R >= 1081
        self._prepare()

    def _prepare(self):
        """Tris et indices calcules une fois ; `equity` ne fait plus que des
        lectures indexees et deux sommes cumulees."""
        R = len(self.boards)
        rows = np.arange(R)
        # -- tous les combos
        self._order, self._gs, self._ge = _sort_groups(self.S)
        self._valid_s = np.take_along_axis(self.valid, self._order, -1)
        # -- par carte : les 51 combos qui la contiennent
        order_c, gs_c, ge_c = _sort_groups(self.S[:, CARD_COMBOS])       # (R, 52, 51)
        self._src_c = np.take_along_axis(np.broadcast_to(CARD_COMBOS, order_c.shape),
                                         order_c, -1)
        self._valid_c = self.valid[rows[:, None, None], self._src_c]
        base = (rows[:, None] * 52)                                       # dans (R, 52, 52) aplati
        self._fa_less = (base + CA[None, :]) * 52 + gs_c[:, CA, POS_A]
        self._fb_less = (base + CB[None, :]) * 52 + gs_c[:, CB, POS_B]
        self._fa_leq = (base + CA[None, :]) * 52 + ge_c[:, CA, POS_A]
        self._fb_leq = (base + CB[None, :]) * 52 + ge_c[:, CB, POS_B]

    def _runouts(self, max_runouts):
        b = self.board
        rest = np.array([c for c in range(52) if c not in b], dtype=np.int64)
        need = 5 - len(b)
        base = np.asarray(b, dtype=np.int64)
        if need == 0:
            return base[None, :]
        if need == 1:
            return np.concatenate([np.broadcast_to(base, (len(rest), 4)), rest[:, None]], axis=1)
        i, j = np.triu_indices(len(rest), 1)
        if max_runouts is not None and max_runouts < len(i):
            # Echantillon SANS remise, graine derivee du board : meme board -> memes fins.
            pick = np.random.default_rng(_seed("fins", sorted(b))).choice(
                len(i), size=int(max_runouts), replace=False)
            i, j = i[pick], j[pick]
        return np.concatenate([np.broadcast_to(base, (len(i), 3)),
                               rest[i][:, None], rest[j][:, None]], axis=1)

    # -- equite de chaque combo contre une range
    def equity(self, w_opp):
        """(N,) equite de chaque combo contre la range `w_opp` (N,) ; NaN si impossible."""
        w = np.asarray(w_opp, dtype=np.float64)
        R = len(self.boards)
        Wv = np.where(self.valid, w[None, :], 0.0)
        cum = np.zeros((R, N + 1))
        np.cumsum(np.where(self._valid_s, w[self._order], 0.0), axis=1, out=cum[:, 1:])
        less = np.take_along_axis(cum, self._gs, 1)
        leq = np.take_along_axis(cum, self._ge, 1)
        tot = cum[:, -1:]
        cc = np.zeros((R, 52, 52))
        np.cumsum(np.where(self._valid_c, w[self._src_c], 0.0), axis=2, out=cc[:, :, 1:])
        tc = cc[:, :, -1]
        flat = cc.reshape(-1)
        la = flat[self._fa_less] + flat[self._fb_less]
        qa = flat[self._fa_leq] + flat[self._fb_leq]
        win = less - la
        # le combo lui-meme est a egalite avec lui-meme : compte une fois dans
        # la somme globale, deux fois dans les sommes par carte -> on le rajoute.
        tie = (leq - less) - (qa - la) + Wv
        totd = tot - (tc[:, CA] + tc[:, CB]) + Wv
        num = np.where(self.valid, win + 0.5 * tie, 0.0).sum(axis=0)
        den = np.where(self.valid, totd, 0.0).sum(axis=0)
        with np.errstate(invalid="ignore", divide="ignore"):
            e = np.where(den > 1e-12, num / np.maximum(den, 1e-12), np.nan)
        e[~self.now] = np.nan
        return np.clip(e, 0.0, 1.0)

    def equity_multi(self, ranges):
        """Equite contre plusieurs adversaires : produit des equites tete-a-tete.

        Approximation d'independance (exacte si une seule range) ; elle
        sous-estime un peu les mains tres fortes et reste prudente en multiway.
        """
        out = None
        for w in ranges:
            e = self.equity(w)
            out = e if out is None else out * e
        return out

    def equity_one(self, i, w_opp):
        """Equite du seul combo `i` contre `w_opp` (direct, sans tri)."""
        ok = self.valid[:, i]
        if not ok.any():
            return float("nan")
        Wv = np.where(self.valid[ok], (np.asarray(w_opp, dtype=np.float64)
                                       * disjoint_mask(i))[None, :], 0.0)
        s = self.S[ok]
        mine = s[:, i:i + 1]
        num = (Wv * ((s < mine) + 0.5 * (s == mine))).sum()
        den = Wv.sum()
        return float(num / den) if den > 1e-12 else float("nan")

    def blocker_share(self, w_opp):
        """Part de la range `w_opp` retiree par les cartes de chaque combo (N,)."""
        w = np.where(self.now, w_opp, 0.0)
        tot = w.sum()
        if tot <= 0:
            return np.zeros(N)
        per_card = CARD_MASK.astype(np.float64) @ w
        return (per_card[CA] + per_card[CB] - w) / tot


class CalcCache:
    """Petit cache LRU de BoardCalc (le calcul d'un flop coute ~0,2 s)."""

    def __init__(self, size=24):
        self.size, self.data = size, {}

    def get(self, board, max_runouts="defaut"):
        key = (tuple(cards_to_ints(board)), max_runouts)
        if key in self.data:
            self.data[key] = self.data.pop(key)
        else:
            self.data[key] = BoardCalc(board, max_runouts)
            while len(self.data) > self.size:
                self.data.pop(next(iter(self.data)))
        return self.data[key]
