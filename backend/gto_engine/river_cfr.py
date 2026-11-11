"""Solveur CFR+ du sous-jeu river en tete-a-tete.

Le jeu : deux ranges (poids par main), un pot, un tapis effectif. Le joueur
hors de position (OOP) parle en premier : check ou mise (plusieurs tailles).
Face a une mise : fold, call ou UNE relance (a laquelle on repond fold / call).

Algorithme : CFR+ vectorise sur les mains (regrets tronques a zero, moyenne
des strategies ponderee par le carre de l'iteration). Les gains aux feuilles sont des
produits matrice-vecteur sur deux matrices fixes : V (les deux mains sont
compatibles) et G (V x signe de la comparaison des mains).

`exploitability()` mesure ce qu'un adversaire parfait gagnerait contre la
strategie moyenne (en % du pot) : 0 = equilibre de Nash exact.

Le jeu se construit depuis des cartes (`from_cards`) ou depuis des matrices
arbitraires (`RiverGame`), ce qui permet de valider le solveur sur des jeux
jouets dont la solution est connue.
"""
import time

import numpy as np

from . import postflop as pf
from . import rangecalc as rc

MAX_HANDS = 600                 # mains gardees par range (les plus probables)
RAISE_IP, RAISE_OOP = 3.0, 3.5  # memes multiples que l'heuristique


class Unsupported(Exception):
    """Situation hors de l'arbre du solveur : l'appelant se replie sur l'heuristique."""


class _Node:
    __slots__ = ("player", "labels", "sizes", "children", "regret", "strat_sum",
                 "kind", "c", "folder", "opp_reach", "values")

    def __init__(self, kind, player=None, c=0.0, folder=None):
        self.kind = kind                # "decision" | "show" | "fold"
        self.player = player
        self.c = float(c)               # mise de chacun au showdown / mise perdue par le coucheur
        self.folder = folder
        self.labels, self.sizes, self.children = [], [], []
        self.regret = self.strat_sum = None
        self.opp_reach = self.values = None


def _cap(amount, stack):
    return (round(stack, 2), True) if amount >= pf.ALLIN_COMMIT * stack else (amount, False)


class RiverGame:
    """Sous-jeu river generique.

    w_oop (n,), w_ip (m,) : poids des mains ; cmp (n, m) : +1 si la main OOP
    gagne, 0 si egalite, -1 sinon ; valid (n, m) : les deux mains peuvent
    coexister (pas de carte commune).
    sizes_oop / sizes_ip : tailles de mise en fraction du pot ;
    raise_oop / raise_ip : multiple de la mise pour la relance (None = pas de relance).
    """

    def __init__(self, w_oop, w_ip, cmp, valid, pot, stack, sizes_oop=(0.75,),
                 sizes_ip=(0.75,), raise_oop=RAISE_OOP, raise_ip=RAISE_IP):
        self.w = [np.asarray(w_oop, dtype=np.float32), np.asarray(w_ip, dtype=np.float32)]
        self.V = np.asarray(valid, dtype=np.float32)
        self.G = self.V * np.asarray(cmp, dtype=np.float32)
        self.Vt, self.Gt = np.ascontiguousarray(self.V.T), np.ascontiguousarray(self.G.T)
        self.pot, self.stack = float(pot), float(stack)
        self.raise_mult = [raise_oop, raise_ip]
        self.n = [len(self.w[0]), len(self.w[1])]
        self.iterations = 0
        self.root = self._build(list(sizes_oop), list(sizes_ip))
        self.Z = float(self.w[0] @ (self.V @ self.w[1]))
        if self.Z <= 0:
            raise Unsupported("ranges incompatibles")

    # ------------------------------------------------------------ arbre
    def _bets(self, fracs):
        out, seen = [], set()
        if self.stack <= 0:
            return out
        for f in fracs:
            amt, allin = _cap(round(self.pot * f, 2), self.stack)
            if amt > 0 and amt not in seen:
                seen.add(amt)
                out.append((amt, allin))
        return out

    def _decision(self, player):
        n = _Node("decision", player)
        return n

    def _finish(self, node):
        k, n = len(node.children), self.n[node.player]
        node.regret = np.zeros((k, n), dtype=np.float32)
        node.strat_sum = np.zeros((k, n), dtype=np.float64)
        return node

    def _facing(self, player, bet, own, can_raise):
        """`player` fait face a une mise totale `bet` ; il a deja mis `own`."""
        node = self._decision(player)
        mult = self.raise_mult[player]
        if can_raise and mult and self.stack > bet * 1.05:
            to, allin = _cap(round(mult * bet, 1), self.stack)
            node.labels.append("raise")
            node.sizes.append((to, allin))
            node.children.append(self._facing(1 - player, to, bet, False))
        node.labels.append("call")
        node.sizes.append((bet, False))
        node.children.append(_Node("show", c=bet))
        node.labels.append("fold")
        node.sizes.append((None, False))
        node.children.append(_Node("fold", c=own, folder=player))
        return self._finish(node)

    def _build(self, sizes_oop, sizes_ip):
        root = self._decision(0)
        for amt, allin in self._bets(sizes_oop):
            root.labels.append("bet")
            root.sizes.append((amt, allin))
            root.children.append(self._facing(1, amt, 0.0, True))
        after = self._decision(1)                           # OOP a checke
        for amt, allin in self._bets(sizes_ip):
            after.labels.append("bet")
            after.sizes.append((amt, allin))
            after.children.append(self._facing(0, amt, 0.0, True))
        after.labels.append("check")
        after.sizes.append((None, False))
        after.children.append(_Node("show", c=0.0))
        root.labels.append("check")
        root.sizes.append((None, False))
        root.children.append(self._finish(after))
        return self._finish(root)

    def node(self, *path):
        """Noeud atteint en suivant des indices d'action depuis la racine."""
        n = self.root
        for a in path:
            n = n.children[a]
        return n

    # ------------------------------------------------------------ feuilles
    def _terminal(self, node, ro, ri):
        P = self.pot
        if node.kind == "show":
            a, s = self.V @ ri, self.G @ ri
            a2, s2 = self.Vt @ ro, self.Gt @ ro
            return 0.5 * P * (a + s) + node.c * s, 0.5 * P * (a2 - s2) - node.c * s2
        a, a2 = self.V @ ri, self.Vt @ ro
        if node.folder == 0:
            return -node.c * a, (P + node.c) * a2
        return (P + node.c) * a, -node.c * a2

    @staticmethod
    def _match(regret):
        pos = np.maximum(regret, 0.0)
        tot = pos.sum(axis=0, keepdims=True)
        k = regret.shape[0]
        return np.where(tot > 1e-12, pos / np.maximum(tot, 1e-12), 1.0 / k).astype(np.float32)

    # ------------------------------------------------------------ CFR+
    def _cfr(self, node, ro, ri, t):
        if node.kind != "decision":
            return self._terminal(node, ro, ri)
        p = node.player
        sigma = self._match(node.regret)
        uo = ui = 0.0
        vals = []
        for a, child in enumerate(node.children):
            if p == 0:
                co, ci = self._cfr(child, ro * sigma[a], ri, t)
                vals.append(co)
                ui = ui + ci
            else:
                co, ci = self._cfr(child, ro, ri * sigma[a], t)
                vals.append(ci)
                uo = uo + co
        vals = np.stack(vals)
        mine = (sigma * vals).sum(axis=0)
        node.regret = np.maximum(node.regret + (vals - mine), 0.0)
        node.strat_sum += (t * t) * (ro if p == 0 else ri) * sigma
        return (mine, ui) if p == 0 else (uo, mine)

    def solve(self, iterations=400, seconds=None):
        """Itere jusqu'au nombre d'iterations ou au budget de temps."""
        t0 = time.perf_counter()
        for _ in range(iterations):
            self.iterations += 1
            self._cfr(self.root, self.w[0], self.w[1], self.iterations)
            if seconds is not None and time.perf_counter() - t0 > seconds:
                break
        return self

    def strategy(self, node):
        """Strategie moyenne d'un noeud : (nb actions, nb mains)."""
        tot = node.strat_sum.sum(axis=0, keepdims=True)
        k = node.strat_sum.shape[0]
        return np.where(tot > 1e-12, node.strat_sum / np.maximum(tot, 1e-12), 1.0 / k)

    # ------------------------------------------------------------ evaluation
    def _eval(self, node, ro, ri, best=None):
        """Valeurs sous les strategies moyennes ; `best` = joueur en meilleure reponse.

        Enregistre a chaque noeud les valeurs par action et la portee adverse.
        """
        if node.kind != "decision":
            return self._terminal(node, ro, ri)
        p = node.player
        sigma = self.strategy(node).astype(np.float32)
        uo = ui = 0.0
        vals = []
        for a, child in enumerate(node.children):
            if p == 0:
                co, ci = self._eval(child, ro if best == 0 else ro * sigma[a], ri, best)
                vals.append(co)
                ui = ui + ci
            else:
                co, ci = self._eval(child, ro, ri if best == 1 else ri * sigma[a], best)
                vals.append(ci)
                uo = uo + co
        vals = np.stack(vals)
        if best is None:
            node.values, node.opp_reach = vals, (ri if p == 0 else ro)
        mine = vals.max(axis=0) if best == p else (sigma * vals).sum(axis=0)
        return (mine, ui) if p == 0 else (uo, mine)

    def values(self):
        """EV (en unites de pot du jeu) de chaque joueur sous les strategies moyennes."""
        uo, ui = self._eval(self.root, self.w[0], self.w[1])
        return float(self.w[0] @ uo) / self.Z, float(self.w[1] @ ui) / self.Z

    def exploitability(self):
        """Gain moyen d'une meilleure reponse, en % du pot (0 = equilibre exact)."""
        bo, _ = self._eval(self.root, self.w[0], self.w[1], best=0)
        _, bi = self._eval(self.root, self.w[0], self.w[1], best=1)
        br = float(self.w[0] @ bo) / self.Z + float(self.w[1] @ bi) / self.Z
        return max(0.0, (br - self.pot) / 2.0) / self.pot * 100.0

    def action_ev(self, node, hand):
        """EV de chaque action d'un noeud pour une main (apres `values()`)."""
        p = node.player
        reach = (self.V @ node.opp_reach) if p == 0 else (self.Vt @ node.opp_reach)
        den = float(reach[hand])
        return [float(v[hand]) / den if den > 1e-12 else None for v in node.values]


# ---------------------------------------------------------------- depuis des cartes
def _select(w, mask, force=None):
    """Indices des combos gardes (les plus probables) et leurs poids."""
    w = np.where(mask, np.maximum(w, 0.0), 0.0)
    if force is not None and mask[force] and w[force] <= 0:
        pos = w[w > 0]
        w[force] = float(pos.mean()) * 1e-3 if pos.size else 1.0
    idx = np.nonzero(w > 1e-4 * w.max())[0] if w.max() > 0 else np.array([], dtype=np.int64)
    if len(idx) > MAX_HANDS:
        idx = idx[np.argsort(-w[idx])[:MAX_HANDS]]
        if force is not None and force not in idx and mask[force]:
            idx[-1] = force
    return np.sort(idx), w


def from_cards(calc, w_oop, w_ip, pot, stack, force_oop=None, force_ip=None, **kw):
    """Construit le jeu sur le board river de `calc`. -> (jeu, indices OOP, indices IP)."""
    if len(calc.board) != 5:
        raise Unsupported("le solveur ne traite que la river")
    io, wo = _select(w_oop, calc.now, force_oop)
    ii, wi = _select(w_ip, calc.now, force_ip)
    if len(io) < 2 or len(ii) < 2:
        raise Unsupported("range trop petite")
    S = calc.S[0]
    cmp = np.sign(S[io][:, None] - S[ii][None, :])
    a1, b1 = rc.CA[io][:, None], rc.CB[io][:, None]
    a2, b2 = rc.CA[ii][None, :], rc.CB[ii][None, :]
    valid = (a1 != a2) & (a1 != b2) & (b1 != a2) & (b1 != b2)
    game = RiverGame(wo[io], wi[ii], cmp, valid, pot, stack, **kw)
    return game, io, ii


def decide(calc, w_hero, w_vill, hero_idx, base, *, pot, bet, stack, ip, seconds=2.5,
           iterations=400):
    """Remplace la strategie heuristique `base` (postflop.decide) par l'equilibre.

    w_hero / w_vill : ranges AVANT toute action sur la river (le solveur
    modelise lui-meme qui mise et qui checke). pot : pot total, mise adverse
    comprise ; bet : mise a payer (0 = aucune). Les actions et leur ordre sont
    ceux de `base`, pour que la matrice et l'interface ne changent pas.
    """
    pot0 = pot - bet
    if pot0 <= 0 or stack <= 0:
        raise Unsupported("pot ou tapis nul")
    hero, vill = (1, 0) if ip else (0, 1)
    w = [None, None]
    w[hero], w[vill] = w_hero, w_vill
    force = [None, None]
    force[hero] = hero_idx
    menu = [f for f, _, _ in pf.bet_sizes(pot0, stack)]     # tailles du hero (celles de `base`)
    sizes = [None, None]
    sizes[hero] = menu or [0.75]
    sizes[vill] = [bet / pot0] if bet > 0 else [0.75]
    game, io, ii = from_cards(calc, w[0], w[1], pot0, stack, force[0], force[1],
                              sizes_oop=sizes[0], sizes_ip=sizes[1])
    idx = io if hero == 0 else ii

    # Noeud de decision du hero.
    if bet > 0:
        node = game.node(0) if ip else game.node(len(game.root.children) - 1, 0)
    else:
        node = game.root if not ip else game.node(len(game.root.children) - 1)
    if node.kind != "decision" or node.player != hero:
        raise Unsupported("noeud du hero introuvable")
    want = [("raise" if a["id"] == "raise" and bet > 0 else
             "bet" if a["id"] == "raise" else
             "fold" if a["id"] == "fold" else
             ("call" if bet > 0 else "check")) for a in base["actions"]]
    if want != node.labels:
        raise Unsupported(f"actions differentes : {want} / {node.labels}")
    for a, (amt, _) in zip(base["actions"], node.sizes):
        if a["id"] == "raise" and (amt is None or abs(amt - a["size_bb"]) > 0.11):
            raise Unsupported("tailles differentes")

    game.solve(iterations=iterations, seconds=seconds)
    game.values()
    sigma = game.strategy(node)                             # (nA, n_hero)
    F = np.array(base["F"], dtype=np.float64)
    F[idx] = sigma.T
    out = dict(base)
    out["F"] = F
    out["exploitability_pct_pot"] = round(game.exploitability(), 3)
    out["iterations"] = game.iterations
    # Equite du hero contre la range adverse qui arrive a ce noeud (a l'equilibre).
    reach = np.zeros(rc.N)
    reach[io if hero == 1 else ii] = node.opp_reach
    if reach.sum() > 1e-12:
        out["equity"] = calc.equity(reach)
    if hero_idx is not None and hero_idx in idx:
        k = int(np.nonzero(idx == hero_idx)[0][0])
        out["ev"] = game.action_ev(node, k)
    return out
