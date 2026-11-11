"""Agregation de l'etat de la table -> decision recommandee + matrice 13x13.

Preflop : lecture directe des charts (ranges.py) pour le spot resolu
(RFI / face a un open / face a un 3-bet) ; face a un 4-bet ou a un tapis, la
decision se prend sur l'equite contre la range adverse et la cote du pot.

Postflop : calcul range contre range au niveau des combos (rangecalc.py),
ranges filtrees par les actions (postflop.py), puis strategie par combo.
Sur la river en tete-a-tete, un solveur CFR (river_cfr.py) calcule un
equilibre du sous-jeu quand il est disponible ; l'heuristique reste le repli.

Les resultats sont reproductibles : toute graine aleatoire est derivee du spot.
"""
import math
import time
import zlib
from collections import OrderedDict
from dataclasses import dataclass, field

import numpy as np

from . import equity as eq
from . import postflop as pf
from . import rangecalc as rc
from .ranges import ALL_HANDS, POSITIONS, RFI_KEY, RangeBook, hand_class, opener_group

# Ordre de parole postflop : le dernier a parler est "en position".
POSTFLOP_ORDER = ["SB", "BB", "UTG", "UTG1", "LJ", "HJ", "CO", "BTN"]
# Range d'un adversaire supplementaire en multiway (un joueur qui a paye une
# relance preflop) : la continuation du BTN face a un open CO.
COLD_CALL_KEY = "VS_OPEN:BTN:CO"


@dataclass
class Spot:
    hero: list = field(default_factory=list)       # ['Ah', 'Qc']
    board: list = field(default_factory=list)      # ['Kh', '5c', '2c']
    pot_bb: float = None                           # pot total en BB, mises comprises (None = inconnu)
    n_opp: int = 1                                 # adversaires encore dans le coup
    position: str = "BTN"
    table_size: int = 6
    scenario: str = "auto"                         # auto | RFI | vs_open | vs_3bet | vs_4bet (ligne preflop)
    opener: str = "CO"
    facing_bet_bb: float = 0.0                     # mise adverse a egaler (0 = personne n'a mise)
    stack_bb: float = 100.0                        # tapis effectif restant (hors mises deja posees)
    iters: int = 6000
    villain_position: str = None                   # position de l'adversaire principal (si connue)
    hero_invested_bb: float = None                 # deja mis par le hero dans ce tour (None = deduit)
    history: list = field(default_factory=list)    # actions postflop passees (voir postflop.track)
    flop_runouts: object = "defaut"                # fins de board au flop (None = toutes, exact)
    use_cfr: bool = True                           # solveur river en tete-a-tete
    cfr_seconds: float = 2.5                       # budget de temps du solveur river


def _sig(x):
    return 1.0 / (1.0 + math.exp(-max(-40.0, min(40.0, x))))


def _fmt_bb(v):
    return f"{v:.1f}".rstrip("0").rstrip(".") if v is not None else "?"


def _rng(*parts):
    """Generateur dont la graine depend du spot : meme spot -> meme resultat."""
    return np.random.default_rng(zlib.crc32(repr(parts).encode()))


class _LRU(OrderedDict):
    def __init__(self, size):
        super().__init__()
        self.size = size

    def get_or(self, key, fn):
        if key in self:
            self.move_to_end(key)
            return self[key]
        v = fn()
        self[key] = v
        while len(self) > self.size:
            self.popitem(last=False)
        return v


class Solver:
    def __init__(self, book=None, seed=None):
        self.book = book or RangeBook()
        self.seed = seed                 # conserve pour compatibilite ; les graines viennent du spot
        self._cache = _LRU(256)
        self._calcs = rc.CalcCache(24)

    # ---------------------------------------------------------------- utilitaires
    @staticmethod
    def _valid_cards(cards):
        try:
            ints = [eq.card_to_int(c) for c in cards]
        except (ValueError, IndexError, AttributeError):
            return False
        return len(set(ints)) == len(ints)

    def _scenario(self, spot):
        if spot.scenario != "auto":
            return spot.scenario
        f = spot.facing_bet_bb or 0
        if f <= 0:
            return "RFI"
        if f <= 4.5:
            return "vs_open"
        return "vs_3bet" if f <= 14 else "vs_4bet"

    @staticmethod
    def _size(spot):
        return 8 if spot.table_size >= 7 else 6

    def _villain_position(self, spot, scenario):
        """Position de l'adversaire principal : donnee, sinon deduite de la ligne preflop."""
        order = POSITIONS[self._size(spot)]
        vp = spot.villain_position
        if vp in order and vp != spot.position:
            return vp
        if scenario == "vs_open":
            return spot.opener if spot.opener in order and spot.opener != spot.position else "CO"
        if spot.position == "BB":
            return "SB"
        return "BB"

    def _hero_ip(self, spot, scenario):
        vp = self._villain_position(spot, scenario)
        o = POSTFLOP_ORDER
        if spot.position not in o or vp not in o:
            return True
        return o.index(spot.position) > o.index(vp)

    def _villain_model(self, spot, scenario):
        """Range adverse heads-up deduite du chemin preflop (ou None = aleatoire)."""
        size = self._size(spot)
        if scenario == "vs_open":
            op = spot.opener if spot.opener in RFI_KEY[size] else "CO"
            key = "RFI:" + RFI_KEY[size][op]
            return ("w", key, "raise"), f"vs range d'open {op}"
        if scenario == "RFI":
            if spot.position == "BB":
                return None, "vs main aleatoire"
            g = opener_group(spot.position)
            key = f"VS_OPEN:BB:{g}"
            return ("w", key, "call"), "vs range de defense BB (call)"
        if scenario == "vs_3bet":
            # Range de 3-bet du VRAI 3-betteur : son chart "face a l'open" contre
            # la position du hero. Inconnu (ou incoherent : il doit parler apres
            # l'ouvreur) -> la BB, cas le plus frequent.
            order = POSITIONS[size]
            vp = spot.villain_position
            if (vp not in order or spot.position not in order
                    or order.index(vp) <= order.index(spot.position)):
                vp = "BB"
            key = self.book.resolve(size, vp, "vs_open", spot.position)[0]
            return ("w", key, "raise"), f"vs range de 3-bet {vp}"
        if scenario == "vs_4bet":
            vp = self._villain_position(spot, "vs_open")
            key = f"VS_3BET:{opener_group(vp)}"
            return ("w", key, "raise"), f"vs range de 4-bet {vp}"
        return None, "vs main aleatoire"

    def _hero_model(self, spot, scenario):
        """Range du hero au moment d'arriver au flop, d'apres sa ligne preflop."""
        size = self._size(spot)
        pos = spot.position
        if scenario == "RFI":
            if pos == "BB" or pos not in RFI_KEY[size]:
                return None
            return ("w", "RFI:" + RFI_KEY[size][pos], "raise")
        if scenario == "vs_open":
            key = self.book.resolve(size, pos, "vs_open", spot.opener)[0]
            return ("w", key, "continue")
        if scenario in ("vs_3bet", "vs_4bet"):
            return ("w", f"VS_3BET:{opener_group(pos)}", "continue")
        return None

    def _weights(self, model):
        if not model:
            return None
        _, key, part = model
        return self.book.weights(key, part)

    @staticmethod
    def _cap(size, stack):
        """Borne une mise au tapis. -> (taille, est_all_in).

        Au-dela de 60 % du tapis, miser revient a s'engager : on pousse tout.
        """
        stack = max(0.0, float(stack))
        if size >= pf.ALLIN_COMMIT * stack:
            return round(stack, 2), True
        return size, False

    # ---------------------------------------------------------------- entree principale
    def solve(self, spot):
        t0 = time.perf_counter()
        board = [c for c in (spot.board or []) if c]
        hero = [c for c in (spot.hero or []) if c]
        nb = len(board)
        street = {0: "preflop", 3: "flop", 4: "turn", 5: "river"}.get(nb, "unknown")
        hero_ok = len(hero) == 2 and self._valid_cards(hero + board)
        spot.n_opp = max(1, min(9, int(spot.n_opp or 1)))

        if street == "unknown":
            res = self._empty(spot, street, "Board en cours de lecture")
        elif street == "preflop":
            res = self._preflop(spot, hero if hero_ok else None)
        elif not self._valid_cards(board):
            res = self._empty(spot, street, "Board invalide (carte en double)")
        else:
            key = ("res", tuple(hero) if hero_ok else None, tuple(board), spot.pot_bb,
                   spot.n_opp, spot.position, spot.table_size, spot.scenario, spot.opener,
                   spot.facing_bet_bb, spot.stack_bb, spot.villain_position,
                   spot.hero_invested_bb, repr(spot.history), repr(spot.flop_runouts),
                   spot.use_cfr, spot.cfr_seconds)
            res = dict(self._cache.get_or(key, lambda: self._postflop(
                spot, hero if hero_ok else None, board, street)))
        if not hero_ok and street != "unknown":
            res["message"] = "En attente des cartes du hero"
        res["compute_ms"] = round((time.perf_counter() - t0) * 1000, 1)
        return res

    def _empty(self, spot, street, msg):
        return {"street": street, "valid": False, "message": msg, "hero_cards": [],
                "hand_class": None, "board": list(spot.board or []), "actions": [],
                "primary": None, "summary": msg, "matrix": {}, "matrix_labels": {},
                "spot": {"label": "-"}, "equity": None}

    # ---------------------------------------------------------------- preflop
    def _pre_equity(self, hero, model, n_opp, iters):
        vw = self._weights(model)
        return self._cache.get_or(
            ("pre", tuple(hero), model, n_opp, iters),
            lambda: eq.equity(hero, (), n_opp, vw, iters=iters,
                              rng=_rng("pre", sorted(hero), model, n_opp)))

    def _preflop(self, spot, hero):
        scenario = self._scenario(spot)
        pos = spot.position
        if scenario == "RFI" and pos == "BB":
            # Personne n'a relance : la BB a deja paye, elle checke ou relance.
            return self._bb_option(spot, hero)
        posted = {"SB": 0.5, "BB": 1.0}.get(pos, 0.0)
        invested = spot.hero_invested_bb
        facing = float(spot.facing_bet_bb or 0)
        # Face a un 4-bet, ou a une mise qui engage le tapis : plus de chart,
        # on decide sur l'equite et la cote.
        if scenario == "vs_4bet" or (facing > 0 and facing >= 0.4 * (
                spot.stack_bb + (invested if invested is not None else posted))):
            return self._preflop_vs_big_bet(spot, hero, scenario)

        key, chart, label, note = self.book.resolve(spot.table_size, pos, scenario, spot.opener)
        oop = pos in ("SB", "BB")
        size_t = self._size(spot)
        order = POSITIONS[size_t]

        if scenario == "RFI":
            size = 3.0 if pos == "SB" else 2.5
            pot = spot.pot_bb or 1.5
            names = (f"RAISE {_fmt_bb(size)} BB", "LIMP", "FOLD")
            mlabels = {"raise": f"Raise {_fmt_bb(size)}", "call": "Limp", "fold": "Fold"}
            n_behind = len(order) - 1 - order.index(pos) if pos in order else 2
            fe = 0.75 ** max(1, n_behind)
            to_call = 0.0
            if invested is None:
                invested = posted
        elif scenario == "vs_open":
            opener = spot.opener or "CO"
            open_sz = facing or (3.0 if opener == "SB" else 2.5)
            size = round(open_sz * (4.0 if oop else 3.0), 1)
            pot = spot.pot_bb or (1.5 + open_sz)
            names = (f"3-BET {_fmt_bb(size)} BB", "CALL", "FOLD")
            mlabels = {"raise": f"3-bet {_fmt_bb(size)}", "call": "Call", "fold": "Fold"}
            fe = 0.55
            if invested is None:
                invested = posted
            to_call = max(0.0, open_sz - invested)
        else:
            three = facing or 9.0
            size = round(three * 2.3, 0)
            pot = spot.pot_bb or (1.5 + three + 2.5)
            names = (f"4-BET {_fmt_bb(size)} BB", "CALL", "FOLD")
            mlabels = {"raise": f"4-bet {_fmt_bb(size)}", "call": "Call", "fold": "Fold"}
            fe = 0.5
            if invested is None:
                invested = 3.0 if pos == "SB" else 2.5
            to_call = max(0.0, three - invested)
        # Tapis : aucune relance au-dela du tapis effectif (mise deja posee comprise).
        total = spot.stack_bb + invested
        size, allin = self._cap(size, total)
        if allin:
            names = (f"ALL-IN {_fmt_bb(size)} BB",) + names[1:]
            mlabels = dict(mlabels, **{"raise": f"All-in {_fmt_bb(size)}"})
        to_call = min(to_call, spot.stack_bb)

        res = {
            "street": "preflop", "valid": hero is not None, "message": "",
            "board": [], "matrix": chart or {}, "matrix_labels": mlabels,
            "spot": {"label": label, "key": key, "note": note, "scenario": scenario,
                     "position": pos, "opener": spot.opener, "table_size": size_t,
                     "n_opp": spot.n_opp},
            "pot_bb": round(pot, 2), "facing_bet_bb": spot.facing_bet_bb,
            "pot_odds": round(to_call / (pot + to_call), 3) if to_call else None,
            "hero_cards": hero or [], "hand_class": None, "actions": [], "primary": None,
            "summary": "En attente des cartes du hero", "equity": None,
            "texture": None, "hand": None,
        }
        if hero is None or not chart:
            return res

        hc = hand_class(*hero)
        r, c, f = chart[hc]
        model, model_label = self._villain_model(spot, scenario)
        if spot.n_opp != 1:
            model, model_label = None, f"vs {spot.n_opp} mains aleatoires"
        e = self._pre_equity(hero, model, spot.n_opp, spot.iters)
        realize = 0.78 if oop else 0.92
        invest = size - invested
        ev_raise = fe * pot + (1 - fe) * (e * 0.9 * realize * (pot + 2 * invest) - invest)
        ev_call = (e * realize * (pot + to_call) - to_call) if scenario != "RFI" else None
        acts = [
            self._act("raise", names[0], r, size, size / pot * 100 if pot else None, ev_raise),
            self._act("call", names[1], c, to_call or None, None, ev_call),
            self._act("fold", names[2], f, None, None, 0.0),
        ]
        res.update(hand_class=hc, actions=acts, equity=round(e, 4),
                   equity_label=model_label,
                   hand=eq.describe_hand(hero, []))
        self._finish(res)
        return res

    def _preflop_vs_big_bet(self, spot, hero, scenario):
        """Face a un 4-bet ou a un tapis : equite contre la range adverse et cote du pot."""
        pos = spot.position
        size_t = self._size(spot)
        facing = float(spot.facing_bet_bb or 0)
        invested = spot.hero_invested_bb
        if invested is None:
            invested = {"SB": 0.5, "BB": 1.0}.get(pos, 0.0)
        to_call = max(0.0, min(facing - invested, spot.stack_bb))
        pot = spot.pot_bb or (1.5 + facing + invested)
        price = to_call / (pot + to_call) if to_call else 0.0
        # Plus la relance est grosse, plus la range adverse est serree : petit
        # tapis = range d'open (push large), tapis moyen = range de 3-bet,
        # gros tapis ou 4-bet = range de 4-bet.
        vp = self._villain_position(spot, "vs_open" if scenario == "RFI" else scenario)
        g = opener_group(vp)
        if scenario == "vs_4bet" or facing > 25:
            model, model_label = ("w", f"VS_3BET:{g}", "raise"), f"vs range de 4-bet / tapis {vp}"
        elif facing > 12:
            model, model_label = (("w", f"VS_OPEN:BB:{g}", "raise"),
                                  f"vs range de 3-bet / tapis {vp}")
        else:
            model, model_label = self._villain_model(spot, scenario)
        vw = self._weights(model)
        eqs = self._cache.get_or(("preclass", model), lambda: eq.class_equities(
            [], 1, vw, iters_per_class=600, rng=_rng("preclass", model)))
        jam = spot.stack_bb + invested
        can_jam = spot.stack_bb > to_call * 1.3            # il reste de quoi relancer
        t_jam = 0.62 if scenario != "vs_4bet" else 0.58

        def freqs(e):
            rj = _sig((e - t_jam) / 0.025) if can_jam else 0.0
            cl = (1.0 - rj) * _sig((e * (0.92 if can_jam else 1.0) - price - 0.01) / 0.02)
            return [rj, cl, max(0.0, 1.0 - rj - cl)]

        matrix = {h: [round(v, 3) for v in freqs(eqs[h])] if eqs.get(h) is not None else None
                  for h in ALL_HANDS}
        call_name = "CALL" if can_jam else f"CALL ALL-IN {_fmt_bb(to_call)} BB"
        mlabels = {"raise": f"All-in {_fmt_bb(jam)}", "call": "Call", "fold": "Fold"}
        res = {
            "street": "preflop", "valid": hero is not None, "message": "",
            "board": [], "matrix": matrix, "matrix_labels": mlabels,
            "spot": {"label": f"{pos} face a une grosse relance ({_fmt_bb(facing)} BB)",
                     "key": None, "note": "Decision sur l'equite contre la range adverse et la cote",
                     "scenario": scenario, "position": pos, "opener": spot.opener,
                     "table_size": size_t, "n_opp": spot.n_opp},
            "pot_bb": round(pot, 2), "facing_bet_bb": spot.facing_bet_bb,
            "pot_odds": round(price, 3) if to_call else None,
            "hero_cards": hero or [], "hand_class": None, "actions": [], "primary": None,
            "summary": "En attente des cartes du hero", "equity": None,
            "texture": None, "hand": None,
        }
        if hero is None:
            return res
        hc = hand_class(*hero)
        e = self._pre_equity(hero, model, 1, spot.iters)
        fr = freqs(e)
        acts = []
        if can_jam:
            ev_jam = 0.35 * pot + 0.65 * (max(0.0, e - 0.06) * (pot + 2 * spot.stack_bb - to_call)
                                          - spot.stack_bb)
            acts.append(self._act("raise", f"ALL-IN {_fmt_bb(jam)} BB", fr[0], jam,
                                  jam / pot * 100, ev_jam))
        acts.append(self._act("call", call_name, fr[1] + (0 if can_jam else fr[0]), to_call, None,
                              e * (pot + to_call) - to_call))
        acts.append(self._act("fold", "FOLD", fr[2], None, None, 0.0))
        res.update(hand_class=hc, actions=acts, equity=round(e, 4), equity_label=model_label,
                   hand=eq.describe_hand(hero, []))
        self._finish(res)
        return res

    def _bb_option(self, spot, hero):
        """BB sans relance devant elle : check gratuit ou relance d'isolation."""
        size_t = self._size(spot)
        iso = self.book.charts["VS_OPEN:BB:SB"]
        chart = {h: [f[0], round(1.0 - f[0], 3), 0.0] for h, f in iso.items()}
        pot = spot.pot_bb or 2.0
        size, allin = self._cap(4.0, spot.stack_bb + 1.0)
        name = f"{'ALL-IN' if allin else 'RAISE'} {_fmt_bb(size)} BB"
        mlabels = {"raise": f"Raise {_fmt_bb(size)}", "call": "Check", "fold": "Fold"}
        res = {
            "street": "preflop", "valid": hero is not None, "message": "",
            "board": [], "matrix": chart, "matrix_labels": mlabels,
            "spot": {"label": f"BB sans relance (check / raise) - {size_t}-max",
                     "key": "BB_OPTION", "note": "Le check est gratuit : aucune main ne se couche",
                     "scenario": "bb_option", "position": "BB", "opener": None,
                     "table_size": size_t, "n_opp": spot.n_opp},
            "pot_bb": round(pot, 2), "facing_bet_bb": 0.0, "pot_odds": None,
            "hero_cards": hero or [], "hand_class": None, "actions": [], "primary": None,
            "summary": "En attente des cartes du hero", "equity": None,
            "texture": None, "hand": None,
        }
        if hero is None:
            return res
        hc = hand_class(*hero)
        r, c, _ = chart[hc]
        e = self._pre_equity(hero, None, spot.n_opp, spot.iters)
        invest = size - 1.0
        ev_raise = 0.5 * pot + 0.5 * (e * 0.9 * 0.78 * (pot + 2 * invest) - invest)
        acts = [self._act("raise", name, r, size, size / pot * 100, ev_raise),
                self._act("call", "CHECK", c, None, None, e * 0.78 * pot)]
        res.update(hand_class=hc, actions=acts, equity=round(e, 4),
                   equity_label=f"vs {spot.n_opp} main(s) aleatoire(s)",
                   hand=eq.describe_hand(hero, []))
        self._finish(res)
        return res

    # ---------------------------------------------------------------- postflop
    def _postflop_line(self, spot):
        """Ligne preflop supposee quand elle n'est pas fournie."""
        if spot.scenario != "auto":
            return spot.scenario
        # Postflop, la mise a payer ne dit rien du chemin preflop : on garde
        # le modele "le hero a ouvert / paye" selon sa position.
        return "RFI" if spot.position in ("CO", "BTN", "SB") else "vs_open"

    def ranges(self, spot, board, before=None):
        """Ranges (hero, [adversaires]) au moment de decider, filtrees par l'historique.

        before : nom d'une street dont on ignore les actions (ranges a l'entree
        de cette street, pour le solveur river).
        -> (w_hero, [w_vilain, ...], libelle, en_position)
        """
        scenario = self._postflop_line(spot)
        model, label = self._villain_model(spot, scenario)
        w_h = rc.class_to_combo_weights(self._weights(self._hero_model(spot, scenario)))
        w_v = rc.class_to_combo_weights(self._weights(model))
        history = [h for h in (spot.history or []) if h.get("street") != before]
        w_h, w_v = pf.track(self._calcs, board, w_h, w_v, history, spot.flop_runouts)
        vills = [w_v]
        if spot.n_opp > 1:
            cold = rc.class_to_combo_weights(self.book.weights(COLD_CALL_KEY, "continue"))
            vills += [cold] * (spot.n_opp - 1)
            label += f" + {spot.n_opp - 1} range(s) de call preflop"
        if spot.history:
            label += ", filtree par l'action"
        return w_h, vills, label, self._hero_ip(spot, scenario)

    def _postflop(self, spot, hero, board, street):
        scenario = self._postflop_line(spot)
        w_h, vills, model_label, ip = self.ranges(spot, board)
        calc = self._calcs.get(board, spot.flop_runouts)
        tex = eq.board_texture(board)
        pot = float(spot.pot_bb or 6.0)
        stack = max(0.0, float(spot.stack_bb))
        invested = float(spot.hero_invested_bb or 0.0)
        to_call = max(0.0, float(spot.facing_bet_bb or 0.0) - invested)
        facing = to_call > 0
        raised = facing and invested > 0                  # le hero a mise, l'adversaire a relance
        hero_idx = rc.combo_index(*hero) if hero is not None else None

        method = "heuristique"
        d = None
        if facing:
            # La mise adverse en cours filtre sa range (valeur + bluffs doses).
            e_v = calc.equity(w_h)
            s = to_call / max(pot - to_call, 1e-6)
            p = (pf.p_raise if raised else pf.p_bet)(e_v, vills[0], s, street)
            if (vills[0] * p).sum() > 1e-9:
                vills = [vills[0] * p] + vills[1:]
            model_label += ", qui mise" if not raised else ", qui relance"
        d = pf.decide(calc, w_h, vills, hero_idx, pot=pot, bet=to_call, stack=stack,
                      ip=ip, wet=tex["wet"], raised=raised)
        if street == "river" and spot.n_opp == 1 and spot.use_cfr and stack > 0 and not raised:
            solved = self._river_cfr(spot, board, calc, hero_idx, d, pot, to_call, stack, ip)
            if solved is not None:
                d, method = solved, "CFR river"
                model_label = model_label.replace(", qui mise", "") + " (range d'equilibre)"

        F, acts_meta = d["F"], d["actions"]
        ids = [a["id"] for a in acts_meta]
        agg = np.stack([F[:, [k for k, i in enumerate(ids) if i == g]].sum(axis=1)
                        if g in ids else np.zeros(rc.N) for g in ("raise", "call", "fold")], axis=1)
        cm = rc.class_mean(agg, calc.now)
        matrix = {h: (None if cm[h] is None else [round(v, 3) for v in cm[h]]) for h in ALL_HANDS}

        aggr = [a for a in acts_meta if a["id"] == "raise"]
        if d["facing"]:
            mlabels = {"raise": "Raise", "call": "Call", "fold": "Fold"}
        else:
            mlabels = {"raise": "Bet", "call": "Check", "fold": "Fold"}
        if len(aggr) == 1:
            mlabels["raise"] = aggr[0]["label"].title().replace(" Bb", "").replace("% Pot", "%")

        note = ("Postflop : équilibre CFR du sous-jeu river (ranges issues de l'action)"
                if method == "CFR river" else
                "Postflop : heuristique d'equilibre sur ranges filtrees (pas un solve complet)")
        if not calc.exact:
            note += f" - flop : {len(calc.boards)} fins de board echantillonnees"
        res = {
            "street": street, "valid": hero is not None, "message": "",
            "board": board, "matrix": matrix, "matrix_labels": mlabels,
            "spot": {"label": f"{street.capitalize()} - {spot.position} "
                              f"{'en position' if ip else 'hors de position'}, "
                              f"{'face a une mise' if facing else 'premier a parler / checke'}",
                     "key": None, "note": note,
                     "scenario": scenario, "position": spot.position, "opener": spot.opener,
                     "table_size": spot.table_size, "n_opp": spot.n_opp,
                     "in_position": ip, "method": method},
            "pot_bb": round(pot, 2), "facing_bet_bb": spot.facing_bet_bb,
            "pot_odds": round(d["pot_odds"], 3) if d.get("pot_odds") is not None else None,
            "mdf": round(d["mdf"], 3) if d.get("mdf") is not None else None,
            "hero_cards": hero or [], "hand_class": None, "actions": [], "primary": None,
            "summary": "En attente des cartes du hero", "equity": None,
            "texture": tex, "hand": None, "equity_label": model_label, "method": method,
            "exploitability_pct_pot": d.get("exploitability_pct_pot"),
        }
        if hero is None:
            return res
        if np.isnan(d["equity"][hero_idx]):
            res["message"] = "Cartes du hero incompatibles avec le board"
            res["valid"] = False
            return res
        fr = F[hero_idx]
        ev = d.get("ev") or [None] * len(acts_meta)
        acts = [self._act(a["id"], a["label"], fr[k], a["size_bb"], a["size_pct"], ev[k])
                for k, a in enumerate(acts_meta)]
        res.update(hand_class=hand_class(*hero), actions=acts,
                   equity=round(float(d["equity"][hero_idx]), 4),
                   hand=eq.describe_hand(hero, board))
        self._finish(res)
        return res

    def _river_cfr(self, spot, board, calc, hero_idx, base, pot, to_call, stack, ip):
        """Equilibre du sous-jeu river (river_cfr.py). None -> on garde l'heuristique.

        Le solveur part des ranges a l'ENTREE de la river : il modelise lui-meme
        qui mise et qui checke sur cette street.
        """
        from . import river_cfr
        w_h, vills, _, _ = self.ranges(spot, board, before="river")
        try:
            return river_cfr.decide(calc, w_h, vills[0], hero_idx, base, pot=pot, bet=to_call,
                                    stack=stack, ip=ip, seconds=spot.cfr_seconds)
        except river_cfr.Unsupported:
            return None

    # ---------------------------------------------------------------- sortie
    @staticmethod
    def _act(aid, label, freq, size_bb, size_pct, ev):
        return {"id": aid, "label": label, "freq": round(float(freq), 3),
                "size_bb": None if size_bb is None else round(float(size_bb), 2),
                "size_pct": None if size_pct is None else round(float(size_pct)),
                "ev": None if ev is None else round(float(ev), 2) + 0.0}

    @staticmethod
    def _finish(res):
        """Action principale : d'abord la famille la plus frequente (miser / passer
        / coucher, toutes tailles confondues), puis la taille la plus jouee."""
        acts = sorted([a for a in res["actions"] if a["freq"] > 0.005],
                      key=lambda a: -a["freq"])
        if not acts:
            acts = [a for a in res["actions"] if a["id"] == "fold"] or res["actions"][:1]
        group = {}
        for a in acts:
            group[a["id"]] = group.get(a["id"], 0.0) + a["freq"]
        best = max(group, key=group.get) if group else None
        res["primary"] = next((a for a in acts if a["id"] == best), None)
        parts = [f"{a['label']} ({round(a['freq'] * 100)}%)" for a in acts]
        ev = res["primary"]["ev"] if res["primary"] else None
        res["summary"] = " | ".join(parts) + (
            f" - EV {'+' if ev >= 0 else ''}{ev:.2f} BB" if ev is not None else "")
