"""VERSION D'ORIGINE DU MOTEUR (avant les phases 1 a 3), gardee telle quelle
comme adversaire de reference du banc d'essai. Ne pas modifier.

Agregation de l'etat de la table -> decision recommandee + matrice 13x13.

Preflop : lecture directe des charts (ranges.py) pour le spot resolu
(RFI / face a un open / face a un 3-bet) ; equite contre la range adverse.

Postflop : pas de solveur complet en temps reel ; on emploie une heuristique
inspiree des equilibres (polarisation des mises, MDF, prix du call) appliquee a
l'equite Monte Carlo de chacune des 169 classes contre le modele d'adversaire.
Les EV affichees sont des ESTIMATIONS (realisation d'equite et fold equity
modelisees), pas des valeurs de solveur.
"""
import math
import time
from collections import OrderedDict
from dataclasses import dataclass, field

import numpy as np

from ..gto_engine import equity as eq
from ..gto_engine.ranges import ALL_HANDS, POSITIONS, RFI_KEY, RangeBook, hand_class, opener_group


@dataclass
class Spot:
    hero: list = field(default_factory=list)       # ['Ah', 'Qc']
    board: list = field(default_factory=list)      # ['Kh', '5c', '2c']
    pot_bb: float = None                           # pot total en BB (None = inconnu)
    n_opp: int = 1                                 # adversaires encore dans le coup
    position: str = "BTN"
    table_size: int = 6
    scenario: str = "auto"                         # auto | RFI | vs_open | vs_3bet
    opener: str = "CO"
    facing_bet_bb: float = 0.0                     # mise a payer (0 = personne n'a mise)
    stack_bb: float = 100.0
    iters: int = 6000


def _sig(x):
    return 1.0 / (1.0 + math.exp(-max(-40.0, min(40.0, x))))


def _fmt_bb(v):
    return f"{v:.1f}".rstrip("0").rstrip(".") if v is not None else "?"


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
        self.rng = np.random.default_rng(seed)
        self._cache = _LRU(64)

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
        return "vs_open" if f <= 4.5 else "vs_3bet"

    def _villain_model(self, spot, scenario):
        """Range adverse heads-up deduite du chemin preflop (ou None = aleatoire)."""
        size = 8 if spot.table_size >= 7 else 6
        if spot.n_opp != 1:
            return None, f"vs {spot.n_opp} mains aleatoires"
        if scenario == "vs_open":
            op = spot.opener if spot.opener in RFI_KEY[size] else "CO"
            key = "RFI:" + RFI_KEY[size][op]
            return ("w", key, "raise"), f"vs range d'open {op}"
        if scenario == "RFI":
            g = opener_group(spot.position) if spot.position != "BB" else "SB"
            key = f"VS_OPEN:BB:{g}"
            return ("w", key, "call"), "vs range de defense BB (call)"
        if scenario == "vs_3bet":
            g = opener_group(spot.position)
            key = f"VS_OPEN:BB:{g if g != 'SB' else 'SB'}"
            return ("w", key, "raise"), "vs range de 3-bet"
        return None, "vs main aleatoire"

    def _weights(self, model):
        if not model:
            return None
        _, key, part = model
        return self.book.weights(key, part)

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
        else:
            res = self._postflop(spot, hero if hero_ok else None, board, street)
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
    def _preflop(self, spot, hero):
        scenario = self._scenario(spot)
        key, chart, label, note = self.book.resolve(spot.table_size, spot.position,
                                                    scenario, spot.opener)
        if key and key.startswith("VS_OPEN:BB:SB") and scenario == "RFI":
            scenario = "vs_open"
        pos = spot.position
        oop = pos in ("SB", "BB")
        posted = {"SB": 0.5, "BB": 1.0}.get(pos, 0.0)
        size_t = 8 if spot.table_size >= 7 else 6
        order = POSITIONS[size_t]

        if scenario == "RFI":
            size = 3.0 if pos == "SB" else 2.5
            pot = spot.pot_bb or 1.5
            names = (f"RAISE {_fmt_bb(size)} BB", "LIMP", "FOLD")
            mlabels = {"raise": f"Raise {_fmt_bb(size)}", "call": "Limp", "fold": "Fold"}
            n_behind = len(order) - 1 - order.index(pos) if pos in order else 2
            fe = 0.75 ** max(1, n_behind)
            to_call = 0.0
        elif scenario == "vs_open":
            opener = spot.opener or "CO"
            open_sz = spot.facing_bet_bb or (3.0 if opener == "SB" else 2.5)
            size = round(open_sz * (4.0 if oop else 3.0), 1)
            pot = spot.pot_bb or (1.5 + open_sz)
            names = (f"3-BET {_fmt_bb(size)} BB", "CALL", "FOLD")
            mlabels = {"raise": f"3-bet {_fmt_bb(size)}", "call": "Call", "fold": "Fold"}
            fe = 0.55
            to_call = max(0.0, open_sz - posted)
        else:
            three = spot.facing_bet_bb or 9.0
            size = round(three * 2.3, 0)
            pot = spot.pot_bb or (1.5 + three + 2.5)
            names = (f"4-BET {_fmt_bb(size)} BB", "CALL", "FOLD")
            mlabels = {"raise": f"4-bet {_fmt_bb(size)}", "call": "Call", "fold": "Fold"}
            fe = 0.5
            to_call = max(0.0, three - (3.0 if pos == "SB" else 2.5))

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
        vw = self._weights(model)
        e = self._cache.get_or(("pre", tuple(hero), model, spot.n_opp),
                               lambda: eq.equity(hero, (), spot.n_opp, vw,
                                                 iters=spot.iters, rng=self.rng))
        realize = 0.78 if oop else 0.92
        invest = size - posted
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

    # ---------------------------------------------------------------- postflop
    def _strategy(self, e, n_opp, street, facing, pot, bet, wet):
        """Equite -> frequences [raise/bet, call/check, fold]."""
        r = e ** (1.0 / n_opp) if n_opp > 1 else e   # equite "par adversaire"
        if not facing:
            value = _sig((r - 0.70) / 0.05)
            if street == "river":
                bluff = 0.40 * _sig((0.14 - r) / 0.03)
            else:
                # semi-bluffs : equite ~25-40 % = tirages ; plus frequents si board humide
                bluff = (0.30 + 0.25 * wet) * math.exp(-((r - 0.33) / 0.07) ** 2)
            bet_f = min(1.0, value + bluff * (1 - value))
            if n_opp > 1:
                bet_f *= 0.85 ** (n_opp - 1)
            return [bet_f, 1.0 - bet_f, 0.0]
        price = bet / (pot + bet) if pot + bet > 0 else 0.33
        raise_f = 0.85 * _sig((r - 0.86) / 0.035)
        if street != "river":
            raise_f += 0.12 * math.exp(-((r - 0.36) / 0.05) ** 2) * (1 - price)
        raise_f = min(1.0, raise_f)
        # Payer se juge sur l'equite REELLE du pot (e) contre la cote : en
        # multiway, l'equite "par adversaire" r surestimerait le call.
        call_f = (1 - raise_f) * _sig((e * 0.92 - price) / 0.035)
        return [raise_f, call_f, max(0.0, 1.0 - raise_f - call_f)]

    def _postflop(self, spot, hero, board, street):
        scenario = self._scenario(spot) if spot.scenario != "auto" else "vs_open"
        if spot.scenario == "auto":
            # Postflop, la mise a payer ne dit rien du chemin preflop : on garde
            # le modele "le hero a paye / ouvert" selon sa position.
            scenario = "RFI" if spot.position in ("CO", "BTN", "SB") else "vs_open"
        model, model_label = self._villain_model(spot, scenario)
        vw = self._weights(model)
        tex = eq.board_texture(board)
        wet = tex["wet"]
        pot = spot.pot_bb or 6.0
        facing = (spot.facing_bet_bb or 0) > 0
        bet_in = spot.facing_bet_bb or 0.0

        if facing:
            size = round(3 * bet_in, 1)
            mlabels = {"raise": f"Raise {_fmt_bb(size)}", "call": "Call", "fold": "Fold"}
            names = (f"RAISE {_fmt_bb(size)} BB", "CALL", "FOLD")
        else:
            pct = 75 if street == "river" else (33 if wet < 0.3 else 50 if wet < 0.55 else 75)
            size = round(pot * pct / 100.0, 1)
            mlabels = {"raise": f"Bet {pct}%", "call": "Check", "fold": "Fold"}
            names = (f"BET {pct}% POT", "CHECK", "FOLD")

        ckey = ("post", tuple(board), spot.n_opp, model)
        eqs = self._cache.get_or(ckey, lambda: eq.class_equities(
            board, spot.n_opp, vw, iters_per_class=140, rng=self.rng))
        matrix = {}
        for h in ALL_HANDS:
            e = eqs.get(h)
            if e is None:
                matrix[h] = None
                continue
            matrix[h] = [round(v, 3) for v in self._strategy(
                e, spot.n_opp, street, facing, pot, bet_in, wet)]

        res = {
            "street": street, "valid": hero is not None, "message": "",
            "board": board, "matrix": matrix, "matrix_labels": mlabels,
            "spot": {"label": f"{street.capitalize()} - {spot.position} "
                              f"{'face a une mise' if facing else 'premier a parler / checke'}",
                     "key": None, "note": "Postflop : heuristique d'equilibre (pas un solve complet)",
                     "scenario": scenario, "position": spot.position, "opener": spot.opener,
                     "table_size": spot.table_size, "n_opp": spot.n_opp},
            "pot_bb": round(pot, 2), "facing_bet_bb": spot.facing_bet_bb,
            "pot_odds": round(bet_in / (pot + bet_in), 3) if facing else None,
            "hero_cards": hero or [], "hand_class": None, "actions": [], "primary": None,
            "summary": "En attente des cartes du hero", "equity": None,
            "texture": tex, "hand": None, "equity_label": model_label,
        }
        if hero is None:
            return res

        hc = hand_class(*hero)
        e = self._cache.get_or(("hero", tuple(hero), tuple(board), spot.n_opp, model),
                               lambda: eq.equity(hero, board, spot.n_opp, vw,
                                                 iters=spot.iters, rng=self.rng))
        fr = self._strategy(e, spot.n_opp, street, facing, pot, bet_in, wet)
        realize = 0.9
        if facing:
            fe = max(0.0, min(0.7, 1 - pot / (pot + size)))
            ev_raise = fe * (pot) + (1 - fe) * (e * 0.85 * (pot + 2 * size - bet_in) - size)
            ev_call = e * realize * (pot + bet_in) - bet_in
            acts = [self._act("raise", names[0], fr[0], size, size / pot * 100, ev_raise),
                    self._act("call", names[1], fr[1], bet_in, None, ev_call),
                    self._act("fold", names[2], fr[2], None, None, 0.0)]
        else:
            fe = (size / (pot + size)) ** spot.n_opp * 0.9
            ev_check = e * realize * pot
            ev_bet = fe * pot + (1 - fe) * (e * 0.85 * realize * (pot + 2 * size) - size)
            acts = [self._act("raise", names[0], fr[0], size, size / pot * 100, ev_bet),
                    self._act("call", names[1], fr[1], None, None, ev_check)]
        res.update(hand_class=hc, actions=acts, equity=round(e, 4),
                   hand=eq.describe_hand(hero, board))
        self._finish(res)
        return res

    # ---------------------------------------------------------------- sortie
    @staticmethod
    def _act(aid, label, freq, size_bb, size_pct, ev):
        return {"id": aid, "label": label, "freq": round(float(freq), 3),
                "size_bb": None if size_bb is None else round(float(size_bb), 2),
                "size_pct": None if size_pct is None else round(float(size_pct)),
                "ev": None if ev is None else round(float(ev), 2)}

    @staticmethod
    def _finish(res):
        acts = sorted([a for a in res["actions"] if a["freq"] > 0.005],
                      key=lambda a: -a["freq"])
        if not acts:
            acts = [a for a in res["actions"] if a["id"] == "fold"] or res["actions"][:1]
        res["primary"] = acts[0] if acts else None
        parts = [f"{a['label']} ({round(a['freq'] * 100)}%)" for a in acts]
        ev = res["primary"]["ev"] if res["primary"] else None
        res["summary"] = " | ".join(parts) + (
            f" - EV {'+' if ev >= 0 else ''}{ev:.2f} BB" if ev is not None else "")
