"""Joueurs du banc d'essai : adversaires de reference et moteurs de decision.

    RandomAgent      joue au hasard (fold / call / relance)
    CallingStation   paie tout, ne relance jamais
    TightAggressive  regles simples : ne joue que ses bonnes mains, et les mise
    SolverAgent      le moteur actuel (backend.gto_engine.solver)
    LegacyAgent      le moteur d'origine, avant les phases 1 a 3 (legacy_solver)
"""
import zlib

import numpy as np

from ..gto_engine import equity as eq
from ..gto_engine.ranges import hand_class
from ..gto_engine.solver import Solver, Spot
from . import legacy_solver


def _rng(*parts):
    return np.random.default_rng(zlib.crc32(repr(parts).encode()))


class RandomAgent:
    name = "aleatoire"

    def __init__(self, seed=0):
        self.rng = np.random.default_rng(seed)

    def act(self, v):
        r = self.rng.random()
        if r < 0.25 and v.to_call > 0:
            return ("fold",)
        if r < 0.70:
            return ("call",)
        to = v.opp_bet + self.rng.uniform(0.5, 1.5) * max(v.pot, 2.0)
        return ("raise", to)


class CallingStation:
    name = "calling station"

    def act(self, v):
        return ("call",)


class TightAggressive:
    """Serre-agressif simple : selection preflop par classe de main, puis force de la main faite."""
    name = "serre-agressif"
    OPEN = set("AA KK QQ JJ TT 99 88 77 66 55 AKs AQs AJs ATs A9s A8s A5s A4s KQs KJs KTs QJs QTs "
               "JTs T9s 98s AKo AQo AJo ATo KQo KJo".split())
    STRONG = set("AA KK QQ JJ AKs AKo".split())
    DEFEND = OPEN | set("44 33 22 A7s A6s A3s A2s K9s Q9s J9s T8s 87s 76s 65s KTo QJo".split())

    def act(self, v):
        hc = hand_class(*v.hero)
        if v.street == "preflop":
            n_raises = len(v.preflop_raises)
            if n_raises == 0:
                return ("raise", 2.5) if hc in self.OPEN else (("call",) if v.to_call == 0
                                                               else ("fold",))
            if hc in self.STRONG:
                return ("raise", 3.0 * v.opp_bet)
            if n_raises == 1 and hc in self.DEFEND:
                return ("call",)
            return ("fold",) if v.to_call > 0 else ("call",)
        rank = eq.hand_rank(v.hero, v.board)
        cat, draws = rank["category"], rank["draws"]
        own = cat >= 1 and not rank["board_plays"]
        top = False
        if cat == 1 and own:                       # paire : au moins la plus haute carte du board ?
            hi = max(eq.card_to_int(c) // 4 for c in v.board)
            top = any(eq.card_to_int(c) // 4 >= hi for c in v.hero) or v.hero[0][0] == v.hero[1][0]
        strong = own and (cat >= 2 or top)
        if v.to_call > 0:
            if own and cat >= 2:
                return ("raise", 3.0 * v.opp_bet)
            price = v.to_call / (v.pot + v.to_call)
            if strong or (own and price <= 0.26) or (draws and price <= 0.30 and v.street != "river"):
                return ("call",)
            return ("fold",)
        if strong:
            return ("raise", 0.66 * v.pot)
        return ("call",)


class _EngineAgent:
    """Base commune aux deux moteurs : traduit la vue en spot, tire une action dans la strategie."""

    def __init__(self, seed=0, sample=True):
        self.seed, self.sample = seed, sample
        self.n = 0

    @staticmethod
    def line(v):
        """Ligne preflop du point de vue du joueur : (scenario, ouvreur)."""
        opp = "BB" if v.position == "BTN" else "BTN"
        raises = v.preflop_raises
        if not raises:
            return "RFI", None
        hero_r = [i for i, (who, _) in enumerate(raises) if who == "moi"]
        opp_r = [i for i, (who, _) in enumerate(raises) if who == "lui"]
        if not opp_r:
            return "RFI", None                      # j'ai ouvert, il a paye
        last_opp = opp_r[-1]
        if hero_r and hero_r[-1] > last_opp:
            return ("RFI", None) if len(raises) == 1 else ("vs_open", opp)
        if last_opp == 0:
            return "vs_open", opp
        if last_opp == 1 and hero_r and hero_r[0] == 0:
            return "vs_3bet", None
        return "vs_4bet", opp

    def pick(self, v, res):
        acts = [a for a in res.get("actions") or [] if a["freq"] > 0]
        if not acts:
            return ("call",) if v.to_call == 0 else ("fold",)
        if self.sample:
            self.n += 1
            rng = _rng(self.seed, self.n, v.hero, v.board, round(v.pot, 2))
            p = np.array([a["freq"] for a in acts], dtype=float)
            a = acts[int(rng.choice(len(acts), p=p / p.sum()))]
        else:
            a = res["primary"]
        if a["id"] == "fold":
            return ("fold",)
        if a["id"] == "call":
            return ("call",)
        size = a["size_bb"] or v.min_raise_to
        # preflop et relances : la taille est un montant total ; mise postflop : un montant
        to = size if (v.street == "preflop" or v.opp_bet > 0) else v.my_bet + size
        return ("raise", max(to, v.opp_bet + 1e-6))


class SolverAgent(_EngineAgent):
    name = "moteur actuel"

    def __init__(self, seed=0, sample=True, flop_runouts=100, use_cfr=False, cfr_seconds=0.4):
        super().__init__(seed, sample)
        self.solver = Solver()
        self.flop_runouts, self.use_cfr, self.cfr_seconds = flop_runouts, use_cfr, cfr_seconds

    def act(self, v):
        scenario, opener = self.line(v)
        opp = "BB" if v.position == "BTN" else "BTN"
        spot = Spot(hero=v.hero, board=v.board, pot_bb=v.pot, n_opp=1, position=v.position,
                    table_size=6, scenario=scenario, opener=opener or opp,
                    facing_bet_bb=v.opp_bet if v.to_call > 0 else 0.0, stack_bb=v.stack,
                    iters=1500, villain_position=opp, hero_invested_bb=v.my_bet,
                    history=[h for h in v.history if h["street"] != v.street
                             or h["actor"] == "villain" and h["action"] == "check"],
                    flop_runouts=self.flop_runouts, use_cfr=self.use_cfr,
                    cfr_seconds=self.cfr_seconds)
        return self.pick(v, self.solver.solve(spot))


class LegacyAgent(_EngineAgent):
    name = "moteur d'origine"

    def __init__(self, seed=0, sample=True):
        super().__init__(seed, sample)
        self.solver = legacy_solver.Solver(seed=seed)

    def act(self, v):
        scenario, opener = self.line(v)
        if scenario == "vs_4bet":
            scenario = "vs_3bet"                    # l'ancien moteur ne connait pas ce cas
        opp = "BB" if v.position == "BTN" else "BTN"
        facing = v.opp_bet if v.street == "preflop" else v.to_call
        spot = legacy_solver.Spot(hero=v.hero, board=v.board, pot_bb=v.pot, n_opp=1,
                                  position=v.position, table_size=6, scenario=scenario,
                                  opener=opener or opp,
                                  facing_bet_bb=facing if v.to_call > 0 else 0.0,
                                  stack_bb=v.stack, iters=1500)
        return self.pick(v, self.solver.solve(spot))


AGENTS = {
    "aleatoire": RandomAgent,
    "calling-station": CallingStation,
    "serre-agressif": TightAggressive,
    "origine": LegacyAgent,
    "actuel": SolverAgent,
}


def make(name, seed=0, **kw):
    cls = AGENTS[name]
    if cls in (CallingStation, TightAggressive):
        return cls()
    return cls(seed=seed, **kw)
