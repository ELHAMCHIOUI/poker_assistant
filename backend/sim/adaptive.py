"""Simulateur seulement : lecture des adversaires et moteur adapte.

Aucun lien avec la capture d'ecran ni l'interface : ces classes ne jouent
que dans le banc d'essai hors ligne (backend/sim/engine.py), contre des bots.

    OpponentReader  compte ce que l'adversaire fait main apres main (VPIP,
                    PFR, tapis preflop, agression postflop) et le classe dans
                    un profil : rock, tag, lag, station, maniac, shover.
    AdaptiveAgent   le moteur actuel, corrige selon le profil lu :
                    - shover / maniac : tapis paye contre sa range reelle (large) ;
                    - lag / maniac postflop : ses mises ne prouvent pas une main forte ;
                    - rock : vol des blindes, respect de ses relances ;
                    - station : aucun bluff, elle paie tout.

Question mesuree au banc d'essai : un moteur qui s'adapte bat-il le moteur fixe ?
"""
import numpy as np

from ..gto_engine import equity as eq
from ..gto_engine.ranges import ALL_HANDS
from .agents import SolverAgent, _rng, _strength, hand_percentile

MIN_HANDS = 15             # avant, le profil reste "inconnu" : on joue le moteur fixe
SHOVE_BB = 40.0            # relance preflop a partir de laquelle on parle de tapis


class OpponentReader:
    """Statistiques d'un adversaire, a partir de ce qui est visible en fin de main."""

    def __init__(self):
        self.hands = self.vpip = self.pfr = self.shove = 0
        self.aggr = self.passive = 0          # postflop : mises + relances / calls
        self.shown = []                       # rangs preflop des mains montrees

    def observe(self, info):
        lui = [(st, a, amt) for st, who, a, amt in info["events"] if who == "lui"]
        pre = [(a, amt) for st, a, amt in lui if st == "preflop"]
        # Seules comptent les mains ou il a eu un vrai choix preflop : pas celles
        # finies avant qu'il parle, ni un check gratuit en grosse blinde.
        if any(a != "check" for a, _ in pre):
            self.hands += 1
            self.vpip += any(a in ("call", "raise") for a, _ in pre)
            self.pfr += any(a == "raise" for a, _ in pre)
            self.shove += any(a == "raise" and amt >= SHOVE_BB for a, amt in pre)
        for st, a, _ in lui:
            if st != "preflop":
                self.aggr += a == "raise"
                self.passive += a == "call"
        if info.get("opp_cards"):
            self.shown.append(hand_percentile(info["opp_cards"]))

    def stats(self):
        n = max(self.hands, 1)
        post = self.aggr + self.passive
        return {"mains": self.hands, "vpip": self.vpip / n, "pfr": self.pfr / n,
                "tapis": self.shove / n, "agression": self.aggr / post if post else None}

    def profile(self):
        """-> (profil, confiance 0..1)."""
        if self.hands < MIN_HANDS:
            return "inconnu", 0.0
        s = self.stats()
        conf = min(1.0, self.hands / 100)
        if s["tapis"] > 0.5:
            return "shover", conf
        if s["pfr"] > 0.6:
            return "maniac", conf
        if s["vpip"] < 0.13:
            return "rock", conf
        if s["vpip"] > 0.4 and s["pfr"] < 0.2:
            return "station", conf
        if s["vpip"] > 0.27:
            return "lag", conf
        return "tag", conf

    def range(self, part):
        """Range estimee : la meilleure fraction `part` des mains ({classe: 1})."""
        if part >= 0.99:
            return None                       # toutes les mains : equite contre l'aleatoire
        part = max(part, 0.03)
        return {h: 1.0 for h in ALL_HANDS if _pct(h) <= part}


def _pct(hc):
    """Rang preflop d'une classe ('AKs', 'QQ'...)."""
    second = "h" if hc.endswith("s") else "d"
    return hand_percentile([hc[0] + "h", hc[1] + second])


class AdaptiveAgent(SolverAgent):
    name = "moteur adapte"

    def __init__(self, seed=0, sample=True, **kw):
        super().__init__(seed, sample, **kw)
        self.reader = OpponentReader()
        self.k = 0
        self.log = {}                         # profil -> nombre de decisions corrigees

    def end_hand(self, info):
        self.reader.observe(info)

    def _equity(self, v, villain_range):
        self.k += 1
        rng = _rng("adapte", self.seed, self.k, v.hero, v.board)
        return eq.equity(v.hero, v.board, 1, villain_range, iters=2500, rng=rng)

    def _note(self, prof):
        self.log[prof] = self.log.get(prof, 0) + 1

    def act(self, v):
        prof, _ = self.reader.profile()
        out = self._adapt(v, prof) if prof != "inconnu" else None
        if out is not None:
            self._note(prof)
            return out
        a = super().act(v)
        # Station : elle paie tout, un bluff ne peut que perdre.
        if prof == "station" and v.street != "preflop" and a[0] == "raise" \
                and _strength(v) in ("rien", "tirage"):
            self._note(prof)
            return ("call",) if v.to_call <= 0 or _strength(v) == "tirage" else ("fold",)
        return a

    def _adapt(self, v, prof):
        s = self.reader.stats()
        price = v.to_call / (v.pot + v.to_call) if v.to_call > 0 else 0.0
        if v.street == "preflop":
            big = v.to_call > 0.3 * (v.stack + v.my_bet)
            if big and prof in ("shover", "maniac", "lag"):
                part = 1.0 if prof == "shover" else max(s["pfr"], s["tapis"], 0.3)
                e = self._equity(v, self.reader.range(part))
                return ("call",) if e > price + 0.02 else ("fold",)
            if prof == "rock":
                pct = hand_percentile(v.hero)
                if not v.preflop_raises and v.position == "BTN":
                    return ("raise", 2.5) if pct < 0.85 else ("fold",)
                if v.to_call > 0 and v.preflop_raises and v.preflop_raises[-1][0] == "lui":
                    if pct < 0.03:
                        return ("raise", min(3.0 * v.opp_bet, v.max_raise_to))
                    return ("call",) if pct < 0.06 else ("fold",)
            return None
        if v.to_call <= 0:
            return None
        if prof in ("maniac", "shover", "lag"):
            # Ses mises ne filtrent presque rien : equite contre sa range preflop.
            e = self._equity(v, self.reader.range(max(s["vpip"], 0.3)))
            if e > 0.75 and v.max_raise_to > v.opp_bet:
                return ("raise", min(3.0 * v.opp_bet, v.max_raise_to))
            return ("call",) if e > price else ("fold",)
        if prof == "rock" and _strength(v) != "forte":
            return ("fold",)                  # un rock qui mise a une main
        return None
