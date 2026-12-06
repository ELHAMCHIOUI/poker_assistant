"""Simulateur de parties hors ligne : No-Limit Hold'em en tete-a-tete, 100 BB.

Aucune connexion a un site : deux agents (programmes) jouent l'un contre
l'autre sur des donnes tirees d'une graine. Sert a mesurer le moteur de
decision contre des adversaires de reference (BB/100).

Regles : le bouton poste la petite blinde (0,5) et parle en premier preflop ;
la grosse blinde (1) parle en premier postflop. Les tapis repartent de
`stack` a chaque main (pas d'effet de tapis d'une main sur l'autre).

Un agent implemente `act(view) -> ("fold",) | ("call",) | ("raise", montant_total)`.
Une action illegale est corrigee : fold sans mise a payer -> check, relance
bornee entre la relance minimale et le tapis.
"""
from dataclasses import dataclass, field

import numpy as np

from ..gto_engine import equity as eq

STREETS = ["preflop", "flop", "turn", "river"]


@dataclass
class View:
    """Ce qu'un agent voit au moment de decider (montants en BB)."""
    hero: list                       # ses deux cartes
    board: list
    street: str
    position: str                    # "BTN" (bouton, petite blinde) ou "BB"
    pot: float                       # pot total, mises en cours comprises
    my_bet: float                    # sa mise dans ce tour
    opp_bet: float                   # la mise adverse dans ce tour
    to_call: float
    stack: float                     # son tapis restant
    opp_stack: float
    min_raise_to: float
    max_raise_to: float              # tapis : my_bet + stack
    preflop_raises: list = field(default_factory=list)   # [(joueur "moi"|"lui", montant)]
    history: list = field(default_factory=list)          # actions postflop (acteur hero / villain)
    street_actions: list = field(default_factory=list)   # actions de ce tour


def deal(seed):
    """Donne reproductible : (cartes joueur A, cartes joueur B, board de 5 cartes)."""
    rng = np.random.default_rng(seed)
    cards = [eq.int_to_card(int(c)) for c in rng.permutation(52)[:9]]
    return cards[0:2], cards[2:4], cards[4:9]


def showdown(h0, h1, board):
    """+1 si h0 gagne, 0 si egalite, -1 sinon."""
    sc = eq.evaluate(np.array([[eq.card_to_int(c) for c in h + board] for h in (h0, h1)]))
    return int(sc[0] > sc[1]) - int(sc[0] < sc[1])


def play_hand(agents, hands, board, button, stack=100.0, log=None):
    """Joue une main. agents / hands : indexes 0 et 1 ; button : index du bouton.

    -> gain net du joueur 0 en BB.
    """
    bb_player = 1 - button
    stacks = [stack, stack]
    put = [0.0, 0.0]                              # total mis dans le pot
    put[button], put[bb_player] = 0.5, 1.0
    stacks[button] -= 0.5
    stacks[bb_player] -= 1.0
    preflop_raises = []                           # (joueur, montant)
    history = []                                  # (street, joueur, action, taille)

    events = []                                   # (street, joueur, action, montant total)

    def say(*a):
        if log is not None:
            log.append(" ".join(str(x) for x in a))

    def done(gain, shown):
        """Fin de main : chaque agent qui le souhaite recoit ce qu'il a pu voir."""
        for p, ag in enumerate(agents):
            hook = getattr(ag, "end_hand", None)
            if hook is not None:
                hook({"position": "BTN" if p == button else "BB",
                      "events": [(st, "moi" if q == p else "lui", a, amt) for st, q, a, amt in events],
                      "opp_cards": list(hands[1 - p]) if shown else None,
                      "board": list(board) if shown else None})
        return gain

    for s, street in enumerate(STREETS):
        nb = [0, 3, 4, 5][s]
        bets = [0.0, 0.0]
        if street == "preflop":
            bets[button], bets[bb_player] = 0.5, 1.0
            actor = button
            last_raise = 1.0
        else:
            actor = bb_player
            last_raise = 1.0
        acted = [False, False]
        street_actions = []
        while True:
            opp = 1 - actor
            if stacks[actor] <= 1e-9:             # deja a tapis : plus rien a decider
                break
            to_call = max(0.0, bets[opp] - bets[actor])
            max_to = bets[actor] + stacks[actor]
            min_to = min(max_to, bets[opp] + max(last_raise, 1.0))
            me = lambda p: "hero" if p == actor else "villain"   # noqa: E731
            view = View(
                hero=hands[actor], board=board[:nb], street=street,
                position="BTN" if actor == button else "BB",
                pot=put[0] + put[1], my_bet=bets[actor], opp_bet=bets[opp], to_call=to_call,
                stack=stacks[actor], opp_stack=stacks[opp], min_raise_to=min_to,
                max_raise_to=max_to,
                preflop_raises=[("moi" if p == actor else "lui", a) for p, a in preflop_raises],
                history=[{"street": st, "actor": me(p), "action": a, "size": sz}
                         for st, p, a, sz in history],
                street_actions=[(me(p), a, amt) for p, a, amt in street_actions])
            act = agents[actor].act(view)
            kind = act[0]
            can_raise = stacks[opp] > 1e-9 and max_to > bets[opp] + 1e-9
            if kind == "raise" and not can_raise:
                kind = "call"
            if kind == "fold" and to_call <= 1e-9:
                kind = "call"                     # se coucher gratuitement n'a pas de sens : check
            if kind == "fold":
                say(street, actor, "fold")
                events.append((street, actor, "fold", bets[actor]))
                return done(put[1] if actor == 1 else -put[0], False)
            if kind == "call":
                pay = min(to_call, stacks[actor])
                pot_before = put[0] + put[1]
                stacks[actor] -= pay
                put[actor] += pay
                bets[actor] += pay
                name = "call" if to_call > 0 else "check"
                say(street, actor, name, pay)
                events.append((street, actor, name, bets[actor]))
                if street != "preflop":
                    size = to_call / max(pot_before - to_call, 1e-6) if to_call > 0 else None
                    history.append((street, actor, name, size))
                street_actions.append((actor, name, bets[actor]))
                acted[actor] = True
                # Le tour se termine quand les deux ont parle et que les mises
                # sont egales (preflop, un simple call du bouton laisse la
                # parole a la grosse blinde).
                if acted[opp]:
                    break
                actor = opp
                continue
            # relance (ou mise)
            to = max(min_to, min(max_to, float(act[1])))
            pot_before = put[0] + put[1]
            first = bets[opp] <= 1e-9 and bets[actor] <= 1e-9
            size = (to - bets[opp]) / max(pot_before, 1e-6)
            last_raise = max(to - bets[opp], 1.0)
            pay = to - bets[actor]
            stacks[actor] -= pay
            put[actor] += pay
            bets[actor] = to
            say(street, actor, "raise", to)
            events.append((street, actor, "raise", to))
            if street == "preflop":
                preflop_raises.append((actor, to))
            else:
                history.append((street, actor, "bet" if first else "raise", size))
            street_actions.append((actor, "raise", to))
            acted[actor], acted[opp] = True, False
            actor = opp
    r = showdown(hands[0], hands[1], board)
    say("showdown", r)
    pot = put[0] + put[1]
    return done(pot / 2 - put[0] + r * pot / 2, True)


def duplicate_match(agent_a, agent_b, seeds, stack=100.0):
    """Match en donnes dupliquees : chaque donne est jouee deux fois, cartes echangees.

    A recoit une fois les cartes X au bouton, puis les cartes Y en grosse
    blinde sur le meme board : la chance des cartes se compense en grande
    partie. -> gains de A par donne (moyenne des deux manches), en BB par main.
    """
    out = []
    for seed in seeds:
        h_x, h_y, board = deal(seed)
        g1 = play_hand([agent_a, agent_b], [h_x, h_y], board, button=0, stack=stack)
        g2 = -play_hand([agent_b, agent_a], [h_x, h_y], board, button=0, stack=stack)
        out.append(0.5 * (g1 + g2))
    return out


def summary(gains):
    """BB/100 et intervalle de confiance a 95 % d'une serie de gains par main."""
    g = np.asarray(gains, dtype=np.float64)
    n = len(g)
    mean = float(g.mean()) * 100 if n else 0.0
    half = float(1.96 * g.std(ddof=1) / np.sqrt(n)) * 100 if n > 1 else float("nan")
    return {"n": n, "bb100": round(mean, 1), "ic95": round(half, 1),
            "bas": round(mean - half, 1), "haut": round(mean + half, 1)}
