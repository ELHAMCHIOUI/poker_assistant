"""Machine a etats de la main : de lectures successives de la table a la situation de jeu.

La vision donne, a chaque lecture confirmee, les cartes, le pot, la mise posee
devant chaque siege et les tapis. `HandTracker` en deduit ce que l'interface
demandait de saisir a la main :

  - nouvelle main (les cartes du hero changent ou le board repart de zero) ;
  - street courante et changement de street ;
  - actions : une mise qui augmente devant un siege est un call, une mise ou
    une relance selon le niveau deja atteint ;
  - ligne preflop du hero (RFI, face a un open, face a un 3-bet, face a un
    4-bet), ouvreur, adversaire principal (dernier relanceur) ;
  - mise a payer, mise deja posee par le hero, tapis effectif ;
  - historique postflop au format attendu par `postflop.track` ;
  - valeur de la grosse blinde, lue sur les blindes posees.

Les checks ne laissent aucune trace a l'ecran : ils sont deduits quand une
street se termine sans aucune mise. Sieges : 0 = hero, puis sens horaire.
"""
from dataclasses import dataclass, field

STREET_BY_CARDS = {0: "preflop", 3: "flop", 4: "turn", 5: "river"}
EPS = 1e-6


@dataclass
class _Street:
    name: str
    bets: list                                   # mise posee par siege (BB)
    actions: list = field(default_factory=list)  # {"seat", "action", "to", "size"}
    pot_start: float = None                      # pot (BB) a l'entree de la street


class HandTracker:
    def __init__(self, n_seats=6):
        self.n_seats = n_seats
        self.hand_id = 0
        self.bb = None                # valeur d'une BB (unite de la table), si detectee
        self.unit = None              # valeur d'une BB utilisee pour la derniere lecture
        self._reset()

    def _reset(self):
        self.hero = None
        self.street = None            # _Street courante
        self.done = []                # streets terminees de la main
        self.positions = [None] * self.n_seats
        self.preflop_raises = []      # [(siege, montant en BB)] dans l'ordre
        self.history = []             # actions postflop (format postflop.track)
        self.stacks = [None] * self.n_seats
        self.pot_bb = None
        self.opponents = 0

    # ------------------------------------------------------------ entree
    def update(self, obs, bb=None, fallback=None):
        """Integre une lecture. obs : dict de la vision (hero, board, pot, bets, stacks,
        seats, opponents). bb : valeur imposee d'une BB ; sinon elle est lue sur
        les blindes, et `fallback` sert tant qu'elle n'a pas pu l'etre. -> self.spot()."""
        hero = [c for c in obs.get("hero") or [] if c]
        board = [c for c in obs.get("board") or []]
        if any(c is None for c in board) or len(board) not in STREET_BY_CARDS:
            return self.spot()                       # lecture incomplete : on attend
        name = STREET_BY_CARDS[len(board)]
        order = ["preflop", "flop", "turn", "river"]

        new_hand = (self.street is None
                    or (len(hero) == 2 and self.hero and hero != self.hero)
                    or order.index(name) < order.index(self.street.name))
        if new_hand:
            self._reset()
            self.hand_id += 1
        if len(hero) == 2:
            self.hero = hero
        seats = obs.get("seats") or []
        for s in seats:
            if s.get("position") and 0 <= s.get("seat", -1) < self.n_seats:
                self.positions[s["seat"]] = s["position"]

        raw = list(obs.get("bets") or [None] * self.n_seats)
        raw = [(b or 0.0) for b in raw] + [0.0] * (self.n_seats - len(raw))
        if name == "preflop":
            self._detect_bb(raw)
        unit = bb or self.bb or fallback
        self.unit = unit
        if not unit:
            return self.spot()
        bets = [round(b / unit, 2) for b in raw[:self.n_seats]]
        pot = obs.get("pot")
        self.pot_bb = round(pot / unit, 2) if pot else self.pot_bb
        for k, st in enumerate(obs.get("stacks") or []):
            if k < self.n_seats and st is not None:
                self.stacks[k] = round(st / unit, 2)
        self.opponents = obs.get("opponents") or self.opponents

        if self.street is None or name != self.street.name:
            self._close_street()
            start = None if self.pot_bb is None else round(self.pot_bb - sum(bets), 2)
            base = [0.0] * self.n_seats
            self.street = _Street(name, base, pot_start=start)
        self._diff(bets)
        return self.spot()

    def _detect_bb(self, raw):
        """BB lue sur les blindes posees : plus petite mise hors petite blinde.

        Acceptee seulement si elle reste coherente avec la petite blinde
        (entre 1 et 3 fois celle-ci) : si la BB a deja paye une relance, sa
        mise ne dit plus rien, on attend une autre main ou la valeur configuree.
        """
        if self.bb:
            return
        sb = next((k for k, p in enumerate(self.positions) if p == "SB"), None)
        if sb is not None and raw[sb] > 0:
            cand = [b for k, b in enumerate(raw) if b > 0 and k != sb]
            # SB encore a sa blinde : la BB vaut 1 a 3 fois celle-ci. SB qui a
            # complete ou relance (mise >= aux autres) : la plus petite mise
            # des autres est la BB.
            if cand and min(cand) <= 3.1 * raw[sb]:
                self.bb = min(cand)
            return
        pos = sorted(b for b in raw if b > 0)
        # positions inconnues, deux blindes seules visibles : la plus grande est la BB
        if len(pos) == 2 and pos[0] < pos[1] <= 3.1 * pos[0]:
            self.bb = pos[1]

    # ------------------------------------------------------------ actions
    def _diff(self, bets):
        st = self.street
        changes = [(bets[k], k) for k in range(self.n_seats) if bets[k] > st.bets[k] + EPS]
        for to, k in sorted(changes):                # les plus petites mises d'abord
            level = max(st.bets)
            blind_level = 1.0 if st.name == "preflop" else 0.0
            if to > max(level, blind_level) + 0.01:
                if st.name == "preflop":
                    action = "raise"
                    self.preflop_raises.append((k, to))
                else:
                    action = "bet" if level <= EPS else "raise"
                extra = to - level
                pot_before = (st.pot_start or 0.0) + sum(st.bets)
                size = extra / pot_before if pot_before > EPS else 1.0
                st.actions.append({"seat": k, "action": action, "to": to, "size": round(size, 3)})
                if st.name != "preflop":
                    self.history.append({"street": st.name,
                                         "actor": "hero" if k == 0 else "villain",
                                         "action": action, "size": round(size, 3)})
            elif to > blind_level - 0.01 or st.name != "preflop":
                # egalise la mise en cours (une blinde posee n'est pas une action)
                if st.name == "preflop" and to <= blind_level + 0.01 and not self.preflop_raises \
                        and self.positions[k] in ("SB", "BB"):
                    pass
                else:
                    st.actions.append({"seat": k, "action": "call", "to": to, "size": None})
                    if st.name != "preflop":
                        size = self._last_size(st)
                        self.history.append({"street": st.name,
                                             "actor": "hero" if k == 0 else "villain",
                                             "action": "call", "size": size})
            st.bets[k] = to

    @staticmethod
    def _last_size(st):
        for a in reversed(st.actions):
            if a["action"] in ("bet", "raise"):
                return a["size"]
        return 0.66

    def _close_street(self):
        """Fin de street : deduit ce que l'ecran n'a pas montre (checks, dernier call)."""
        st = self.street
        if st is None:
            return
        if st.name != "preflop":
            aggr = [a for a in st.actions if a["action"] in ("bet", "raise")]
            if not aggr:
                # personne n'a mise : tout le monde a checke
                self.history.append({"street": st.name, "actor": "villain", "action": "check",
                                     "size": None})
                self.history.append({"street": st.name, "actor": "hero", "action": "check",
                                     "size": None})
            else:
                last = aggr[-1]
                called = {a["seat"] for a in st.actions[st.actions.index(last) + 1:]
                          if a["action"] == "call"}
                # la main continue : celui qui n'a pas mise en dernier a paye
                if last["seat"] != 0 and 0 not in called:
                    self.history.append({"street": st.name, "actor": "hero", "action": "call",
                                         "size": last["size"]})
                if last["seat"] == 0 and not (called - {0}):
                    self.history.append({"street": st.name, "actor": "villain", "action": "call",
                                         "size": last["size"]})
        self.done.append(st)

    # ------------------------------------------------------------ sortie
    def _preflop_line(self):
        """(scenario, ouvreur, adversaire principal) d'apres les relances preflop."""
        raises = self.preflop_raises
        pos = self.positions
        if not raises:
            return "RFI", None, None
        others = [(k, a) for k, a in raises if k != 0]
        hero_raises = [i for i, (k, _) in enumerate(raises) if k == 0]
        opener = pos[raises[0][0]] if raises[0][0] != 0 else None
        villain = pos[others[-1][0]] if others else None
        if not others:
            return "RFI", None, None                 # le hero a ouvert, personne n'a relance
        last_other = max(i for i, (k, _) in enumerate(raises) if k != 0)
        if hero_raises and hero_raises[-1] > last_other:
            # le hero a relance en dernier (3-bet paye...) : sa range face a l'open
            return "vs_open", opener, villain
        n_before = last_other + 1                    # relances jusqu'a celle qui fait face au hero
        if n_before == 1:
            return "vs_open", opener, villain
        if n_before == 2 and hero_raises and hero_raises[0] == 0:
            return "vs_3bet", None, villain          # le hero a ouvert et se fait 3-better
        return "vs_4bet", opener, villain

    def spot(self):
        """Champs de Spot deduits de la main en cours (dict ; vide si rien de fiable)."""
        st = self.street
        if st is None:
            return {}
        scenario, opener, villain = self._preflop_line()
        others = [b for k, b in enumerate(st.bets) if k != 0]
        facing = max(others) if others else 0.0
        invested = st.bets[0]
        if facing <= invested + EPS:
            facing_out = 0.0                         # rien a payer
        else:
            facing_out = facing
        out = {
            "hand_id": self.hand_id, "street": st.name, "scenario": scenario,
            "facing_bet_bb": round(facing_out, 2), "hero_invested_bb": round(invested, 2),
            "history": list(self.history), "bb": self.bb, "unit": self.unit,
            "actions": [dict(a, position=self.positions[a["seat"]]) for a in st.actions],
        }
        if st.name == "preflop" and scenario == "RFI" and facing_out <= 1.0 + 0.01:
            out["facing_bet_bb"] = 0.0               # seules les blindes sont posees
        # Le hero a deja mise ou relance en dernier : ce n'est plus a lui de parler.
        last_aggr = next((a for a in reversed(st.actions) if a["action"] in ("bet", "raise")), None)
        out["waiting"] = bool(last_aggr and last_aggr["seat"] == 0 and invested >= facing - EPS)
        if opener:
            out["opener"] = opener
        if villain:
            out["villain_position"] = villain
        # Adversaire principal postflop : le dernier a avoir mise sur la street.
        if st.name != "preflop":
            aggr = [a for a in st.actions if a["action"] in ("bet", "raise") and a["seat"] != 0]
            if aggr and self.positions[aggr[-1]["seat"]]:
                out["villain_position"] = self.positions[aggr[-1]["seat"]]
        hero_stack = self.stacks[0]
        if hero_stack is not None:
            opp = [s for k, s in enumerate(self.stacks) if k != 0 and s is not None]
            # tapis effectif : on ne peut pas gagner plus que le plus gros tapis adverse
            eff = min(hero_stack, max(opp) + max(others, default=0.0)) if opp else hero_stack
            out["stack_bb"] = round(max(0.0, eff), 2)
        if self.pot_bb is not None:
            out["pot_bb"] = self.pot_bb
        return out
