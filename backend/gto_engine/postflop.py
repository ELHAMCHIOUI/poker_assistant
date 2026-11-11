"""Decision postflop au niveau des combos : suivi des ranges et strategie.

Deux briques :

1. Suivi de range (`track`) : chaque action postflop d'un joueur filtre sa
   range. Un joueur qui mise garde ses mains fortes et une part de bluffs
   proportionnee a la taille de mise ; un joueur qui checke garde surtout ses
   mains moyennes ; un joueur qui paie garde ce qui a le prix. La "force" d'un
   combo est son equite contre la range de l'autre joueur (BoardCalc).

2. Strategie du hero (`decide`) : pour chaque combo de sa range, frequences
   de mise (plusieurs tailles), check, call, relance, fold. Mises de valeur si
   le combo bat la range qui PAIE ; bluffs doses par taille (mise / (pot +
   mise)) et choisis par bloqueurs ; defense face a une mise bornee par la MDF ;
   seuils ajustes a la position et au nombre d'adversaires.

Ce n'est pas un solveur : c'est une heuristique construite sur les principes
d'equilibre. Les EV affichees sont des estimations. Sur la river en
tete-a-tete, `river_cfr` calcule un vrai equilibre et prend le relais.
"""
import numpy as np

from .rangecalc import N

STREETS = {3: "flop", 4: "turn", 5: "river"}
# Avant la river, un bluff garde de l'equite : on peut en avoir davantage.
BLUFF_FACTOR = {"flop": 1.8, "turn": 1.4, "river": 1.0}
BET_FRACTIONS = (0.33, 0.75, 1.0)          # tailles proposees, en fraction du pot
ALLIN_COMMIT = 0.6                         # au-dela de 60 % du tapis, on pousse tout


def sig(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))


def _z(a):
    """NaN (combo impossible) -> 0."""
    return np.nan_to_num(a, nan=0.0)


# ---------------------------------------------------------------- modeles d'action
def _polar(e, w, t_value, cand, ratio):
    """Range polarisee : valeur au-dessus du seuil + bluffs en proportion `ratio`."""
    value = sig((e - t_value) / 0.05)
    cand = cand * (1.0 - value)
    vm, cm = float(np.nansum(w * value)), float(np.nansum(w * cand))
    k = ratio * vm / cm if cm > 1e-12 else 0.0
    return _z(value + np.minimum(1.0 - value, k * cand))


def p_bet(e, w, size, street):
    """Probabilite que chaque combo mise `size` (fraction du pot)."""
    cand = sig((0.25 - e) / 0.05) if street == "river" else np.exp(-((e - 0.33) / 0.10) ** 2)
    ratio = size / (1.0 + size) * BLUFF_FACTOR[street]
    return _polar(e, w, 0.60 + 0.10 * min(size, 1.5), cand, ratio)


def p_raise(e, w, size, street):
    """Probabilite de relancer : range plus forte, moins de bluffs."""
    cand = sig((0.25 - e) / 0.05) if street == "river" else np.exp(-((e - 0.38) / 0.08) ** 2)
    ratio = 0.6 * size / (1.0 + size) * BLUFF_FACTOR[street]
    return _polar(e, w, 0.85 if street == "river" else 0.78, cand, ratio)


def p_call(e, size, street):
    """Probabilite de continuer face a une mise `size` (fraction du pot)."""
    return _z(sig((e - (0.30 + 0.12 * min(size, 2.0))) / 0.06))


def p_check(e, w, street):
    """Probabilite de checker : complement d'une mise standard, avec quelques pieges."""
    return 1.0 - 0.85 * p_bet(e, w, 0.66, street)


def track(cache, board, w_hero, w_vill, history, max_runouts="defaut"):
    """Applique l'historique postflop aux deux ranges.

    history : liste de {"street": "flop"|"turn"|"river", "actor": "hero"|"villain",
                        "action": "bet"|"raise"|"call"|"check", "size": fraction du pot}
    Les actions d'une street future (par rapport au board) sont ignorees.
    """
    w_hero, w_vill = np.array(w_hero, dtype=np.float64), np.array(w_vill, dtype=np.float64)
    n_of = {"flop": 3, "turn": 4, "river": 5}
    for h in history or []:
        n = n_of.get(h.get("street"))
        if n is None or n > len(board):
            continue
        calc = cache.get(board[:n], max_runouts)
        hero_acts = h.get("actor") == "hero"
        mine, other = (w_hero, w_vill) if hero_acts else (w_vill, w_hero)
        e = calc.equity(other)
        size = float(h.get("size") or 0.66)
        street = STREETS[n]
        act = h.get("action")
        if act == "bet":
            p = p_bet(e, mine, size, street)
        elif act == "raise":
            p = p_raise(e, mine, size, street)
        elif act == "call":
            p = p_call(e, size, street)
        elif act == "check":
            p = p_check(e, mine, street)
        else:
            continue
        new = mine * p
        if new.sum() > 1e-9 * max(1.0, mine.sum()):          # jamais de range vide
            if hero_acts:
                w_hero = new
            else:
                w_vill = new
    return w_hero, w_vill


# ---------------------------------------------------------------- tailles de mise
def bet_sizes(pot, stack):
    """Tailles proposees : [(fraction, bb, all_in)] bornees par le tapis."""
    out = []
    if stack <= 0 or pot <= 0:
        return out
    for f in BET_FRACTIONS:
        bb = round(pot * f, 1)
        if bb >= ALLIN_COMMIT * stack:
            break
        if bb > 0:
            out.append((f, bb, False))
    # All-in : toujours quand une taille standard engage le tapis, et en
    # dernier recours quand le tapis reste de l'ordre du pot.
    if len(out) < len(BET_FRACTIONS) or stack <= 2.0 * pot:
        out.append((stack / pot, round(stack, 2), True))
    return out


def _normalise(w, mask):
    w = np.where(mask, np.maximum(w, 0.0), 0.0)
    tot = w.sum()
    return w / tot if tot > 1e-12 else np.where(mask, 1.0 / max(1, mask.sum()), 0.0)


def _fill(target, w, cand, room):
    """Repartit une masse `target` (ponderee par w) sur les candidats, sans depasser `room`."""
    tot = float((w * cand).sum())
    if tot <= 1e-12 or target <= 0:
        return np.zeros(N)
    out = np.minimum(room, cand * (target / tot))
    # un second passage rattrape ce que le plafond a coupe
    short = target - float((w * out).sum())
    rest = np.where(out < room, cand, 0.0)
    tot2 = float((w * rest).sum())
    if short > 1e-9 and tot2 > 1e-12:
        out = np.minimum(room, out + rest * (short / tot2))
    return out


# ---------------------------------------------------------------- strategie
def decide(calc, w_hero, w_vills, hero_idx, *, pot, bet, stack, ip, wet, raised=False):
    """Strategie du hero sur le board de `calc`.

    w_hero  : (N,) range du hero ; w_vills : liste de ranges adverses (la
              premiere est l'adversaire principal, deja filtree par ses actions).
    pot     : pot total en BB, mise adverse comprise ; bet : mise a payer (0 = aucune).
    stack   : tapis effectif restant du hero. ip : le hero parle en dernier.
    -> dict : actions (meta), F (N, nA) frequences par combo, equite (N,), hero (freq, ev).
    """
    street = STREETS[len(calc.board)]
    n_opp = len(w_vills)
    now = calc.now
    wh = _normalise(w_hero, now)
    wv = np.where(now, w_vills[0], 0.0)
    E_main = calc.equity(wv)
    E = E_main if n_opp == 1 else calc.equity_multi(w_vills)
    Ez = _z(E)
    E_v = _z(calc.equity(wh))                               # force des combos adverses
    multi = np.where(_z(E_main) > 1e-9, Ez / np.maximum(_z(E_main), 1e-9), 1.0)
    out = {"street": street, "equity": E, "n_opp": n_opp}

    if bet <= 0:
        sizes = bet_sizes(pot, stack)
        f_ref = 0.75
        c_ref = p_call(E_v, f_ref, street)
        E_call = _z(calc.equity(wv * c_ref)) * multi        # equite contre ce qui paie
        blk = calc.blocker_share(wv * c_ref)
        rel = blk / max(1e-9, float((wh * blk).sum()))
        mult = np.clip(rel, 0.5, 2.0)                       # bloquer ce qui paie = bon bluff

        # Seuils de valeur par taille (equite contre la range qui paie). La
        # petite mise prend la valeur fine ; les tailles superieures demandent
        # une main plus forte, et d'autant plus que le board est sec : sur un
        # flop sec on mise petit avec presque toute sa range, sur un board
        # humide, au turn et a la river on grossit.
        dry = {"flop": float(np.clip(1.0 - wet / 0.5, 0.0, 1.0)), "turn": 0.3, "river": 0.0}[street]
        t0 = (0.50 if street == "river" else 0.48) + 0.03 * (n_opp - 1) + (0.0 if ip else 0.02)
        gaps = [0.0, 0.05 + 0.18 * dry, 0.17 + 0.31 * dry]
        value = np.zeros((len(sizes), N))
        room = np.where(now, 1.0, 0.0)
        for k in range(len(sizes) - 1, -1, -1):             # de la plus grosse a la plus petite
            f, _, allin = sizes[k]
            # seuil d'apres la fraction du pot : 33 % -> gaps[0], 75 % -> [1], pot et + -> [2]
            t = t0 + float(np.interp(min(f, 1.0), [0.33, 0.75, 1.0], gaps))
            if allin and f > 1.0:
                t += 0.04 * min(f - 1.0, 2.0)               # sur-mise a tapis : encore plus fort
            if k == 0:
                t = min(t, t0 + gaps[1]) if allin else t    # seule taille possible : pas trop serre
            value[k] = room * sig((E_call - t) / 0.04) * (1.0 if ip else 0.88)
            room = room - value[k]

        if street == "river":
            cand = sig((0.30 - Ez) / 0.05)
        else:
            cand = np.exp(-((Ez - 0.36) / 0.10) ** 2) + 0.25 * sig((0.18 - Ez) / 0.04)
        cand = cand * mult
        bluff = np.zeros_like(value)
        for k in range(len(sizes) - 1, -1, -1):
            f = sizes[k][0]
            ratio = (f / (1.0 + f)) * BLUFF_FACTOR[street] * 0.6 ** (n_opp - 1) * (1.0 if ip else 0.85)
            bluff[k] = _fill(ratio * float((wh * value[k]).sum()), wh, cand * room, room)
            room = room - bluff[k]
        F = np.concatenate([value + bluff, np.clip(room, 0.0, 1.0)[None, :]], axis=0).T
        acts = []
        for f, bb, allin in sizes:
            pct = round(f * 100)
            label = (f"ALL-IN {bb:g} BB" if allin else "BET POT" if pct == 100
                     else f"BET {pct}% POT")
            acts.append({"id": "raise", "label": label, "size_bb": bb, "size_pct": pct,
                         "all_in": allin})
        acts.append({"id": "call", "label": "CHECK", "size_bb": None, "size_pct": None})

        ev = None
        if hero_idx is not None and not np.isnan(E[hero_idx]):
            e = float(E[hero_idx])
            r_chk = (1.0 if ip else 0.92) if street == "river" else (0.95 if ip else 0.85)
            r_bet = 1.0 if street == "river" else (0.95 if ip else 0.88)
            ev = []
            wsum = max(1e-12, float(wv.sum()))
            for f, bb, _ in sizes:
                c = p_call(E_v, f, street)
                fe = (1.0 - float((wv * c).sum()) / wsum) ** n_opp
                e_c = calc.equity_one(hero_idx, wv * c)
                e_c = e if np.isnan(e_c) else e_c * float(multi[hero_idx])
                ev.append(fe * pot + (1.0 - fe) * (e_c * r_bet * (pot + 2 * bb) - bb))
            ev.append(e * r_chk * pot)
        out.update(actions=acts, F=F, ev=ev, facing=False)
        return out

    # ------------------------------------------------------------ face a une mise
    call_amt = min(bet, stack)
    pot0 = max(pot - bet, 1e-6)
    s = bet / pot0
    price = call_amt / (pot + call_amt)
    realize = 1.0 if street == "river" else (0.97 if ip else 0.90)
    can_raise = stack > bet * 1.05
    to = None
    if can_raise:
        to = round((3.0 if ip else 3.5) * bet, 1)
        allin = to >= ALLIN_COMMIT * stack
        to = round(stack, 2) if allin else to

    value_w = wv * sig((E_v - 0.62) / 0.06)                 # ce qui continue face a une relance
    blk = calc.blocker_share(value_w)
    rel = blk / max(1e-9, float((wh * blk).sum()))

    raise_f = np.zeros(N)
    if can_raise:
        t_r = (0.85 if street == "river" else 0.78) + 0.04 * (n_opp - 1) + (0.0 if ip else 0.02)
        vr = np.where(now, sig((Ez - t_r) / 0.035), 0.0)
        if street == "river":
            cand = sig((price - 0.03 - Ez) / 0.03) * np.clip(rel, 0.5, 2.0)
        else:
            cand = np.exp(-((Ez - 0.38) / 0.08) ** 2)
        ratio = {"flop": 0.35, "turn": 0.25, "river": 0.18}[street] * 0.5 ** (n_opp - 1)
        if raised:
            ratio *= 0.5                                    # deja relance : quasi plus de bluffs
        room = np.where(now, 1.0 - vr, 0.0)
        raise_f = vr + _fill(ratio * float((wh * vr).sum()), wh, cand * room, room)

    # Payer : l'equite realisee doit couvrir le prix ; bloquer les mains de
    # valeur adverses aide un peu (meilleur "bluff-catcher").
    score = Ez * realize - price + 0.02 * np.clip(rel - 1.0, -0.5, 1.0)
    mdf = 1.0 / (1.0 + s)
    target = (1.0 - (1.0 - mdf) ** (1.0 / n_opp)) * (0.9 if street == "river" else 0.85)
    if not ip:
        target *= 0.95

    def defend(delta):
        c = (1.0 - raise_f) * sig((score + delta) / 0.03)
        return c, float((wh * (raise_f + c)).sum())

    call_f, d = defend(0.0)
    if d < target:                                          # MDF : on elargit, sans exces
        lo, hi = 0.0, 0.12
        for _ in range(18):
            mid = 0.5 * (lo + hi)
            if defend(mid)[1] < target:
                lo = mid
            else:
                hi = mid
        call_f, d = defend(hi)
    call_f = np.where(now, call_f, 0.0)
    fold_f = np.clip(1.0 - raise_f - call_f, 0.0, 1.0)

    acts, cols = [], []
    if can_raise:
        acts.append({"id": "raise", "label": f"{'ALL-IN' if allin else 'RAISE'} {to:g} BB",
                     "size_bb": to, "size_pct": round(to / pot * 100), "all_in": allin})
        cols.append(raise_f)
    acts.append({"id": "call", "label": "CALL" if stack > bet else f"CALL ALL-IN {call_amt:g} BB",
                 "size_bb": round(call_amt, 2), "size_pct": None})
    cols.append(call_f)
    acts.append({"id": "fold", "label": "FOLD", "size_bb": None, "size_pct": None})
    cols.append(fold_f)

    ev = None
    if hero_idx is not None and not np.isnan(E[hero_idx]):
        e = float(E[hero_idx])
        ev = []
        if can_raise:
            wsum = max(1e-12, float(wv.sum()))
            fe = (1.0 - float(value_w.sum()) / wsum) ** n_opp
            e_c = calc.equity_one(hero_idx, value_w)
            e_c = e if np.isnan(e_c) else e_c * float(multi[hero_idx])
            final = pot + to + (to - bet)
            ev.append(fe * pot + (1.0 - fe) * (e_c * realize * final - to))
        ev.append(e * realize * (pot + call_amt) - call_amt)
        ev.append(0.0)
    out.update(actions=acts, F=np.stack(cols, axis=1), ev=ev, facing=True,
               pot_odds=price, mdf=mdf, defended=d)
    return out
