"""Quiz : un humain repond aux memes spots que le robot, puis on compare.

    python tools/quiz.py                      # 20 spots, reponses au clavier
    python tools/quiz.py --spots 40 --seed 7  # autre serie (meme graine = memes spots)
    python tools/quiz.py --player aleatoire   # joueur simule (aleatoire | origine), sans clavier
    python tools/quiz.py --name Sami

Chaque spot est tire d'une graine : position, ligne preflop, main (dans la
range du hero), board, pot, mise a payer. Le joueur choisit une action parmi
celles du moteur. Le rapport compare ses choix a la strategie du moteur :

  - accord : l'action choisie est jouee par le moteur au moins 20 % du temps ;
  - ecart d'EV : EV de la meilleure action du moteur moins EV de l'action
    choisie, en BB (0 = aussi bien que le moteur).

Attention a la lecture : la reference est le moteur lui-meme, avec ses EV
ESTIMEES. Le quiz mesure l'ecart entre un joueur et le robot, pas la verite
du poker. Pour une mesure de resultats, voir tools/benchmark.py.

Ecrit rapports/quiz_<nom>.md et .json, par street et par position.
"""
import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from backend.gto_engine import equity as eq  # noqa: E402
from backend.gto_engine import rangecalc as rc  # noqa: E402
from backend.gto_engine.ranges import POSITIONS  # noqa: E402
from backend.gto_engine.solver import Solver, Spot  # noqa: E402
from backend.sim import legacy_solver  # noqa: E402

SUITS = {"h": "♥", "d": "♦", "c": "♣", "s": "♠"}
ORDER = POSITIONS[6]


def pretty(cards):
    return " ".join((c[0] if c[0] != "T" else "10") + SUITS[c[1]] for c in cards) or "-"


def _sample_hand(rng, weights, dead):
    """Main tiree dans une range (poids par combo), hors cartes mortes."""
    w = np.array(weights, dtype=float)
    for c in dead:
        w[rc.CARD_MASK[c]] = 0
    if w.sum() <= 0:
        w = np.where(rc.board_mask(dead), 1.0, 0.0)
    i = int(rng.choice(rc.N, p=w / w.sum()))
    return [eq.int_to_card(int(c)) for c in rc.COMBOS[i]]


def make_spots(n, seed, solver):
    """n spots reproductibles, repartis sur les streets et les positions."""
    rng = np.random.default_rng(seed)
    spots = []
    while len(spots) < n:
        street = rng.choice(["preflop", "flop", "turn", "river"], p=[0.35, 0.30, 0.20, 0.15])
        nb = {"preflop": 0, "flop": 3, "turn": 4, "river": 5}[street]
        board = [eq.int_to_card(int(c)) for c in rng.permutation(52)[:nb]]
        dead = [eq.card_to_int(c) for c in board]
        kw = {"board": board, "table_size": 6}
        if street == "preflop":
            line = rng.choice(["RFI", "vs_open", "vs_3bet"], p=[0.45, 0.35, 0.20])
            if line == "RFI":
                kw.update(position=str(rng.choice(ORDER[:5])), scenario="RFI")
            elif line == "vs_open":
                io = int(rng.integers(0, 5))
                kw.update(opener=ORDER[io], position=str(rng.choice(ORDER[io + 1:])),
                          scenario="vs_open", facing_bet_bb=3.0 if ORDER[io] == "SB" else 2.5)
            else:
                ih = int(rng.integers(0, 5))
                vp = str(rng.choice(ORDER[ih + 1:]))
                kw.update(position=ORDER[ih], villain_position=vp, scenario="vs_3bet",
                          facing_bet_bb=float(rng.choice([8.0, 9.0, 11.0])))
            # main quelconque preflop : c'est la selection de mains qu'on teste
            kw["hero"] = _sample_hand(rng, np.ones(rc.N), dead)
        else:
            if rng.random() < 0.5:                       # le hero a ouvert, la BB a paye
                kw.update(position=str(rng.choice(["HJ", "CO", "BTN"])), scenario="RFI",
                          villain_position="BB")
            else:                                        # le hero defend sa BB
                op = str(rng.choice(["HJ", "CO", "BTN"]))
                kw.update(position="BB", scenario="vs_open", opener=op, villain_position=op)
            pot = float(rng.choice([5.5, 6.5]))
            hist = []
            for st in ["flop", "turn"][:nb - 3]:         # streets deja jouees
                if rng.random() < 0.6:
                    size = float(rng.choice([0.33, 0.5, 0.75]))
                    who = rng.choice(["hero", "villain"])
                    other = "villain" if who == "hero" else "hero"
                    hist += [{"street": st, "actor": who, "action": "bet", "size": size},
                             {"street": st, "actor": other, "action": "call", "size": size}]
                    pot = round(pot * (1 + 2 * size), 1)
                else:
                    hist += [{"street": st, "actor": "villain", "action": "check", "size": None},
                             {"street": st, "actor": "hero", "action": "check", "size": None}]
            kw.update(history=hist, stack_bb=round(max(5.0, 100 - pot / 2), 1))
            if rng.random() < 0.5:
                bet = round(pot * float(rng.choice([0.33, 0.5, 0.75, 1.0])), 1)
                bet = min(bet, kw["stack_bb"])
                kw.update(facing_bet_bb=bet, pot_bb=round(pot + bet, 1))
            else:
                kw["pot_bb"] = pot
            sp = Spot(hero=[], **kw)
            w_h, _, _, _ = solver.ranges(sp, board)
            kw["hero"] = _sample_hand(rng, w_h, dead)
        spots.append(kw)
    return spots


def describe(kw, res):
    street = res["street"]
    lines = [f"{street.upper()} - vous etes {kw['position']} (6-max, tapis "
             f"{kw.get('stack_bb', 100):g} BB)"]
    sc = kw["scenario"]
    if street == "preflop":
        if sc == "RFI":
            lines.append("Personne n'a ouvert avant vous.")
        elif sc == "vs_open":
            lines.append(f"{kw['opener']} ouvre a {kw['facing_bet_bb']:g} BB.")
        else:
            lines.append(f"Vous avez ouvert, {kw['villain_position']} relance a "
                         f"{kw['facing_bet_bb']:g} BB.")
    else:
        lines.append("Preflop : " + ("vous avez ouvert, la BB a paye." if sc == "RFI"
                                     else f"{kw['opener']} a ouvert, vous avez paye en BB."))
        for h in kw.get("history") or []:
            who = "Vous" if h["actor"] == "hero" else "L'adversaire"
            act = {"bet": f"mise {round(h['size'] * 100)} % du pot", "call": "paie",
                   "check": "checke", "raise": "relance"}[h["action"]]
            lines.append(f"  {h['street']} : {who} {act}")
        lines.append(f"Board : {pretty(kw['board'])}    Pot : {res['pot_bb']:g} BB")
        if kw.get("facing_bet_bb"):
            lines.append(f"L'adversaire mise {kw['facing_bet_bb']:g} BB.")
        else:
            lines.append("A vous de parler (personne n'a mise).")
    lines.append(f"Votre main : {pretty(kw['hero'])}")
    return "\n".join(lines)


def score(res, k):
    """(accord, ecart d'EV) du choix k parmi res['actions']."""
    acts = res["actions"]
    evs = [a["ev"] for a in acts]
    gap = None
    if all(e is not None for e in evs):
        gap = round(max(evs) - evs[k], 2)
    return acts[k]["freq"] >= 0.20, gap


def legacy_choice(kw, res):
    """Choix de l'ancien moteur sur le meme spot, ramene a une action du moteur actuel."""
    sp = legacy_solver.Spot(hero=kw["hero"], board=kw["board"], pot_bb=kw.get("pot_bb"),
                            position=kw["position"], scenario=kw["scenario"],
                            opener=kw.get("opener", "CO"),
                            facing_bet_bb=kw.get("facing_bet_bb", 0.0),
                            stack_bb=kw.get("stack_bb", 100.0), iters=3000)
    old = legacy_solver.Solver(seed=0).solve(sp)
    kind = (old.get("primary") or {}).get("id", "call")
    ids = [a["id"] for a in res["actions"]]
    if kind not in ids:
        kind = "call" if "call" in ids else ids[-1]
    cands = [i for i, a in enumerate(res["actions"]) if a["id"] == kind]
    if kind == "raise" and len(cands) > 1 and old["primary"].get("size_bb"):
        tgt = old["primary"]["size_bb"]
        return min(cands, key=lambda i: abs((res["actions"][i]["size_bb"] or 0) - tgt))
    return cands[0]


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--spots", type=int, default=20)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--name", default=None)
    ap.add_argument("--player", choices=("humain", "aleatoire", "origine"), default="humain")
    ap.add_argument("--no-cfr", action="store_true", help="river : heuristique seule (plus rapide)")
    ap.add_argument("--out", default="rapports")
    a = ap.parse_args()
    name = a.name or a.player
    solver = Solver()
    rng = np.random.default_rng(a.seed + 999)
    rows = []
    for n, kw in enumerate(make_spots(a.spots, a.seed, solver), 1):
        res = solver.solve(Spot(use_cfr=not a.no_cfr, **kw))
        acts = res.get("actions") or []
        if len(acts) < 2:
            continue
        if a.player == "humain":
            print(f"\n--- Spot {n}/{a.spots} " + "-" * 40)
            print(describe(kw, res))
            for i, act in enumerate(acts, 1):
                print(f"   {i}. {act['label']}")
            k = None
            while k is None:
                ans = input("Votre action (numero, q pour arreter) : ").strip().lower()
                if ans == "q":
                    break
                if ans.isdigit() and 1 <= int(ans) <= len(acts):
                    k = int(ans) - 1
            if k is None:
                break
        elif a.player == "aleatoire":
            k = int(rng.integers(0, len(acts)))
        else:
            k = legacy_choice(kw, res)
        ok, gap = score(res, k)
        best = max(acts, key=lambda x: x["freq"])
        rows.append({"n": n, "street": res["street"], "position": kw["position"],
                     "hero": kw["hero"], "board": kw["board"], "choix": acts[k]["label"],
                     "robot": res["summary"], "accord": bool(ok), "ecart_ev": gap,
                     "methode": res.get("method", "charts preflop")})
        if a.player == "humain":
            print(f"   Robot : {res['summary']}")
            print(f"   -> {'accord' if ok else 'desaccord'}"
                  + (f", ecart d'EV {gap:.2f} BB" if gap is not None else "")
                  + (f" (le robot joue surtout {best['label']})" if not ok else ""))

    if not rows:
        print("Aucune reponse.")
        return

    def agg(key):
        out = {}
        for r in rows:
            d = out.setdefault(r[key], {"n": 0, "accord": 0, "gaps": []})
            d["n"] += 1
            d["accord"] += r["accord"]
            if r["ecart_ev"] is not None:
                d["gaps"].append(r["ecart_ev"])
        return out

    def line(label, d):
        gap = f"{np.mean(d['gaps']):.2f}" if d["gaps"] else "-"
        return f"| {label} | {d['n']} | {100 * d['accord'] / d['n']:.0f} % | {gap} |"

    total = {"n": len(rows), "accord": sum(r["accord"] for r in rows),
             "gaps": [r["ecart_ev"] for r in rows if r["ecart_ev"] is not None]}
    md = [f"# Quiz : {name} face au robot", "",
          f"{len(rows)} spots (graine {a.seed}), {time.strftime('%Y-%m-%d %H:%M')}.", "",
          "Accord : l'action choisie est jouee par le robot au moins 20 % du temps. "
          "Ecart d'EV : EV de la meilleure action du robot moins EV de l'action choisie "
          "(BB, moyenne). La reference est le robot, avec ses EV estimees.", "",
          "| | Spots | Accord | Ecart d'EV moyen (BB) |", "|---|---|---|---|",
          line("**Total**", total), "", "## Par street", "",
          "| Street | Spots | Accord | Ecart d'EV moyen (BB) |", "|---|---|---|---|"]
    by = agg("street")
    md += [line(s, by[s]) for s in ("preflop", "flop", "turn", "river") if s in by]
    md += ["", "## Par position", "", "| Position | Spots | Accord | Ecart d'EV moyen (BB) |",
           "|---|---|---|---|"]
    by = agg("position")
    md += [line(p, by[p]) for p in ORDER if p in by]
    worst = sorted([r for r in rows if r["ecart_ev"]], key=lambda r: -r["ecart_ev"])[:5]
    if worst:
        md += ["", "## Les plus gros ecarts", ""]
        md += [f"- Spot {r['n']} ({r['street']}, {r['position']}) : {pretty(r['hero'])} sur "
               f"{pretty(r['board'])} - choisi **{r['choix']}**, robot : {r['robot']} "
               f"(ecart {r['ecart_ev']:.2f} BB)" for r in worst]
    os.makedirs(a.out, exist_ok=True)
    base = os.path.join(a.out, f"quiz_{name}")
    with open(base + ".md", "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")
    with open(base + ".json", "w", encoding="utf-8") as f:
        json.dump({"name": name, "seed": a.seed, "rows": rows}, f, indent=2, ensure_ascii=False)
    gap = f"{np.mean(total['gaps']):.2f}" if total["gaps"] else "-"
    print(f"\n{name} : {total['accord']}/{total['n']} en accord avec le robot, "
          f"ecart d'EV moyen {gap} BB. Rapport : {base}.md")


if __name__ == "__main__":
    main()
