"""Banc d'essai : le moteur contre des adversaires de reference, en BB/100.

    python tools/benchmark.py                          # 1000 donnes par adversaire
    python tools/benchmark.py --deals 3000 --workers 12
    python tools/benchmark.py --hero origine           # meme mesure pour l'ancien moteur
    python tools/benchmark.py --opponents aleatoire calling-station

Parties hors ligne, en tete-a-tete, 100 BB, aucune connexion a un site.
Chaque donne est jouee deux fois avec les cartes echangees (donnes
dupliquees) : la chance des cartes se compense en grande partie. Le resultat
est un gain moyen en BB pour 100 mains avec son intervalle de confiance a
95 % ; un intervalle qui contient 0 ne permet pas de conclure.

Graine fixe : memes donnes a chaque lancement, donc resultats comparables
d'une version a l'autre. Ecrit rapports/benchmark.md et rapports/benchmark.json.
"""
import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from backend.sim import agents as A  # noqa: E402
from backend.sim import engine as G  # noqa: E402

OPPONENTS = ["aleatoire", "calling-station", "serre-agressif", "origine",
             "rock", "tag", "lag", "station-large", "maniac", "shover"]


def _chunk(args):
    hero, opp, seeds, cfr = args
    kw = {"use_cfr": True} if (cfr and hero == "actuel") else {}
    a = A.make(hero, seed=seeds[0] * 2 + 1, **kw)
    b = A.make(opp, seed=seeds[0] * 2 + 2)
    return G.duplicate_match(a, b, seeds)


def run(hero, opponents, deals, workers, seed, cfr=False):
    out = {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futs = {}
        for opp in opponents:
            seeds = list(range(seed, seed + deals))
            size = max(10, deals // (workers * 4))
            chunks = [seeds[i:i + size] for i in range(0, deals, size)]
            futs[opp] = [pool.submit(_chunk, (hero, opp, c, cfr)) for c in chunks]
        for opp, fs in futs.items():
            gains = [g for f in fs for g in f.result()]
            out[opp] = G.summary(gains)
            s = out[opp]
            print(f"  {hero:9s} contre {opp:16s} {s['bb100']:+8.1f} BB/100  "
                  f"IC 95 % [{s['bas']:+.1f} ; {s['haut']:+.1f}]  ({s['n']} donnes x 2)")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--hero", nargs="+", default=["actuel", "origine"],
                    choices=list(A.AGENTS) + ["adapte"],
                    help="adapte : moteur actuel + lecture des adversaires (simulateur seulement)")
    ap.add_argument("--opponents", nargs="+", default=OPPONENTS, choices=list(A.AGENTS))
    ap.add_argument("--deals", type=int, default=1000, help="donnes par adversaire (x 2 mains)")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--seed", type=int, default=20261111)
    ap.add_argument("--cfr", action="store_true", help="solveur river actif (plus lent)")
    ap.add_argument("--out", default="rapports/benchmark")
    a = ap.parse_args()

    t0 = time.perf_counter()
    results = {}
    for hero in a.hero:
        opps = [o for o in a.opponents if o != hero]
        print(f"{hero} ({a.deals} donnes dupliquees par adversaire, graine {a.seed})")
        results[hero] = run(hero, opps, a.deals, a.workers, a.seed, a.cfr)
    dt = time.perf_counter() - t0

    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out + ".json", "w", encoding="utf-8") as f:
        json.dump({"deals": a.deals, "seed": a.seed, "cfr": a.cfr, "results": results}, f,
                  indent=2, ensure_ascii=False)
    lines = ["# Banc d'essai : moteur contre adversaires de reference", "",
             f"Tete-a-tete, 100 BB, {a.deals} donnes dupliquees par adversaire "
             f"({2 * a.deals} mains), graine {a.seed}. Solveur river "
             f"{'actif' if a.cfr else 'inactif (heuristique seule)'}. Duree : {dt:.0f} s.", "",
             "Gain en BB pour 100 mains ; entre crochets, l'intervalle de confiance a 95 %. "
             "Un intervalle qui contient 0 ne permet pas de conclure.", "",
             "| Joueur | Adversaire | BB/100 | IC 95 % | Conclusion |", "|---|---|---|---|---|"]
    for hero, res in results.items():
        for opp, s in res.items():
            verdict = "gagne" if s["bas"] > 0 else "perd" if s["haut"] < 0 else "non concluant"
            lines.append(f"| {hero} | {opp} | {s['bb100']:+.1f} | "
                         f"[{s['bas']:+.1f} ; {s['haut']:+.1f}] | {verdict} |")
    with open(a.out + ".md", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"rapport : {a.out}.md ({dt:.0f} s)")


if __name__ == "__main__":
    main()
