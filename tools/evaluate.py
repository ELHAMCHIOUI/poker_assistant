"""Evaluation chiffree de la vision sur des captures annotees.

    python tools/evaluate.py                          # captures/labels.json, echelles 1 / 0.75 / 0.55
    python tools/evaluate.py --scales 1 0.5 --cold    # sans cache OCR (temps "a froid")
    python tools/evaluate.py --overlay eval_out       # ecrit les calques annotes

Pour chaque image et chaque echelle (simule une fenetre plus petite), compare
la lecture a la verite terrain : cartes du board et du hero (carte par carte),
pot, nombre d'adversaires, position du hero (bouton donneur), mise et tapis de
chaque siege. Affiche la precision par champ, les confusions de
cartes, les temps d'analyse et la part des rangs lus par modele / par OCR.
"""
import argparse
import json
import os
import statistics
import sys
import time
from collections import Counter

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from backend.vision import extract_table as E  # noqa: E402
from backend.vision.screen_capture import imread  # noqa: E402


def compare_cards(got, exp, conf):
    """-> (justes, evaluees). Une carte attendue a null (cachee) n'est pas evaluee."""
    ok = tot = 0
    for i, e in enumerate(exp):
        if e is None:
            continue
        g = got[i] if i < len(got) else None
        tot += 1
        if g == e:
            ok += 1
        else:
            conf[(e, g or "??")] += 1
    # carte detectee en trop (ex. plaque prise pour une carte)
    for g in got[len(exp):]:
        tot += 1
        conf[("(aucune)", g or "??")] += 1
    return ok, tot


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--labels", default="captures/labels.json")
    ap.add_argument("--scales", type=float, nargs="+", default=[1.0, 0.75, 0.55])
    ap.add_argument("--cold", action="store_true", help="vide le cache OCR avant chaque image")
    ap.add_argument("--overlay", help="dossier ou ecrire les calques annotes")
    ap.add_argument("--cards", choices=("auto", "classifier", "templates", "ocr"), default="auto",
                    help="methode de lecture des cartes (pour comparer avant / apres)")
    a = ap.parse_args()
    E.CARD_MODE = a.cards

    with open(a.labels, encoding="utf-8") as f:
        labels = {k: v for k, v in json.load(f).items() if not k.startswith("_")}
    folder = os.path.dirname(os.path.abspath(a.labels))
    if a.overlay:
        os.makedirs(a.overlay, exist_ok=True)

    ex = E.TableExtractor()
    score = {k: [0, 0] for k in ("board", "hero", "pot", "opponents", "hero_position",
                                 "bets", "stacks")}
    conf = Counter()
    times = []
    rows = []
    for name, lab in labels.items():
        img0 = imread(os.path.join(folder, name))
        if img0 is None:
            print(f"!! illisible : {name}")
            continue
        if lab.get("crop"):
            x0, y0, x1, y1 = lab["crop"]
            img0 = img0[y0:y1, x0:x1]
        for sc in a.scales:
            img = img0 if sc == 1.0 else cv2.resize(img0, None, fx=sc, fy=sc,
                                                    interpolation=cv2.INTER_AREA)
            if a.cold:
                E.OCR_CACHE.data.clear()
            t = time.perf_counter()
            st = ex.analyze(img)
            times.append((time.perf_counter() - t) * 1000)
            marks = []
            for k in ("board", "hero"):
                if lab.get(k) is not None:
                    ok, tot = compare_cards(st[k], lab[k], conf)
                    score[k][0] += ok
                    score[k][1] += tot
                    marks.append(f"{k} {ok}/{tot}")
            for k in ("pot", "opponents", "hero_position"):
                if lab.get(k) is not None:
                    good = st[k] == lab[k]
                    score[k][0] += good
                    score[k][1] += 1
                    marks.append(f"{k} {'ok' if good else 'X (' + str(st[k]) + ')'}")
            for k in ("bets", "stacks"):                 # siege par siege
                if lab.get(k) is not None:
                    ok = sum(1 for g, e in zip(st[k], lab[k]) if g == e)
                    score[k][0] += ok
                    score[k][1] += len(lab[k])
                    marks.append(f"{k} {ok}/{len(lab[k])}")
            rows.append((name[:34], sc, img.shape[1], " | ".join(marks)))
            if a.overlay:
                base = os.path.splitext(name)[0].replace(" ", "_")
                ok, buf = cv2.imencode(".jpg", ex.annotate(img, st))
                if ok:
                    buf.tofile(os.path.join(a.overlay, f"{base}_x{sc}.jpg"))

    print(f"{'image':36s} {'echelle':>7s} {'larg.':>6s}  resultat")
    for n, sc, w, m in rows:
        print(f"{n:36s} {sc:7.2f} {w:6d}  {m}")
    print("\n--- precision")
    for k, (ok, tot) in score.items():
        if tot:
            print(f"  {k:10s} {ok:3d}/{tot:<3d}  {100.0 * ok / tot:5.1f} %")
    if conf:
        print("\n--- confusions (attendu -> lu)")
        for (e, g), n in conf.most_common():
            print(f"  {e:8s} -> {g:8s} x{n}")
    print("\n--- temps d'analyse : "
          f"median {statistics.median(times):.0f} ms, max {max(times):.0f} ms"
          f"{' (a froid)' if a.cold else ''}")
    s, c = E.TEMPLATE_STATS, E.CARD_STATS
    print(f"--- cartes (mode {a.cards}) : rangs {c['rank_classifier']} par classifieur, "
          f"{s['template']} par modele, {s['ocr']} par OCR ; enseignes "
          f"{c['suit_classifier']} par classifieur, {c['suit_rules']} par regles")
    print(f"--- modeles de rangs : {len(E.RANK_TEMPLATES.items)} actifs, "
          f"{len(E.RANK_TEMPLATES.pending_names())} en attente de validation")
    ex.close()


if __name__ == "__main__":
    main()
