"""Entraine le classifieur de cartes (rangs et enseignes) sur les captures annotees.

    python tools/train_cards.py                 # validation croisee + modele final
    python tools/train_cards.py --no-save       # validation croisee seule

Recolte : la vision est lancee sur chaque capture de captures/labels.json, a
plusieurs echelles (fenetre plus ou moins grande) ; chaque glyphe isole est
associe a la verite terrain de la carte. Les modeles de rangs deja valides
(templates/ranks) s'ajoutent aux exemples de rangs.

Validation croisee PAR CAPTURE : les glyphes d'une meme capture (toutes
echelles) sont soit tous a l'entrainement, soit tous au test. C'est la mesure
honnete : l'evaluation sur les captures d'entrainement, elle, est optimiste.

Sortie : backend/vision/models/cards.npz et rapports/classifieur.md
(precision, matrices de confusion).
"""
import argparse
import json
import os
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from backend.vision import card_classifier as C  # noqa: E402
from backend.vision import extract_table as E  # noqa: E402
from backend.vision.screen_capture import imread  # noqa: E402

SCALES = (1.0, 0.9, 0.8, 0.7, 0.62, 0.55)


def _rank_label(code):
    r = code[:-1].upper()
    return "10" if r in ("T", "10") else r


def collect(labels_path):
    """-> (rangs, enseignes) : listes de (vecteur, classe, groupe = capture)."""
    with open(labels_path, encoding="utf-8") as f:
        labels = {k: v for k, v in json.load(f).items() if not k.startswith("_")}
    folder = os.path.dirname(os.path.abspath(labels_path))
    ranks, suits = [], []
    E.CARD_MODE = "templates"            # la recolte ne depend pas d'un ancien classifieur
    for g, (name, lab) in enumerate(sorted(labels.items())):
        img0 = imread(os.path.join(folder, name))
        if img0 is None:
            continue
        if lab.get("crop"):
            x0, y0, x1, y1 = lab["crop"]
            img0 = img0[y0:y1, x0:x1]
        for sc in SCALES:
            img = img0 if sc == 1.0 else cv2.resize(img0, None, fx=sc, fy=sc,
                                                    interpolation=cv2.INTER_AREA)
            felt = E.find_felt(img)
            _, boxes = E.detect_board_cards(img, felt)
            cards = []                                       # (verite, glyphes deposes)
            for i, box in enumerate(boxes):
                E.TAP = []
                E.read_board_card(img, box)
                truth = lab.get("board") or []
                cards.append((truth[i] if i < len(truth) else None, E.TAP))
            E.TAP = []
            hero = E.detect_hero_cards(img, felt)
            tap, truth = E.TAP, lab.get("hero") or []
            E.TAP = None
            # chaque carte du hero depose un rang puis une enseigne, dans l'ordre
            per = [tap[k:k + 2] for k in range(0, len(tap), 2)]
            if len(per) == len(hero):
                for i, items in enumerate(per):
                    cards.append((truth[i] if i < len(truth) else None, items))
            for code, items in cards:
                if not code:
                    continue
                for kind, glyph, _red in items:
                    if kind == "rank":
                        ranks.append((C.prep(glyph, C.RANK_SIZE), C.RANKS.index(_rank_label(code)), g))
                    elif kind == "suit" and len([1 for k, _, _ in items if k == "suit"]) == 1:
                        suits.append((C.prep(glyph, C.SUIT_SIZE), C.SUITS.index(code[-1].lower()), g))
    # modeles de rangs valides : exemples supplementaires (groupe -1 : toujours a l'entrainement)
    for name in sorted(os.listdir(E.TEMPLATE_DIR)) if os.path.isdir(E.TEMPLATE_DIR) else []:
        im = cv2.imdecode(np.fromfile(os.path.join(E.TEMPLATE_DIR, name), np.uint8),
                          cv2.IMREAD_GRAYSCALE)
        r = name.split("_")[0]
        if im is not None and r in C.RANKS:
            ranks.append((C.prep(im, C.RANK_SIZE), C.RANKS.index(r), -1))
    return ranks, suits


def _arrays(data):
    return (np.stack([d[0] for d in data]).astype(np.float32),
            np.array([d[1] for d in data]), np.array([d[2] for d in data]))


def cross_validate(data, classes, size, folds=4, steps=1200, red_pairs=False):
    """Validation croisee par capture. -> (precision, matrice de confusion)."""
    x, y, g = _arrays(data)
    groups = np.array(sorted(set(g[g >= 0])))
    rng = np.random.default_rng(0)
    rng.shuffle(groups)
    conf = np.zeros((len(classes), len(classes)), dtype=int)
    for f in range(folds):
        test_groups = set(groups[f::folds].tolist())
        te = np.array([gi in test_groups for gi in g])
        model = C.train(x[~te], y[~te], len(classes), size, seed=f, steps=steps)
        p = model.proba(x[te])
        if red_pairs:
            # comme en production : la couleur du symbole limite a deux enseignes
            red = np.isin(y[te], [1, 2])
            p[red][:, [0, 3]] = 0
            mask = np.where(red[:, None], np.array([0, 1, 1, 0]), np.array([1, 0, 0, 1]))
            p = p * mask
        for t, q in zip(y[te], p.argmax(axis=1)):
            conf[t, q] += 1
    return conf.trace() / max(1, conf.sum()), conf


def _table(conf, classes):
    lines = ["| attendu \\\\ lu | " + " | ".join(classes) + " |",
             "|---|" + "---|" * len(classes)]
    for i, c in enumerate(classes):
        lines.append(f"| **{c}** | " + " | ".join(str(v) if v else "·" for v in conf[i]) + " |")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--labels", default="captures/labels.json")
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--no-save", action="store_true")
    ap.add_argument("--report", default="rapports/classifieur.md")
    a = ap.parse_args()

    t0 = time.perf_counter()
    ranks, suits = collect(a.labels)
    n_img = len({d[2] for d in ranks if d[2] >= 0})
    print(f"exemples : {len(ranks)} rangs, {len(suits)} enseignes, {n_img} captures "
          f"x {len(SCALES)} echelles ({time.perf_counter() - t0:.0f} s)")
    counts = np.bincount([d[1] for d in ranks], minlength=13)
    print("rangs par classe :", dict(zip(C.RANKS, counts.tolist())))
    print("enseignes par classe :", dict(zip(C.SUITS, np.bincount([d[1] for d in suits],
                                                                  minlength=4).tolist())))

    acc_r, conf_r = cross_validate(ranks, C.RANKS, C.RANK_SIZE, steps=a.steps)
    acc_s, conf_s = cross_validate(suits, C.SUITS, C.SUIT_SIZE, steps=a.steps, red_pairs=True)
    print(f"validation croisee par capture : rangs {100 * acc_r:.1f} % "
          f"({conf_r.trace()}/{conf_r.sum()}), enseignes {100 * acc_s:.1f} % "
          f"({conf_s.trace()}/{conf_s.sum()})")

    if not a.no_save:
        xr, yr, _ = _arrays(ranks)
        xs, ys, _ = _arrays(suits)
        rm = C.train(xr, yr, 13, C.RANK_SIZE, seed=0, steps=a.steps)
        sm = C.train(xs, ys, 4, C.SUIT_SIZE, seed=0, steps=a.steps)
        C.save(rm, sm, meta=f"{len(ranks)} rangs, {len(suits)} enseignes, {n_img} captures")
        print(f"modele ecrit : {C.MODEL_PATH}")

    os.makedirs(os.path.dirname(a.report) or ".", exist_ok=True)
    with open(a.report, "w", encoding="utf-8") as f:
        f.write("# Classifieur de cartes\n\n"
                f"Exemples : {len(ranks)} glyphes de rang et {len(suits)} symboles d'enseigne, "
                f"tires de {n_img} captures annotees lues a {len(SCALES)} echelles "
                f"(plus les modeles de rangs valides).\n\n"
                "Validation croisee par capture (4 plis) : les glyphes d'une meme capture ne "
                "sont jamais a la fois a l'entrainement et au test.\n\n"
                f"- Rangs : **{100 * acc_r:.1f} %** ({conf_r.trace()}/{conf_r.sum()})\n"
                f"- Enseignes : **{100 * acc_s:.1f} %** ({conf_s.trace()}/{conf_s.sum()})\n\n"
                "Rangs absents ou rares dans les captures : "
                + ", ".join(f"{r} ({c})" for r, c in zip(C.RANKS, counts) if c < 12) + ".\n\n"
                "## Matrice de confusion des rangs\n\n" + _table(conf_r, C.RANKS) + "\n\n"
                "## Matrice de confusion des enseignes\n\n" + _table(conf_s, C.SUITS) + "\n")
    print(f"rapport : {a.report}")


if __name__ == "__main__":
    main()
