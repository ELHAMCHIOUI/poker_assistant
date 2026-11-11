"""Valide les modeles de rangs proposes automatiquement par la vision.

    python tools/validate_templates.py            # passe en revue le dossier d'attente
    python tools/validate_templates.py --list     # liste seulement

Un modele propose (templates/pending) n'est jamais utilise tant qu'il n'a pas
ete valide ici : une mauvaise lecture enregistree polluerait toutes les
suivantes. Pour chaque glyphe : Entree = accepter le rang propose, un rang
(2-10, J, Q, K, A) = accepter en corrigeant, n = rejeter, q = quitter.
"""
import argparse
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from backend.vision import extract_table as E  # noqa: E402

RANKS = {"2", "3", "4", "5", "6", "7", "8", "9", "10", "J", "Q", "K", "A"}


def ascii_art(path):
    im = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_GRAYSCALE)
    return "\n".join("".join("#" if v > 127 else "." for v in row) for row in im[::2])


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args()
    t = E.RANK_TEMPLATES
    names = t.pending_names()
    if not names:
        print("Aucun modele en attente.")
        return
    for name in names:
        rank = name.split("_")[0]
        if a.list:
            print(name)
            continue
        print(ascii_art(os.path.join(t.pending, name)))
        ans = input(f"{name} - rang propose : {rank}  [Entree / rang / n / q] ").strip().upper()
        if ans == "Q":
            break
        if ans == "N":
            t.reject(name)
            print("  rejete")
        elif ans == "" or ans in RANKS:
            print("  accepte ->", os.path.basename(t.accept(name, ans or None)))
        else:
            print("  reponse non comprise : laisse en attente")


if __name__ == "__main__":
    main()
