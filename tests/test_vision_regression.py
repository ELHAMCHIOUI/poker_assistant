"""Non-regression de la vision sur les captures annotees (captures/labels.json).

Lent (Tesseract) : `pytest -m vision` pour le lancer seul, `-m "not vision"`
pour l'exclure.
"""
import json
import os

import pytest

from backend.vision import extract_table as E
from backend.vision.screen_capture import imread

DOSSIER = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "captures")

pytestmark = pytest.mark.vision


def _labels():
    with open(os.path.join(DOSSIER, "labels.json"), encoding="utf-8") as f:
        return {k: v for k, v in json.load(f).items() if not k.startswith("_")}


@pytest.fixture(scope="module")
def extracteur():
    if not E.TableExtractor.tesseract_available():
        pytest.skip("Tesseract introuvable")
    ex = E.TableExtractor()
    yield ex
    ex.close()


@pytest.mark.parametrize("nom", sorted(_labels()))
def test_capture(nom, extracteur):
    lab = _labels()[nom]
    img = imread(os.path.join(DOSSIER, nom))
    assert img is not None, f"image illisible : {nom}"
    if lab.get("crop"):
        x0, y0, x1, y1 = lab["crop"]
        img = img[y0:y1, x0:x1]
    st = extracteur.analyze(img)
    try:
        _compare(lab, st)
    except AssertionError:
        # Defaut deja identifie dans labels.json : signale, sans faire echouer
        # la suite ; s'il est corrige, le test passe normalement.
        if lab.get("erreur_connue"):
            pytest.xfail(lab["erreur_connue"])
        raise


def _compare(lab, st):
    for champ in ("board", "hero"):
        if lab.get(champ) is None:
            continue
        for i, attendu in enumerate(lab[champ]):
            if attendu is None:                    # carte cachee : non evaluee
                continue
            assert i < len(st[champ]) and st[champ][i] == attendu, (champ, st[champ], lab[champ])
        assert len(st[champ]) <= len(lab[champ]), (champ, st[champ], lab[champ])
    for champ in ("pot", "opponents", "hero_position"):
        if lab.get(champ) is not None:
            assert st[champ] == lab[champ], (champ, st[champ], lab[champ])
    if lab.get("bets") is not None:                # mise posee devant chaque siege
        assert st["bets"] == lab["bets"], (st["bets"], lab["bets"])
    if lab.get("stacks") is not None:
        assert st["stacks"] == lab["stacks"], (st["stacks"], lab["stacks"])
