"""Phase 4 : profil de table, modeles en attente, classifieur (sans Tesseract)."""
import json
import os

import cv2
import numpy as np
import pytest

from backend.vision import card_classifier as C
from backend.vision import extract_table as E


def test_profil_charge_et_complet():
    assert E.PROFILE["name"] == "Betclic 6-max"
    n = len(E.SEAT_ANCHORS)
    assert n == 6 == len(E.DEALER_SPOTS) == len(E.BET_SPOTS) == len(E.STACK_ROIS)
    assert isinstance(E.FELT_LO, tuple) and len(E.FELT_LO) == 3


def test_profil_incomplet_refuse(tmp_path):
    with open(os.path.join(E.PROFILE_DIR, "betclic_6max.json"), encoding="utf-8") as f:
        data = json.load(f)
    data.pop("BET_SPOTS")
    p = tmp_path / "casse.json"
    p.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError):
        E.load_profile(str(p))
    E.load_profile("betclic_6max")                  # on remet le profil par defaut


def test_profil_personnalise_change_les_zones(tmp_path):
    with open(os.path.join(E.PROFILE_DIR, "betclic_6max.json"), encoding="utf-8") as f:
        data = json.load(f)
    data["POT_BAND"] = [0.1, 0.2, 0.3, 0.4]
    p = tmp_path / "autre.json"
    p.write_text(json.dumps(data), encoding="utf-8")
    try:
        E.load_profile(str(p))
        assert E.POT_BAND == (0.1, 0.2, 0.3, 0.4)
    finally:
        E.load_profile("betclic_6max")
    assert E.POT_BAND == (0.33, 0.72, 0.14, 0.38)


def _glyphe(seed):
    rng = np.random.default_rng(seed)
    return (rng.random((40, 30)) > 0.5).astype(np.uint8) * 255


def test_un_modele_appris_attend_la_validation(tmp_path):
    """Un glyphe appris automatiquement n'influence aucune lecture avant d'etre valide."""
    t = E._RankTemplates(str(tmp_path / "ranks"), pending=str(tmp_path / "pending"))
    g = _glyphe(1)
    assert t.learn("K", g) is True
    assert t.items == [] and t.match(g) == (None, 0.0)       # pas encore actif
    assert len(t.pending_names()) == 1
    assert not os.path.isdir(tmp_path / "ranks") or not os.listdir(tmp_path / "ranks")
    t.accept(t.pending_names()[0])
    rank, score = t.match(g)
    assert rank == "K" and score > 0.99
    assert t.pending_names() == []


def test_validation_avec_rang_corrige_et_rejet(tmp_path):
    t = E._RankTemplates(str(tmp_path / "ranks"), pending=str(tmp_path / "pending"))
    t.learn("Q", _glyphe(2))
    t.accept(t.pending_names()[0], "9")                       # l'OCR s'etait trompe
    assert t.match(_glyphe(2))[0] == "9"
    t.learn("A", _glyphe(3))
    t.reject(t.pending_names()[0])
    assert t.pending_names() == [] and len(t.items) == 1


def test_classifieur_apprend_des_formes_simples():
    """Le MLP et l'augmentation separent des formes synthetiques jamais vues telles quelles."""
    def forme(k, rng):
        im = np.zeros((32, 24), np.uint8)
        if k == 0:
            cv2.rectangle(im, (4, 4), (19, 27), 255, 3)
        elif k == 1:
            cv2.line(im, (3, 3), (20, 28), 255, 3)
            cv2.line(im, (20, 3), (3, 28), 255, 3)
        else:
            cv2.circle(im, (12, 16), 9, 255, -1)
        return C.prep(im, C.RANK_SIZE)
    rng = np.random.default_rng(0)
    x = np.stack([forme(k % 3, rng) for k in range(30)])
    y = np.array([k % 3 for k in range(30)])
    model = C.train(x, y, 3, C.RANK_SIZE, seed=0, steps=250)
    test = np.stack([C.augment(forme(k, rng), rng, C.RANK_SIZE) for k in (0, 1, 2) for _ in range(20)])
    truth = np.repeat([0, 1, 2], 20)
    assert (model.proba(test).argmax(axis=1) == truth).mean() > 0.95


def test_modele_entraine_present_et_utilisable():
    clf = C.load()
    assert clf is not None, "lancer : python tools/train_cards.py"
    rank, conf = clf.predict_rank(_glyphe(5))
    assert rank in C.RANKS and 0.0 <= conf <= 1.0
    suit, conf = clf.predict_suit(_glyphe(6)[:24, :24], red=True)
    assert suit in ("d", "h")                                 # la couleur borne le choix


def test_lecture_des_mises_sur_image_synthetique():
    """Aucun texte devant un siege -> aucune mise (pas d'appel OCR)."""
    img = np.zeros((600, 1000, 3), np.uint8)
    img[:] = (60, 120, 30)
    assert E.detect_bets(img, (100, 100, 800, 400)) == [None] * 6
