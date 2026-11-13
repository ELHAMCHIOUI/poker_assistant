"""Enregistrement automatique des captures et reglages retenus entre deux lancements."""
import json

import numpy as np

from backend import live
from backend.capture_recorder import CaptureRecorder


def _vision(**kw):
    v = {"image_size": [1920, 1200], "felt": [382, 378, 1162, 515],
         "hero": ["Kc", "Ah"], "board": [], "pot": 0.07, "bets": [None, 0.02, None, None, None, 0.05],
         "street_key": "preflop"}
    v.update(kw)
    return v


def _rec(tmp_path):
    return CaptureRecorder(str(tmp_path / "captures"))


FRAME = np.zeros((20, 20, 3), np.uint8)


def test_qualite_refuse_les_images_mal_calibrees():
    ok, _ = CaptureRecorder.quality(_vision())
    assert ok
    for bad, why in ((dict(image_size=[800, 500]), "fenetre trop petite"),
                     (dict(felt=[0, 0, 1920, 1200]), "feutre non detecte"),
                     (dict(hero=["Kc", None]), "cartes du hero"),
                     (dict(board=["7s", None, "6d"]), "board")):
        ok, reason = CaptureRecorder.quality(_vision(**bad))
        assert not ok and why in reason


def test_mode_street_une_image_par_street(tmp_path):
    rec = _rec(tmp_path)
    try:
        assert rec.maybe_auto(FRAME, _vision(), confirmed=False) is None      # lecture non confirmee
        assert rec.maybe_auto(FRAME, _vision(), confirmed=True)
        assert rec.maybe_auto(FRAME, _vision(pot=0.20), confirmed=True) is None  # meme street
        assert rec.maybe_auto(FRAME, _vision(board=["7s", "8d", "6d"]), confirmed=True)
        assert rec.count == 2
    finally:
        rec.close()


def test_mode_action_une_image_par_action(tmp_path):
    rec = _rec(tmp_path)
    try:
        assert rec.maybe_auto(FRAME, _vision(), True, mode="action")
        assert rec.maybe_auto(FRAME, _vision(), True, mode="action") is None
        assert rec.maybe_auto(FRAME, _vision(pot=0.20, bets=[0.05, 0.10, None, None, None, 0.05]),
                              True, mode="action")
        assert rec.count == 2
    finally:
        rec.close()


def test_image_refusee_donne_la_raison(tmp_path):
    rec = _rec(tmp_path)
    try:
        assert rec.maybe_auto(FRAME, _vision(image_size=[700, 450]), True) is None
        assert "fenetre trop petite" in rec.last_skip
    finally:
        rec.close()


def test_reglages_retenus_entre_deux_lancements(tmp_path):
    f = tmp_path / "reglages.json"
    eng = live.LiveEngine({"capture": {"mode": "monitor"}}, settings_file=str(f))
    try:
        assert eng.get_config()["save_captures"] is True                   # actif par defaut
        eng.update_config({"save_mode": "action", "big_blind": 0.05,
                           "capture": {"mode": "window", "window_title": "Table test"}})
    finally:
        eng.extractor.close()
        eng.recorder.close()
    saved = json.loads(f.read_text(encoding="utf-8"))
    assert saved["save_mode"] == "action" and saved["big_blind"] == 0.05
    eng2 = live.LiveEngine({}, settings_file=str(f))                       # nouveau lancement
    try:
        cfg = eng2.get_config()
        assert cfg["save_mode"] == "action"
        assert cfg["capture"]["window_title"] == "Table test"
    finally:
        eng2.extractor.close()
        eng2.recorder.close()


def test_mode_revue_jamais_retenu(tmp_path):
    f = tmp_path / "reglages.json"
    live.save_settings({"capture": {"mode": "image", "image_path": "x.png"}, "big_blind": 0.05}, str(f))
    saved = json.loads(f.read_text(encoding="utf-8"))
    assert "capture" not in saved and saved["big_blind"] == 0.05
