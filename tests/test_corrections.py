"""Un test par bug corrige en phase 1 (chacun echouait avant la correction)."""
import numpy as np
import pytest

from backend.gto_engine import equity as eq
from backend.gto_engine.solver import Solver, Spot


# ---------------------------------------------------------------- tirages quinte
def test_akqj_n_est_pas_bilateral():
    """AK sur Q-J-2 : seul le 10 complete (4 outs) -> ventral."""
    d = eq.describe_hand(["Ah", "Kd"], ["Qc", "Js", "2d"])["draws"]
    assert d == ["Tirage quinte ventral"]


def test_a234_n_est_pas_bilateral():
    d = eq.describe_hand(["Ah", "2d"], ["3c", "4s", "Kd"])["draws"]
    assert d == ["Tirage quinte ventral"]


def test_vrai_bilateral():
    d = eq.describe_hand(["9h", "8d"], ["7c", "6s", "2d"])["draws"]
    assert d == ["Tirage quinte bilatéral"]


def test_double_ventral():
    """J9 sur K-T-7 : le Q et le 8 completent, sans 4 cartes consecutives."""
    d = eq.describe_hand(["Jh", "9d"], ["Kc", "Ts", "7d"])["draws"]
    assert d == ["Tirage quinte double ventral"]


def test_ventral_simple():
    d = eq.describe_hand(["9h", "8d"], ["6c", "5s", "Kd"])["draws"]
    assert d == ["Tirage quinte ventral"]


# ---------------------------------------------------------------- tapis
@pytest.fixture(scope="module")
def solver():
    return Solver(seed=1)


def _tailles(res):
    return [a["size_bb"] for a in res["actions"] if a["size_bb"] is not None]


def test_mise_postflop_ne_depasse_pas_le_tapis(solver):
    r = solver.solve(Spot(hero=["Ah", "Ad"], board=["Kh", "7c", "2d"], pot_bb=20,
                          position="BTN", stack_bb=5))
    assert _tailles(r) and max(_tailles(r)) <= 5.0
    assert any("ALL-IN" in a["label"] for a in r["actions"])


def test_relance_postflop_ne_depasse_pas_le_tapis(solver):
    r = solver.solve(Spot(hero=["Kh", "Kd"], board=["Kc", "7c", "2d"], pot_bb=30,
                          facing_bet_bb=10, position="BTN", stack_bb=18))
    assert max(_tailles(r)) <= 18.0


def test_3bet_preflop_ne_depasse_pas_le_tapis(solver):
    r = solver.solve(Spot(hero=["Ah", "Ad"], position="BTN", scenario="vs_open",
                          opener="CO", facing_bet_bb=2.5, stack_bb=6))
    assert max(_tailles(r)) <= 6.0
    assert any("ALL-IN" in a["label"] for a in r["actions"])


# ---------------------------------------------------------------- BB sans relance
def test_bb_sans_relance_peut_checker(solver):
    r = solver.solve(Spot(hero=["7h", "2d"], position="BB", scenario="auto", facing_bet_bb=0))
    assert r["primary"]["label"] == "CHECK"
    assert all(a["id"] != "fold" or a["freq"] == 0 for a in r["actions"])
    # aucune main de la matrice ne se couche gratuitement
    assert all(f[2] == 0 for f in r["matrix"].values())


def test_bb_face_a_un_open_sb_explicite_garde_le_chart(solver):
    r = solver.solve(Spot(hero=["7h", "2d"], position="BB", scenario="vs_open",
                          opener="SB", facing_bet_bb=3))
    assert r["spot"]["key"] == "VS_OPEN:BB:SB"


# ---------------------------------------------------------------- range du 3-betteur
def test_range_de_3bet_depend_du_3_betteur(solver):
    base = dict(hero=["Ah", "Qh"], position="CO", scenario="vs_3bet", facing_bet_bb=8)
    m_btn, _ = solver._villain_model(Spot(villain_position="BTN", **base), "vs_3bet")
    m_bb, _ = solver._villain_model(Spot(villain_position="BB", **base), "vs_3bet")
    m_sb, _ = solver._villain_model(Spot(villain_position="SB", **base), "vs_3bet")
    assert m_btn[1] == "VS_OPEN:BTN:CO"
    assert m_bb[1] == "VS_OPEN:BB:CO"
    assert m_sb[1] == "VS_OPEN:SB:CO"
    assert solver._weights(m_btn) != solver._weights(m_bb)


# ---------------------------------------------------------------- live.py
def test_live_decision_desactivee_par_defaut():
    from backend import live
    eng = live.LiveEngine({"capture": {"mode": "monitor"}}, settings_file=None)
    try:
        assert live.DEFAULT_CONFIG["live_decision"] is False
        with eng.cfg_lock:
            eng.cfg.pop("live_decision")          # cle absente : le repli doit rester False
        eng._publish()
        assert eng.state["gto"].get("live_locked") is True
        assert eng.state["gto"]["primary"] is None
    finally:
        eng.extractor.close()
        eng.recorder.close()


def test_stats_lues_par_copie():
    from backend import live
    eng = live.LiveEngine({"capture": {"mode": "monitor"}}, settings_file=None)
    try:
        s = eng.get_stats()
        s["analyses"] = 999
        assert eng.get_stats()["analyses"] == 0
        eng.update_config({"smoothing": 5})
        assert eng.stab.window == 5
    finally:
        eng.extractor.close()
        eng.recorder.close()


# ---------------------------------------------------------------- calque
def test_calque_dessine_la_zone_du_pot_reellement_lue():
    from backend.vision import extract_table as E
    img = np.zeros((600, 1000, 3), np.uint8)
    felt = [100, 100, 800, 400]
    st = {"felt": felt, "board_boxes": [], "board": [], "hero_boxes": [], "hero": [],
          "opponent_boxes": [], "pot": None}
    out = E.draw_overlay(img, st)
    x0, x1, y0, y1 = E.POT_BAND
    px, py = int(100 + 800 * x0), int(100 + 400 * y0)
    assert tuple(out[py, px + 20]) == (0, 255, 0)            # bord haut de POT_BAND
    qx, qy = int(100 + 800 * x1), int(100 + 400 * y1)
    assert tuple(out[qy, qx - 20]) == (0, 255, 0)            # bord bas de POT_BAND


def test_plus_de_doublon_a_la_racine():
    import os
    racine = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    assert not os.path.exists(os.path.join(racine, "extract_table.py"))
