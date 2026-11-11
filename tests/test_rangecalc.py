"""Calcul range contre range : exactitude contre une enumeration naive."""
import itertools
import time

import numpy as np
import pytest

from backend.gto_engine import equity as eq
from backend.gto_engine import rangecalc as rc
from backend.gto_engine.ranges import RangeBook


def _naif_river(board, i, w):
    """Equite du combo i contre w sur une river, par enumeration directe."""
    b = rc.cards_to_ints(board)
    hero = [int(c) for c in rc.COMBOS[i]]
    hs = eq.evaluate(np.array([hero + b]))[0]
    num = den = 0.0
    for j, (c, d) in enumerate(rc.COMBOS):
        if w[j] <= 0 or {int(c), int(d)} & set(hero + b):
            continue
        vs = eq.evaluate(np.array([[int(c), int(d)] + b]))[0]
        num += w[j] * (1.0 if hs > vs else 0.5 if hs == vs else 0.0)
        den += w[j]
    return num / den


def test_tables():
    assert rc.N == 1326
    assert rc.CARD_COMBOS.shape == (52, 51)
    assert rc.disjoint_mask(0).sum() == 1225            # C(50, 2)


def test_river_exact_contre_enumeration():
    board = ["Kh", "7c", "2d", "5s", "9c"]
    w = rc.class_to_combo_weights(RangeBook().weights("VS_OPEN:BB:BTN", "call"))
    calc = rc.BoardCalc(board)
    e = calc.equity(w)
    rng = np.random.default_rng(0)
    ok = np.nonzero(calc.now)[0]
    for i in rng.choice(ok, 12, replace=False):
        assert abs(e[i] - _naif_river(board, i, w)) < 1e-9
        assert abs(calc.equity_one(i, w) - e[i]) < 1e-9
    assert np.isnan(e[~calc.now]).all()


def test_river_avec_egalites_le_board_joue():
    """Quinte flush royale au board : tout le monde partage, equite 0,5 partout."""
    calc = rc.BoardCalc(["Ah", "Kh", "Qh", "Jh", "Th"])
    e = calc.equity(np.ones(rc.N))
    assert np.allclose(e[calc.now], 0.5)


def test_turn_exact_contre_monte_carlo():
    board = ["Kh", "7c", "2d", "5s"]
    weights = RangeBook().weights("RFI:BTN", "raise")
    calc = rc.BoardCalc(board)
    e = calc.equity(rc.class_to_combo_weights(weights))
    for hero in (["Ah", "9d"], ["7h", "7d"], ["Qc", "Jc"]):
        mc = eq.equity(hero, board, 1, weights, iters=200_000, rng=np.random.default_rng(1))
        assert abs(e[rc.combo_index(*hero)] - mc) < 0.006


def test_flop_complet_contre_monte_carlo():
    board = ["Kh", "7c", "2d"]
    weights = RangeBook().weights("RFI:BTN", "raise")
    calc = rc.BoardCalc(board, max_runouts=None)
    assert calc.exact and len(calc.boards) == 1176       # C(49, 2)
    e = calc.equity(rc.class_to_combo_weights(weights))
    for hero in (["Ah", "9d"], ["7h", "7d"], ["Qc", "Jc"]):
        mc = eq.equity(hero, board, 1, weights, iters=200_000, rng=np.random.default_rng(1))
        assert abs(e[rc.combo_index(*hero)] - mc) < 0.006


def test_flop_echantillonne_est_reproductible_et_proche():
    board = ["Kh", "7c", "2d"]
    w = np.ones(rc.N)
    a = rc.BoardCalc(board).equity(w)
    b = rc.BoardCalc(board).equity(w)
    assert np.array_equal(a, b, equal_nan=True)          # meme board -> memes fins
    exact = rc.BoardCalc(board, max_runouts=None).equity(w)
    ca, ce = rc.class_mean(a, rc.board_mask(board)), rc.class_mean(exact, rc.board_mask(board))
    ecarts = [abs(ca[h] - ce[h]) for h in ca if ca[h] is not None]
    # l'ancienne matrice (140 tirages par classe) variait de 4,6 points en moyenne
    assert np.mean(ecarts) < 0.012 and max(ecarts) < 0.05


def test_temps_de_calcul():
    t = time.perf_counter()
    calc = rc.BoardCalc(["Qs", "8d", "3c"])
    calc.equity(np.ones(rc.N))
    assert time.perf_counter() - t < 1.0
