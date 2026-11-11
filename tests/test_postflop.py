"""Phase 2 : decision postflop sur ranges filtrees, au niveau des combos."""
import time

import numpy as np
import pytest

from backend.gto_engine import equity as eq
from backend.gto_engine import postflop as pf
from backend.gto_engine import rangecalc as rc
from backend.gto_engine.ranges import RangeBook
from backend.gto_engine.solver import Solver, Spot

RIVER = ["Kh", "7c", "2d", "5s", "9c"]
FLOP = ["Kh", "7c", "2d"]


@pytest.fixture(scope="module")
def solver():
    return Solver()


def _spot(**kw):
    kw.setdefault("use_cfr", False)            # ici on teste l'heuristique
    return Spot(**kw)


# ---------------------------------------------------------------- suivi de range
def test_la_mise_adverse_reduit_sa_range(solver):
    """A9 sur K-7-2-5-9 : l'equite se calcule contre la range qui MISE.

    L'ancien moteur annoncait 75 % (contre toute la range de defense preflop).
    """
    hero = ["Ah", "9d"]
    brute = eq.equity(hero, RIVER, 1, RangeBook().weights("VS_OPEN:BB:BTN", "call"),
                      iters=50_000, rng=np.random.default_rng(0))
    r = solver.solve(_spot(hero=hero, board=RIVER, pot_bb=20, facing_bet_bb=6.7, position="BTN"))
    assert brute > 0.70
    assert r["equity"] < brute - 0.20
    assert "qui mise" in r["equity_label"]


def test_modele_de_mise_bluffs_proportionnes_a_la_taille():
    """River : bluffs / valeur = mise / (pot + mise)."""
    calc = rc.BoardCalc(RIVER)
    book = RangeBook()
    wh = rc.class_to_combo_weights(book.weights("RFI:BTN", "raise"))
    wv = np.where(calc.now, rc.class_to_combo_weights(book.weights("VS_OPEN:BB:BTN", "call")), 0)
    e = calc.equity(wh)
    for size in (0.33, 0.75, 1.0):
        p = pf.p_bet(e, wv, size, "river")
        value = pf.sig((np.nan_to_num(e) - (0.60 + 0.10 * size)) / 0.05)
        vm = (wv * value).sum()
        bm = (wv * p).sum() - vm
        assert abs(bm / vm - size / (1 + size)) < 0.02, size


def test_l_historique_filtre_la_range(solver):
    """Apres deux mises adverses, une main moyenne vaut moins que sans historique."""
    board = ["Kh", "7c", "2d", "3s", "9c"]
    base = dict(hero=["7h", "6h"], board=board, pot_bb=30, position="BB", scenario="vs_open",
                opener="BTN")
    sans = solver.solve(_spot(**base))
    hist = [{"street": "flop", "actor": "villain", "action": "bet", "size": 0.5},
            {"street": "flop", "actor": "hero", "action": "call", "size": 0.5},
            {"street": "turn", "actor": "villain", "action": "bet", "size": 0.75},
            {"street": "turn", "actor": "hero", "action": "call", "size": 0.75}]
    avec = solver.solve(_spot(history=hist, **base))
    assert avec["equity"] < sans["equity"] - 0.10
    assert "filtree par l'action" in avec["equity_label"]


def test_multiway_ranges_et_non_mains_aleatoires(solver):
    hero = ["Ah", "Ad"]
    alea = eq.equity(hero, FLOP, 3, None, iters=50_000, rng=np.random.default_rng(0))
    r = solver.solve(_spot(hero=hero, board=FLOP, pot_bb=12, position="BTN", n_opp=3))
    assert "range(s) de call preflop" in r["equity_label"]
    assert r["equity"] < alea - 0.03          # des ranges qui ont paye sont plus fortes


# ---------------------------------------------------------------- matrice
def test_matrice_reproductible():
    """Deux moteurs neufs donnent exactement la meme matrice (ancien ecart moyen : 4,6 points)."""
    a = Solver().solve(_spot(hero=["Qc", "Jc"], board=FLOP, pot_bb=6, position="BTN"))
    b = Solver().solve(_spot(hero=["Qc", "Jc"], board=FLOP, pot_bb=6, position="BTN"))
    assert a["matrix"] == b["matrix"]
    assert a["actions"] == b["actions"] and a["equity"] == b["equity"]


def test_preflop_reproductible():
    a = Solver().solve(Spot(hero=["Ah", "Qc"], position="CO"))
    b = Solver().solve(Spot(hero=["Ah", "Qc"], position="CO"))
    assert a["equity"] == b["equity"]


def test_turn_et_river_exacts():
    assert rc.BoardCalc(RIVER).exact and len(rc.BoardCalc(RIVER).boards) == 1
    turn = rc.BoardCalc(RIVER[:4])
    assert turn.exact and len(turn.boards) == 48


def test_calcul_par_combo_quand_les_couleurs_comptent(solver):
    """Board a trois coeurs : As de coeur ou non, ce n'est pas la meme main."""
    board = ["Kh", "7h", "2h"]
    avec = solver.solve(_spot(hero=["Ah", "Qd"], board=board, pot_bb=6, position="BTN"))
    sans = solver.solve(_spot(hero=["Ac", "Qd"], board=board, pot_bb=6, position="BTN"))
    assert avec["hand_class"] == sans["hand_class"] == "AQo"
    assert avec["equity"] > sans["equity"] + 0.10


# ---------------------------------------------------------------- strategie
def _decide(board, pot, bet, ip, stack=100.0, n=1):
    calc = rc.BoardCalc(board)
    book = RangeBook()
    wh = rc.class_to_combo_weights(book.weights("RFI:BTN", "raise"))
    wv = rc.class_to_combo_weights(book.weights("VS_OPEN:BB:BTN", "call"))
    if bet:
        e_v = calc.equity(wh)
        wv = wv * pf.p_bet(e_v, wv, bet / (pot - bet), pf.STREETS[len(board)])
    d = pf.decide(calc, wh, [wv] * n, None, pot=pot, bet=bet, stack=stack, ip=ip,
                  wet=eq.board_texture(board)["wet"])
    return calc, pf._normalise(wh, calc.now), d


def test_mdf_face_a_une_mise_river():
    """La range du hero defend au moins ~90 % de la MDF (pas de sur-fold exploitable)."""
    for bet in (5.0, 10.0, 20.0):
        _, wh, d = _decide(RIVER, 20 + bet, bet, ip=True)
        assert abs(d["mdf"] - 20 / (20 + bet)) < 1e-9
        assert d["defended"] >= 0.9 * d["mdf"] - 1e-6, (bet, d["defended"], d["mdf"])
        assert d["defended"] <= 1.0


def test_frequences_valides():
    for board, bet in ((FLOP, 0), (FLOP, 3), (RIVER, 0), (RIVER, 10)):
        calc, _, d = _decide(board, 12, bet, ip=True)
        F = d["F"][calc.now]
        assert np.all(F >= -1e-9) and np.allclose(F.sum(axis=1), 1.0, atol=1e-6)


def test_plusieurs_tailles_de_mise(solver):
    r = solver.solve(_spot(hero=["Kd", "Kc"], board=RIVER, pot_bb=20, position="BTN"))
    labels = [a["label"] for a in r["actions"]]
    assert labels == ["BET 33% POT", "BET 75% POT", "BET POT", "CHECK"]
    court = solver.solve(_spot(hero=["Kd", "Kc"], board=RIVER, pot_bb=20, position="BTN",
                               stack_bb=12))
    assert any(a["label"].startswith("ALL-IN 12") for a in court["actions"])
    assert max(a["size_bb"] for a in court["actions"] if a["size_bb"]) <= 12


def test_bluffs_river_doses_par_taille():
    """Bluffs / valeur du hero a chaque taille ~ mise / (pot + mise)."""
    calc, wh, d = _decide(RIVER, 20, 0, ip=True)
    E = np.nan_to_num(d["equity"])
    for k, a in enumerate(d["actions"][:-1]):
        f = a["size_pct"] / 100.0
        bet = d["F"][:, k]
        faible = E < 0.35
        bluffs, valeur = (wh * bet * faible).sum(), (wh * bet * ~faible).sum()
        assert valeur > 0
        assert abs(bluffs / valeur - f / (1 + f)) < 0.12, (a["label"], bluffs / valeur)


def test_les_bloqueurs_orientent_les_bluffs():
    """A equite egale (mains sans valeur), on bluffe plus avec ce qui bloque la range qui paie."""
    calc, wh, d = _decide(RIVER, 20, 0, ip=True)
    E = np.nan_to_num(d["equity"])
    wv = rc.class_to_combo_weights(RangeBook().weights("VS_OPEN:BB:BTN", "call"))
    e_v = np.nan_to_num(calc.equity(wh))
    blk = calc.blocker_share(wv * pf.p_call(e_v, 0.75, "river"))
    bluff = d["F"][:, :-1].sum(axis=1)
    air = calc.now & (E < 0.15)
    assert air.sum() > 50
    haut = air & (blk >= np.median(blk[air]))
    bas = air & (blk < np.median(blk[air]))
    assert bluff[haut].mean() > bluff[bas].mean() * 1.15


def test_hors_de_position_on_mise_moins():
    _, wh, ip = _decide(FLOP, 6, 0, ip=True)
    _, _, oop = _decide(FLOP, 6, 0, ip=False)
    f_ip = (wh * ip["F"][:, :-1].sum(axis=1)).sum()
    f_oop = (wh * oop["F"][:, :-1].sum(axis=1)).sum()
    assert f_oop < f_ip - 0.03


def test_flop_sec_petite_mise_flop_humide_grosse_mise():
    _, wh, sec = _decide(["Kh", "7c", "2d"], 6, 0, ip=True)
    _, wh2, hum = _decide(["Th", "9h", "8c"], 6, 0, ip=True)

    def part_petite(wh, d):
        bets = (wh[:, None] * d["F"][:, :-1]).sum(axis=0)
        return bets[0] / bets.sum()
    assert part_petite(wh, sec) > part_petite(wh2, hum) + 0.15


def test_action_principale_par_famille(solver):
    """Si miser (toutes tailles) domine, l'action principale est une mise, pas le check."""
    r = solver.solve(_spot(hero=["Ah", "5h"], board=["Kh", "7h", "2d"], pot_bb=6, position="BTN"))
    mises = sum(a["freq"] for a in r["actions"] if a["id"] == "raise")
    if mises > 0.5:
        assert r["primary"]["id"] == "raise"


def test_main_nulle_se_couche_et_nuts_relancent(solver):
    air = solver.solve(_spot(hero=["Jd", "Td"], board=RIVER, pot_bb=30, facing_bet_bb=10,
                             position="BTN"))
    assert air["primary"]["label"] == "FOLD"
    nuts = solver.solve(_spot(hero=["Kd", "Kc"], board=RIVER, pot_bb=30, facing_bet_bb=10,
                              position="BTN"))
    assert nuts["primary"]["id"] == "raise"


# ---------------------------------------------------------------- budget de temps
def test_decision_flop_sous_une_seconde():
    """Premier calcul d'un flop (aucun cache), meilleur de trois boards."""
    temps = []
    for board in (["Qs", "8d", "3c"], ["Jh", "Td", "4s"], ["Ac", "6c", "2h"]):
        s = Solver()
        t = time.perf_counter()
        s.solve(_spot(hero=["Kd", "Qd"], board=board, pot_bb=6, position="BTN"))
        temps.append(time.perf_counter() - t)
    assert min(temps) < 1.0, temps


def test_decision_turn_river_rapide():
    s = Solver()
    t = time.perf_counter()
    s.solve(_spot(hero=["Kd", "Qd"], board=RIVER[:4], pot_bb=10, position="BTN"))
    s.solve(_spot(hero=["Kd", "Qd"], board=RIVER, pot_bb=10, facing_bet_bb=5, position="BTN"))
    assert time.perf_counter() - t < 1.0
