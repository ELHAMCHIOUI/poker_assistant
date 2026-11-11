"""Phase 3 : solveur CFR river, valide sur des jeux dont la solution est connue."""
import time

import numpy as np
import pytest

from backend.gto_engine import rangecalc as rc
from backend.gto_engine import river_cfr as cfr
from backend.gto_engine.ranges import RangeBook
from backend.gto_engine.solver import Solver, Spot

RIVER = ["Kh", "7c", "2d", "5s", "9c"]


def _jeu_polarise(mise, nuts=1.0, air=1.0):
    """OOP : nuts ou air. IP : un bluff-catcher. Pot 1, une seule mise (a tapis), pas de relance."""
    cmp = np.array([[1.0], [-1.0]])
    return cfr.RiverGame([nuts, air], [1.0], cmp, np.ones((2, 1)), pot=1.0, stack=mise,
                         sizes_oop=(mise,), sizes_ip=(), raise_oop=None, raise_ip=None)


@pytest.mark.parametrize("mise", [0.5, 1.0, 2.0])
def test_jeu_polarise_solution_connue(mise):
    """Bluffs / valeur = s / (1 + s) ; le bluff-catcher paie 1 / (1 + s)."""
    g = _jeu_polarise(mise).solve(iterations=3000)
    racine = g.strategy(g.root)                    # lignes : [bet, check] ; colonnes : [nuts, air]
    assert racine[0, 0] > 0.99                     # les nuts misent toujours
    assert abs(racine[0, 1] - mise / (1 + mise)) < 0.02
    face = g.strategy(g.node(0))                   # [call, fold] du bluff-catcher
    assert g.node(0).labels == ["call", "fold"]
    assert abs(face[0, 0] - 1 / (1 + mise)) < 0.02
    # valeur du jeu : les nuts gagnent le pot + la mise quand on paie, l'air ne gagne rien
    ev_oop, ev_ip = g.values()
    attendu = 0.5 * (1.0 + mise / (1 + mise))
    assert abs(ev_oop - attendu) < 0.01
    assert abs(ev_oop + ev_ip - 1.0) < 1e-6        # somme nulle autour du pot
    assert g.exploitability() < 0.5


def test_trop_de_bluffs_possibles_ne_change_pas_le_ratio():
    """Avec 3 fois plus d'air que de nuts, on ne bluffe que la part necessaire."""
    g = _jeu_polarise(1.0, nuts=1.0, air=3.0).solve(iterations=3000)
    racine = g.strategy(g.root)
    bluffs = 3.0 * racine[0, 1]                    # masse de bluffs
    assert abs(bluffs / 1.0 - 0.5) < 0.03          # s / (1 + s) = 0,5 pour une mise pot


def test_pas_assez_de_bluffs_le_bluff_catcher_se_couche():
    """Range de mise trop forte (10 nuts pour 1 air) : payer perd, IP se couche."""
    g = _jeu_polarise(1.0, nuts=10.0, air=1.0).solve(iterations=2000)
    assert g.strategy(g.node(0))[1, 0] > 0.97      # fold


def test_jeu_akq_exploitabilite_decroit():
    """Jeu A-K-Q (une carte chacun, sans doublon) : l'exploitabilite tend vers 0."""
    cmp = np.sign(np.subtract.outer(np.arange(3), np.arange(3))).astype(float)
    valid = 1.0 - np.eye(3)
    g = cfr.RiverGame(np.ones(3), np.ones(3), cmp, valid, pot=1.0, stack=1.0,
                      sizes_oop=(1.0,), sizes_ip=(1.0,), raise_oop=None, raise_ip=None)
    g.solve(iterations=20)
    debut = g.exploitability()
    g.solve(iterations=3000)
    fin = g.exploitability()
    assert fin < 0.3 and fin < debut
    # la Dame (pire main) ne paie jamais, l'As (meilleure main) ne se couche jamais
    face = g.strategy(g.node(0))                   # IP face a la mise : [call, fold]
    assert face[0, 0] < 0.02 and face[0, 2] > 0.98


@pytest.fixture(scope="module")
def jeu_reel():
    book = RangeBook()
    calc = rc.BoardCalc(RIVER)
    w_ip = rc.class_to_combo_weights(book.weights("RFI:BTN", "raise"))
    w_oop = rc.class_to_combo_weights(book.weights("VS_OPEN:BB:BTN", "call"))
    game, io, ii = cfr.from_cards(calc, w_oop, w_ip, pot=20.0, stack=90.0,
                                  sizes_oop=(0.33, 0.75), sizes_ip=(0.33, 0.75, 1.0))
    t = time.perf_counter()
    game.solve(iterations=400, seconds=4.0)
    return game, io, ii, time.perf_counter() - t


def test_ranges_reelles_convergence_et_budget(jeu_reel):
    game, io, ii, duree = jeu_reel
    assert len(io) > 100 and len(ii) > 100
    assert duree < 5.0
    assert game.exploitability() < 1.5             # % du pot
    ev_oop, ev_ip = game.values()
    assert abs(ev_oop + ev_ip - 20.0) < 1e-2


def test_ranges_reelles_strategies_coherentes(jeu_reel):
    game, io, ii, _ = jeu_reel
    game.values()
    face = game.node(len(game.root.children) - 1, 0)     # OOP checke, IP mise 33 %, OOP decide
    assert face.labels == ["raise", "call", "fold"]
    sig = game.strategy(face)
    S = rc.BoardCalc(RIVER).S[0][io]
    fort, faible = np.argmax(S), np.argmin(S)
    assert sig[2, fort] < 0.02                     # la meilleure main ne se couche pas
    assert sig[2, faible] > sig[2, fort]
    assert np.allclose(sig.sum(axis=0), 1.0, atol=1e-6)


def test_integration_solver():
    s = Solver()
    r = s.solve(Spot(hero=["Ah", "9d"], board=RIVER, pot_bb=30, facing_bet_bb=10,
                     position="BTN", cfr_seconds=2.0))
    assert r["method"] == "CFR river"
    assert r["exploitability_pct_pot"] is not None and r["exploitability_pct_pot"] < 3.0
    assert [a["label"].split()[0] for a in r["actions"]] == ["RAISE", "CALL", "FOLD"]
    assert abs(sum(a["freq"] for a in r["actions"]) - 1.0) < 0.01
    assert r["compute_ms"] < 5000
    sans = s.solve(Spot(hero=["Ah", "9d"], board=RIVER, pot_bb=30, facing_bet_bb=10,
                        position="BTN", use_cfr=False))
    assert sans["method"] == "heuristique"


def test_integration_hero_premier_a_parler():
    r = Solver().solve(Spot(hero=["Kd", "Kc"], board=RIVER, pot_bb=20, position="BTN",
                            cfr_seconds=2.0))
    assert r["method"] == "CFR river"
    assert r["primary"]["id"] == "raise"           # brelan max : on mise
    air = Solver().solve(Spot(hero=["Kd", "Kc"], board=RIVER, pot_bb=20, position="SB",
                              scenario="RFI", cfr_seconds=2.0))
    assert air["method"] == "CFR river" and air["spot"]["in_position"] is False


def test_repli_multiway():
    r = Solver().solve(Spot(hero=["Kd", "Kc"], board=RIVER, pot_bb=20, position="BTN", n_opp=2))
    assert r["method"] == "heuristique"
