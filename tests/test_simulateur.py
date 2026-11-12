"""Phase 5 : simulateur de parties et agents."""
import numpy as np
import pytest

from backend.sim import agents as A
from backend.sim import engine as G


class Script:
    """Agent qui joue une liste d'actions fixee, puis checke / paie."""

    def __init__(self, *acts):
        self.acts = list(acts)
        self.views = []

    def act(self, v):
        self.views.append(v)
        return self.acts.pop(0) if self.acts else ("call",)


HANDS = [["Ah", "Ad"], ["Kc", "Kd"]]
BOARD = ["2c", "7d", "9h", "Js", "3s"]


def test_donne_reproductible_et_sans_doublon():
    a, b, board = G.deal(42)
    assert (a, b, board) == G.deal(42)
    assert len(set(a + b + board)) == 9


def test_bouton_se_couche_perd_la_petite_blinde():
    g = G.play_hand([Script(("fold",)), Script()], HANDS, BOARD, button=0)
    assert g == -0.5
    g = G.play_hand([Script(), Script(("fold",))], HANDS, BOARD, button=1)
    assert g == 0.5


def test_limp_check_jusqu_au_showdown():
    a, b = Script(), Script()
    g = G.play_hand([a, b], HANDS, BOARD, button=0)
    assert g == 1.0                                   # les As gagnent la grosse blinde
    # preflop : le bouton parle d'abord, la BB garde son option ; postflop : la BB d'abord
    assert [v.street for v in a.views] == ["preflop", "flop", "turn", "river"]
    assert [v.street for v in b.views] == ["preflop", "flop", "turn", "river"]
    assert a.views[0].to_call == 0.5 and b.views[0].to_call == 0.0
    assert b.views[1].position == "BB" and b.views[1].street_actions == []
    assert a.views[1].street_actions == [("villain", "check", 0.0)]


def test_relance_payee_puis_mise_postflop():
    a = Script(("raise", 2.5), ("raise", 4.0))        # ouvre, puis mise 4 au flop
    b = Script(("call",), ("call",), ("call",))       # paie, checke, paie
    g = G.play_hand([a, b], HANDS, BOARD, button=0)
    assert g == 6.5                                   # 2,5 + 4 gagnes au showdown
    flop_b = b.views[2]                               # la BB face a la mise
    assert flop_b.to_call == 4.0 and flop_b.pot == 9.0
    assert flop_b.preflop_raises == [("lui", 2.5)]
    assert flop_b.history[-1] == {"street": "flop", "actor": "villain", "action": "bet",
                                  "size": pytest.approx(0.8)}


def test_tapis_paye_va_au_showdown_sans_autre_decision():
    a, b = Script(("raise", 100.0)), Script(("call",))
    g = G.play_hand([a, b], HANDS, BOARD, button=0)
    assert g == 100.0
    assert len(a.views) == 1 and len(b.views) == 1


def test_actions_illegales_corrigees():
    # relance sous le minimum -> minimum ; au-dessus du tapis -> tapis ; fold gratuit -> check
    a = Script(("raise", 1.2))
    b = Script(("raise", 500.0))
    g = G.play_hand([a, b], HANDS, BOARD, button=0)
    assert b.views[0].opp_bet == 2.0                  # relance minimale : 1 BB de plus
    assert g == 100.0
    c = Script(("call",), ("fold",))                  # la BB "se couche" sans mise a payer
    g = G.play_hand([Script(), c], HANDS, BOARD, button=0)
    assert g == 1.0                                   # traite comme un check : showdown


def test_somme_nulle():
    """Ce que gagne l'un, l'autre le perd, quels que soient les agents."""
    for seed in range(25):
        h0, h1, board = G.deal(seed)
        a, b = A.RandomAgent(seed), A.TightAggressive()
        g01 = G.play_hand([a, b], [h0, h1], board, button=seed % 2)
        a2, b2 = A.RandomAgent(seed), A.TightAggressive()
        g10 = G.play_hand([b2, a2], [h1, h0], board, button=1 - seed % 2)
        assert g01 == pytest.approx(-g10)
        assert abs(g01) <= 100.0


def test_donnes_dupliquees_annulent_la_chance():
    """Deux agents identiques et deterministes : resultat exactement nul."""
    g = G.duplicate_match(A.CallingStation(), A.CallingStation(), range(20))
    assert np.allclose(g, 0.0)
    g = G.duplicate_match(A.TightAggressive(), A.TightAggressive(), range(20))
    assert np.allclose(g, 0.0)


def test_resume_statistique():
    s = G.summary([1.0, -1.0, 1.0, -1.0])
    assert s["n"] == 4 and s["bb100"] == 0.0
    assert s["ic95"] == pytest.approx(1.96 * np.std([1, -1, 1, -1], ddof=1) / 2 * 100, abs=0.1)


def test_ligne_preflop_vue_par_un_moteur():
    f = A._EngineAgent.line
    v = lambda pos, raises: type("V", (), {"position": pos, "preflop_raises": raises})  # noqa: E731
    assert f(v("BTN", [])) == ("RFI", None)
    assert f(v("BB", [("lui", 2.5)])) == ("vs_open", "BTN")
    assert f(v("BTN", [("moi", 2.5), ("lui", 9.0)])) == ("vs_3bet", None)
    assert f(v("BB", [("lui", 2.5), ("moi", 9.0), ("lui", 22.0)])) == ("vs_4bet", "BTN")
    assert f(v("BTN", [("moi", 2.5)])) == ("RFI", None)


@pytest.mark.lent
def test_le_moteur_bat_les_adversaires_faibles():
    """Sur 150 donnes dupliquees, le moteur gagne nettement contre l'aleatoire et la calling station."""
    for opp in ("aleatoire", "calling-station"):
        g = G.duplicate_match(A.make("actuel", seed=1), A.make(opp, seed=2), range(1000, 1150))
        s = G.summary(g)
        assert s["bb100"] > 0, (opp, s)


def test_agents_moteurs_jouent_une_main_complete():
    for name in ("actuel", "origine"):
        g = G.duplicate_match(A.make(name, seed=1), A.CallingStation(), range(3))
        assert len(g) == 3 and all(abs(x) <= 100 for x in g)


def test_reproductible():
    g1 = G.duplicate_match(A.make("actuel", seed=1), A.make("aleatoire", seed=2), range(5))
    g2 = G.duplicate_match(A.make("actuel", seed=1), A.make("aleatoire", seed=2), range(5))
    assert g1 == g2
