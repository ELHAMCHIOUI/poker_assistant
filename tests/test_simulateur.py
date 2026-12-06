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


# ---------------------------------------------------------------- profils types
class Spy:
    """Enregistre la premiere decision preflop d'un agent (sans changer son jeu)."""

    def __init__(self, agent):
        self.agent, self.first = agent, None

    def act(self, v):
        a = self.agent.act(v)
        if self.first is None and v.street == "preflop":
            self.first = (v.position, bool(v.preflop_raises), a[0], a[1] if len(a) > 1 else None,
                          v.max_raise_to)
        return a


def _profil_preflop(name, n=600):
    """Part des mains jouees (VPIP) et des relances quand personne n'a relance, au bouton."""
    vpip = raised = 0
    for seed in range(n):
        h0, h1, board = G.deal(seed)
        spy = Spy(A.make(name, seed=seed))
        G.play_hand([spy, A.CallingStation()], [h0, h1], board, button=0)
        pos, faced, act, to, max_to = spy.first
        vpip += act != "fold"
        raised += act == "raise"
    return vpip / n, raised / n


def test_classement_preflop_coherent():
    assert A.hand_percentile(["Ah", "Ad"]) < 0.01
    assert A.hand_percentile(["7c", "2d"]) > 0.95
    assert A.hand_percentile(["Ks", "Qs"]) < A.hand_percentile(["Kd", "Qc"])


@pytest.mark.parametrize("name, cible", [("rock", 0.08), ("tag", 0.20), ("lag", 0.33),
                                         ("station-large", 0.50)])
def test_profils_jouent_la_bonne_part_des_mains(name, cible):
    vpip, _ = _profil_preflop(name)
    assert vpip == pytest.approx(cible, abs=0.04)


def test_maniac_relance_85_pour_cent():
    vpip, raised = _profil_preflop("maniac")
    assert vpip == 1.0
    assert raised == pytest.approx(0.85, abs=0.05)


def test_station_large_ne_relance_presque_jamais():
    _, raised = _profil_preflop("station-large")
    assert raised < 0.10


def test_shover_fait_tapis_a_chaque_main():
    for seed in range(20):
        h0, h1, board = G.deal(seed)
        spy = Spy(A.make("shover", seed=seed))
        G.play_hand([spy, A.CallingStation()], [h0, h1], board, button=0)
        assert spy.first[2] == "raise" and spy.first[3] == spy.first[4]


@pytest.mark.parametrize("name", ["rock", "tag", "lag", "station-large", "maniac", "shover"])
def test_profils_jouent_des_mains_legales(name):
    """Contre l'aleatoire et contre eux-memes : somme nulle, gains bornes, aucune erreur."""
    for opp in (A.RandomAgent(3), A.make(name, seed=4)):
        g = G.duplicate_match(A.make(name, seed=1), opp, range(30))
        assert len(g) == 30 and all(abs(x) <= 100 for x in g)


# ---------------------------------------------------------------- lecture des adversaires
from backend.sim.adaptive import OpponentReader  # noqa: E402


def test_fin_de_main_transmise_aux_agents():
    class Obs(Script):
        def end_hand(self, info):
            self.info = info
    a, b = Obs(("raise", 2.5)), Obs(("call",))
    G.play_hand([a, b], HANDS, BOARD, button=0)
    assert a.info["position"] == "BTN" and b.info["position"] == "BB"
    assert a.info["events"][0] == ("preflop", "moi", "raise", 2.5)
    assert b.info["events"][0] == ("preflop", "lui", "raise", 2.5)
    assert a.info["opp_cards"] == HANDS[1]                 # abattage : cartes visibles
    c, d = Obs(("fold",)), Obs()
    G.play_hand([c, d], HANDS, BOARD, button=0)
    assert d.info["opp_cards"] is None                     # main finie sans abattage


def test_lecteur_inconnu_au_debut():
    assert OpponentReader().profile() == ("inconnu", 0.0)


@pytest.mark.parametrize("opp, profil", [("rock", "rock"), ("tag", "tag"), ("station-large", "station"),
                                         ("calling-station", "station"), ("maniac", "maniac"),
                                         ("shover", "shover")])
def test_lecteur_reconnait_les_profils(opp, profil):
    ag = A.make("adapte", seed=1)
    G.duplicate_match(ag, A.make(opp, seed=2), range(40))
    assert ag.reader.profile()[0] == profil


def test_adapte_paie_le_shover_plus_large():
    """Le moteur fixe se couche presque toujours face au shover ; l'adapte paie sa range reelle."""
    fixe = G.summary(G.duplicate_match(A.make("actuel", seed=1), A.make("shover", seed=2), range(60)))
    adapte = G.summary(G.duplicate_match(A.make("adapte", seed=1), A.make("shover", seed=2), range(60)))
    assert adapte["bb100"] > fixe["bb100"] + 50
