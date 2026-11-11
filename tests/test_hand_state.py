"""Phase 4 : machine a etats de la main, sur des sequences de lectures synthetiques."""
from backend.hand_state import HandTracker

BB = 0.05
# sieges : 0 = hero ; ici le hero est au bouton, siege 1 = SB, siege 2 = BB, 3 = UTG...
POS_BTN = ["BTN", "SB", "BB", "UTG", "HJ", "CO"]


def obs(hero, board, bets, pot, positions=POS_BTN, stacks=None, opponents=5):
    return {"hero": hero, "board": board, "pot": pot, "bets": bets, "opponents": opponents,
            "stacks": stacks or [5.0] * 6,
            "seats": [{"seat": k, "position": p, "occupied": p is not None}
                      for k, p in enumerate(positions)]}


def blinds():
    return [None, 0.02, 0.05, None, None, None]


def test_detection_de_la_grosse_blinde():
    t = HandTracker()
    s = t.update(obs(["Ah", "Kd"], [], blinds(), 0.07))
    assert abs(s["bb"] - 0.05) < 1e-9
    assert s["scenario"] == "RFI" and s["facing_bet_bb"] == 0.0


def test_personne_n_a_ouvert_rfi():
    t = HandTracker()
    s = t.update(obs(["Ah", "Kd"], [], blinds(), 0.07))
    assert s["street"] == "preflop" and s["scenario"] == "RFI"
    assert s["hero_invested_bb"] == 0.0


def test_face_a_un_open():
    t = HandTracker()
    t.update(obs(["Ah", "Kd"], [], blinds(), 0.07))
    bets = [None, 0.02, 0.05, None, None, 0.125]            # CO ouvre a 2,5 BB
    s = t.update(obs(["Ah", "Kd"], [], bets, 0.195))
    assert s["scenario"] == "vs_open" and s["opener"] == "CO"
    assert s["facing_bet_bb"] == 2.5 and s["villain_position"] == "CO"


def test_open_lu_en_une_seule_image():
    """Mode revue : une seule capture, l'open est deja pose."""
    t = HandTracker()
    s = t.update(obs(["Ah", "Kd"], [], [None, 0.02, 0.05, None, None, 0.125], 0.195))
    assert s["scenario"] == "vs_open" and s["opener"] == "CO" and s["facing_bet_bb"] == 2.5


def test_hero_ouvre_puis_se_fait_3_better():
    t = HandTracker()
    t.update(obs(["Ah", "Kd"], [], blinds(), 0.07))
    t.update(obs(["Ah", "Kd"], [], [0.125, 0.02, 0.05, None, None, None], 0.195))
    s = t.update(obs(["Ah", "Kd"], [], [0.125, 0.02, 0.50, None, None, None], 0.645))
    assert s["scenario"] == "vs_3bet" and s["villain_position"] == "BB"
    assert s["facing_bet_bb"] == 10.0 and s["hero_invested_bb"] == 2.5


def test_open_puis_3bet_devant_le_hero():
    t = HandTracker()
    s = t.update(obs(["Ah", "Kd"], [], [None, 0.02, 0.05, 0.125, None, 0.45], 0.645))
    assert s["scenario"] == "vs_4bet"                       # deux relances : decision serree
    assert s["opener"] == "UTG" and s["villain_position"] == "CO"


def test_limp_n_est_pas_une_relance():
    t = HandTracker()
    s = t.update(obs(["Ah", "Kd"], [], [None, 0.02, 0.05, 0.05, None, None], 0.12))
    assert s["scenario"] == "RFI"
    assert [a["action"] for a in s["actions"]] == ["call"]


def test_postflop_mise_adverse_et_historique():
    t = HandTracker()
    t.update(obs(["Ah", "Kd"], [], blinds(), 0.07))
    t.update(obs(["Ah", "Kd"], [], [0.125, 0.02, 0.05, None, None, None], 0.195))
    t.update(obs(["Ah", "Kd"], [], [0.125, 0.02, 0.125, None, None, None], 0.27))
    flop = ["Kh", "7c", "2d"]
    s = t.update(obs(["Ah", "Kd"], flop, [None] * 6, 0.27, opponents=1))
    assert s["street"] == "flop" and s["scenario"] == "RFI" and s["facing_bet_bb"] == 0.0
    s = t.update(obs(["Ah", "Kd"], flop, [None, None, 0.135, None, None, None], 0.405))
    assert s["facing_bet_bb"] == 2.7 and s["villain_position"] == "BB"
    assert s["history"] == [{"street": "flop", "actor": "villain", "action": "bet", "size": 0.5}]
    # le hero paie, le turn arrive, l'adversaire remise
    turn = flop + ["3s"]
    t.update(obs(["Ah", "Kd"], flop, [0.135, None, 0.135, None, None, None], 0.54))
    s = t.update(obs(["Ah", "Kd"], turn, [None, None, 0.40, None, None, None], 0.94))
    acts = [(h["street"], h["actor"], h["action"]) for h in s["history"]]
    assert acts == [("flop", "villain", "bet"), ("flop", "hero", "call"),
                    ("turn", "villain", "bet")]
    assert abs(s["history"][-1]["size"] - 0.40 / 0.54) < 0.01
    assert s["pot_bb"] == 18.8


def test_call_du_hero_deduit_si_l_image_a_ete_manquee():
    t = HandTracker()
    t.bb = BB
    flop = ["Kh", "7c", "2d"]
    t.update(obs(["Ah", "Kd"], [], [0.125, 0.02, 0.125, None, None, None], 0.27))
    t.update(obs(["Ah", "Kd"], flop, [None, None, 0.135, None, None, None], 0.405))
    s = t.update(obs(["Ah", "Kd"], flop + ["3s"], [None] * 6, 0.54))
    assert [(h["actor"], h["action"]) for h in s["history"]] == [("villain", "bet"),
                                                                 ("hero", "call")]


def test_street_sans_mise_tout_le_monde_checke():
    t = HandTracker()
    t.bb = BB
    flop = ["Kh", "7c", "2d"]
    t.update(obs(["Ah", "Kd"], [], [0.125, 0.02, 0.125, None, None, None], 0.27))
    t.update(obs(["Ah", "Kd"], flop, [None] * 6, 0.27))
    s = t.update(obs(["Ah", "Kd"], flop + ["3s"], [None] * 6, 0.27))
    assert [(h["street"], h["actor"], h["action"]) for h in s["history"]] == [
        ("flop", "villain", "check"), ("flop", "hero", "check")]


def test_hero_mise_adversaire_relance():
    t = HandTracker()
    t.bb = BB
    flop = ["Kh", "7c", "2d"]
    t.update(obs(["Ah", "Kd"], [], [0.125, 0.02, 0.125, None, None, None], 0.27))
    t.update(obs(["Ah", "Kd"], flop, [0.10, None, None, None, None, None], 0.37))
    s = t.update(obs(["Ah", "Kd"], flop, [0.10, None, 0.35, None, None, None], 0.72))
    assert s["facing_bet_bb"] == 7.0 and s["hero_invested_bb"] == 2.0
    assert [(h["actor"], h["action"]) for h in s["history"]] == [("hero", "bet"),
                                                                 ("villain", "raise")]


def test_nouvelle_main():
    t = HandTracker()
    t.bb = BB
    t.update(obs(["Ah", "Kd"], [], [0.125, 0.02, 0.125, None, None, None], 0.27))
    t.update(obs(["Ah", "Kd"], ["Kh", "7c", "2d"], [None, None, 0.135, None, None, None], 0.405))
    s = t.update(obs(["9s", "8d"], [], blinds(), 0.07))
    assert s["hand_id"] == 2 and s["street"] == "preflop"
    assert s["history"] == [] and s["scenario"] == "RFI"
    # board qui repart de zero, memes cartes impossibles -> nouvelle main aussi
    t.update(obs(["9s", "8d"], ["Kh", "7c", "2d"], [None] * 6, 0.3))
    s = t.update(obs([], [], blinds(), 0.07))
    assert s["hand_id"] == 3


def test_lecture_incomplete_ignoree():
    t = HandTracker()
    t.update(obs(["Ah", "Kd"], [], blinds(), 0.07))
    s = t.update(obs(["Ah", "Kd"], ["Kh", None, "2d"], [None] * 6, 0.27))
    assert s["street"] == "preflop"


def test_tapis_effectif():
    t = HandTracker()
    s = t.update(obs(["Ah", "Kd"], [], blinds(), 0.07,
                     stacks=[5.0, 1.0, 2.5, None, None, None]))
    assert s["stack_bb"] == 51.0                            # borne par le plus gros tapis adverse (2,5 + 0,05)
    s = t.update(obs(["Ah", "Kd"], [], blinds(), 0.07, stacks=[1.0, 4.0, 2.5, None, None, None]))
    assert s["stack_bb"] == 20.0


def test_bb_non_deduite_si_la_bb_a_deja_paye_une_relance():
    t = HandTracker()
    s = t.update(obs(["Ah", "Kd"], [], [0.125, 0.02, 0.125, None, None, None], 0.27))
    assert t.bb is None and s == {}                         # on attend la valeur configuree
    s = t.update(obs(["Ah", "Kd"], [], [0.125, 0.02, 0.125, None, None, None], 0.27), bb=BB)
    assert s["hero_invested_bb"] == 2.5


def test_hero_a_deja_mise_on_attend_l_adversaire():
    t = HandTracker()
    t.bb = BB
    flop = ["Kh", "7c", "2d"]
    t.update(obs(["Ah", "Kd"], [], [0.125, 0.02, 0.125, None, None, None], 0.27))
    s = t.update(obs(["Ah", "Kd"], flop, [0.10, None, None, None, None, None], 0.37))
    assert s["waiting"] is True
    s = t.update(obs(["Ah", "Kd"], flop, [0.10, None, 0.35, None, None, None], 0.72))
    assert s["waiting"] is False                            # relance : a nous de parler
