"""Evaluateur 7 cartes : compare a une reference independante."""
import itertools

import numpy as np
import pytest

from backend.gto_engine import equity as eq


def _score5(cards):
    """Reference lente et independante : (categorie, departages) d'une main de 5 cartes."""
    ranks = sorted((c // 4 for c in cards), reverse=True)
    flush = len({c % 4 for c in cards}) == 1
    uniq = sorted(set(ranks), reverse=True)
    straight_hi = None
    if len(uniq) == 5:
        if uniq[0] - uniq[4] == 4:
            straight_hi = uniq[0]
        elif uniq == [12, 3, 2, 1, 0]:
            straight_hi = 3
    groups = sorted(((ranks.count(r), r) for r in uniq), reverse=True)
    shape = [g[0] for g in groups]
    tie = [g[1] for g in groups]
    if straight_hi is not None and flush:
        return (8, [straight_hi])
    if shape == [4, 1]:
        return (7, tie)
    if shape == [3, 2]:
        return (6, tie)
    if flush:
        return (5, ranks)
    if straight_hi is not None:
        return (4, [straight_hi])
    if shape == [3, 1, 1]:
        return (3, tie)
    if shape == [2, 2, 1]:
        return (2, tie)
    if shape == [2, 1, 1, 1]:
        return (1, tie)
    return (0, ranks)


def _best7(cards):
    return max(_score5(c) for c in itertools.combinations(cards, 5))


def _mains_aleatoires(n, seed):
    rng = np.random.default_rng(seed)
    return np.argsort(rng.random((n, 52)), axis=1)[:, :7]


def test_ordre_identique_a_la_reference_lente():
    """Sur des paires de mains, notre evaluateur classe comme la reference."""
    hands = _mains_aleatoires(4000, 7)
    ours = eq.evaluate(hands)
    ref = [_best7([int(c) for c in h]) for h in hands]
    for i in range(0, len(hands) - 1, 2):
        a, b = ref[i], ref[i + 1]
        attendu = (a > b) - (a < b)
        obtenu = int(ours[i] > ours[i + 1]) - int(ours[i] < ours[i + 1])
        assert attendu == obtenu, (hands[i], hands[i + 1], a, b)
    for i, h in enumerate(hands):
        assert eq.category(ours[i]) == ref[i][0], h


def test_100000_mains_contre_treys():
    """100 000 mains de 7 cartes : meme classement que la bibliotheque treys."""
    treys = pytest.importorskip("treys")
    ev = treys.Evaluator()
    hands = _mains_aleatoires(100_000, 11)
    ours = eq.evaluate(hands)
    conv = [treys.Card.new(eq.int_to_card(c)) for c in range(52)]
    theirs = np.array([ev.evaluate([conv[c] for c in h[:2]], [conv[c] for c in h[2:]])
                       for h in hands])
    # treys : plus petit = meilleur. On compare les ordres par paires adjacentes
    # et l'egalite des classes d'equivalence (ex aequo).
    a, b = ours[:-1], ours[1:]
    ta, tb = theirs[:-1], theirs[1:]
    assert np.array_equal(np.sign(a - b), np.sign(tb - ta))
    # deux mains ex aequo pour l'un le sont pour l'autre, sur tout l'echantillon
    assert len(np.unique(ours)) == len(np.unique(theirs))


@pytest.mark.parametrize("cartes, categorie", [
    (["Ah", "Kh", "Qh", "Jh", "Th", "2c", "3d"], 8),
    (["Ah", "2h", "3h", "4h", "5h", "Kc", "Kd"], 8),      # quinte flush a la roue
    (["9c", "9d", "9h", "9s", "Kc", "Kd", "Kh"], 7),
    (["9c", "9d", "9h", "Ks", "Kc", "2d", "2h"], 6),
    (["Ac", "2d", "3h", "4s", "5c", "Kd", "Kh"], 4),      # roue
    (["Ac", "Ad", "Kh", "Ks", "Qc", "Qd", "2h"], 2),      # trois paires -> deux paires
])
def test_categories(cartes, categorie):
    sc = eq.evaluate(np.array([[eq.card_to_int(c) for c in cartes]]))[0]
    assert eq.category(sc) == categorie


def test_trois_paires_garde_le_meilleur_kicker():
    """AA KK QQ + 2 : le kicker est la Dame, pas le 2."""
    a = eq.evaluate(np.array([[eq.card_to_int(c) for c in
                               ["Ac", "Ad", "Kh", "Ks", "Qc", "Qd", "2h"]]]))[0]
    b = eq.evaluate(np.array([[eq.card_to_int(c) for c in
                               ["Ac", "Ad", "Kh", "Ks", "Jc", "9d", "2h"]]]))[0]
    assert a > b
