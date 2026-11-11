"""Equites connues et parseur de ranges."""
import numpy as np
import pytest

from backend.gto_engine import equity as eq
from backend.gto_engine.ranges import (ALL_HANDS, RangeBook, build_chart, hand_class,
                                       parse_range)


@pytest.mark.parametrize("hero, vilain, attendu", [
    (["Ah", "Ad"], {"KK": 1}, 0.817),
    (["Ah", "Kh"], {"QQ": 1}, 0.460),
    (["Ah", "Kd"], {"QQ": 1}, 0.431),
    (["7h", "2d"], {"AA": 1}, 0.117),
])
def test_equites_connues(hero, vilain, attendu):
    e = eq.equity(hero, [], 1, vilain, iters=150_000, rng=np.random.default_rng(3))
    assert abs(e - attendu) < 0.008


def test_equite_main_aleatoire():
    e = eq.equity(["Ah", "Ad"], [], 1, None, iters=150_000, rng=np.random.default_rng(3))
    assert abs(e - 0.852) < 0.008


def test_169_classes_et_1326_combos():
    assert len(ALL_HANDS) == 169 and len(set(ALL_HANDS)) == 169
    assert sum(len(eq.combos_of(h)) for h in ALL_HANDS) == 1326


def test_parseur_notations():
    assert set(parse_range("TT-77")) == {"TT", "99", "88", "77"}
    assert set(parse_range("QQ+")) == {"QQ", "KK", "AA"}
    assert set(parse_range("A5s-A2s")) == {"A5s", "A4s", "A3s", "A2s"}
    assert set(parse_range("ATs+")) == {"ATs", "AJs", "AQs", "AKs"}
    assert set(parse_range("AK")) == {"AKs", "AKo"}
    assert parse_range("A5s:0.5, KK")["A5s"] == 0.5
    assert parse_range("22+, 22:0.25")["22"] == 0.25      # le dernier poids l'emporte


def test_chart_frequences_valides():
    ch = build_chart("QQ+, AKs:0.5", "TT+, AKs, AQs")
    assert ch["AA"] == [1.0, 0.0, 0.0]
    assert ch["AKs"] == [0.5, 0.5, 0.0]
    assert ch["TT"] == [0.0, 1.0, 0.0]
    assert ch["72o"] == [0.0, 0.0, 1.0]


def test_tous_les_charts_somment_a_un():
    for key, chart in RangeBook().charts.items():
        for h, f in chart.items():
            assert abs(sum(f) - 1.0) < 1e-6 and min(f) >= 0, (key, h, f)


def test_classe_de_main():
    assert hand_class("Ah", "Qc") == "AQo"
    assert hand_class("Qc", "Ah") == "AQo"
    assert hand_class("10s", "9s") == "T9s"
    assert hand_class("7d", "7h") == "77"
