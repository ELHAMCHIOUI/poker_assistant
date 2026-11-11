"""Ranges preflop 100BB (6-max et 8-max) au format matrice 13x13.

Notation des ranges (standard des solveurs / GTO Wizard) :
    "22+"          toutes les paires de 22 a AA
    "TT-77"        paires de TT a 77
    "A2s+"         A2s a AKs        "KTs+"  KTs, KJs, KQs
    "A5s-A2s"      A5s, A4s, A3s, A2s
    "AJo+"         AJo, AQo, AKo    "AK"    AKs et AKo
    "A5s:0.5"      poids (frequence) 50 %

Un chart = deux ranges :
    raise    : frequence de raise (open / 3-bet / 4-bet) par main
    continue : frequence TOTALE de continuation (raise + call)
    -> call = max(0, continue - raise), fold = 1 - raise - call

Les charts integres sont des approximations des sorties de solveur 100BB
(open 2.5BB, 3-bet 3x IP / 4x OOP, 4-bet ~2.3x). Ils sont surchargeables via
un fichier JSON (`RangeBook.load_json`) pour coller a vos propres sorties solver.
"""
import json

RANK_ORDER = "AKQJT98765432"          # ordre d'affichage de la matrice
_VAL = {r: 12 - i for i, r in enumerate(RANK_ORDER)}   # A=12 ... 2=0
_BY_VAL = {v: r for r, v in _VAL.items()}


def grid_hands():
    """Les 169 classes, ligne par ligne : paires en diagonale, suited en haut a droite."""
    rows = []
    for i, a in enumerate(RANK_ORDER):
        row = []
        for j, b in enumerate(RANK_ORDER):
            if i == j:
                row.append(a + b)
            elif i < j:
                row.append(a + b + "s")
            else:
                row.append(b + a + "o")
        rows.append(row)
    return rows


ALL_HANDS = [h for row in grid_hands() for h in row]


def hand_class(c1, c2):
    """('Ah', 'Qc') -> 'AQo' ; ('Ts', 'Ts')... -> 'TT'."""
    def norm(c):
        return ("T" + c[2:]) if c[:2] == "10" else c
    c1, c2 = norm(c1), norm(c2)
    r1, r2 = c1[0].upper(), c2[0].upper()
    if _VAL[r1] < _VAL[r2]:
        c1, c2, r1, r2 = c2, c1, r2, r1
    if r1 == r2:
        return r1 + r2
    return r1 + r2 + ("s" if c1[1].lower() == c2[1].lower() else "o")


# ---------------------------------------------------------------- parseur
def _expand(tok):
    tok = tok.strip()
    if not tok:
        return []
    if "-" in tok:
        a, b = [t.strip() for t in tok.split("-")]
        if a[0] == a[1]:                                   # TT-77
            hi, lo = sorted((_VAL[a[0]], _VAL[b[0]]), reverse=True)
            return [_BY_VAL[v] * 2 for v in range(lo, hi + 1)]
        suf = a[2:] if len(a) > 2 else ""                  # A5s-A2s
        hi, lo = sorted((_VAL[a[1]], _VAL[b[1]]), reverse=True)
        return [a[0] + _BY_VAL[v] + suf for v in range(lo, hi + 1)
                if v != _VAL[a[0]]] if suf else \
            [a[0] + _BY_VAL[v] + s for v in range(lo, hi + 1) for s in ("s", "o")]
    plus = tok.endswith("+")
    t = tok.rstrip("+")
    if len(t) == 2 and t[0] == t[1]:                       # 77 / 77+
        if not plus:
            return [t]
        return [_BY_VAL[v] * 2 for v in range(_VAL[t[0]], 13)]
    suffixes = [t[2:]] if len(t) == 3 else ["s", "o"]
    hi = _VAL[t[0]]
    los = range(_VAL[t[1]], hi) if plus else [_VAL[t[1]]]
    return [t[0] + _BY_VAL[v] + s for v in los for s in suffixes]


def parse_range(text):
    """'22+, A5s:0.5' -> {classe: poids}. Le dernier poids cite l'emporte."""
    out = {}
    for part in (text or "").replace(";", ",").split(","):
        part = part.strip()
        if not part:
            continue
        w = 1.0
        if ":" in part:
            part, ws = part.split(":")
            w = float(ws)
        for h in _expand(part):
            out[h] = w
    return out


def build_chart(raise_txt, continue_txt=""):
    """-> {classe: [raise, call, fold]} pour les 169 mains."""
    rz, ct = parse_range(raise_txt), parse_range(continue_txt)
    chart = {}
    for h in ALL_HANDS:
        r = min(1.0, rz.get(h, 0.0))
        c = max(0.0, min(1.0 - r, ct.get(h, 0.0) - r))
        chart[h] = [round(r, 3), round(c, 3), round(max(0.0, 1.0 - r - c), 3)]
    return chart


# ---------------------------------------------------------------- positions
POSITIONS = {
    6: ["UTG", "HJ", "CO", "BTN", "SB", "BB"],
    8: ["UTG", "UTG1", "LJ", "HJ", "CO", "BTN", "SB", "BB"],
}

# Chart RFI utilise par (format, position). En 6-max, l'UTG ouvre comme le LJ du 8-max.
RFI_KEY = {
    6: {"UTG": "LJ", "HJ": "HJ", "CO": "CO", "BTN": "BTN", "SB": "SB"},
    8: {"UTG": "UTG8", "UTG1": "UTG1", "LJ": "LJ", "HJ": "HJ", "CO": "CO",
        "BTN": "BTN", "SB": "SB"},
}


def opener_group(pos):
    return {"CO": "CO", "BTN": "BTN", "SB": "SB"}.get(pos, "EP")


# ---------------------------------------------------------------- charts integres
RFI = {
    "UTG8": ("66+, A9s+, A5s, A4s:0.5, KTs+, QTs+, JTs, T9s:0.5, AJo+, KQo:0.75, 55:0.5", ""),
    "UTG1": ("55+, A8s+, A5s-A3s, KTs+, K9s:0.5, QTs+, JTs, T9s, 98s:0.5, ATo+, KQo, "
             "KJo:0.5, 44:0.5", ""),
    "LJ": ("44+, A2s+, K9s+, Q9s+, J9s+, T9s, 98s, 87s:0.5, 76s:0.5, 65s:0.5, ATo+, KJo+, "
           "QJo:0.5, 33:0.5, 22:0.25", ""),
    "HJ": ("22+, A2s+, K7s+, K6s:0.5, Q9s+, Q8s:0.5, J9s+, T8s+, 98s, 87s, 76s, 65s, "
           "54s:0.5, A9o+, KTo+, QTo+, JTo:0.5", ""),
    "CO": ("22+, A2s+, K4s+, K3s:0.5, Q6s+, Q5s:0.5, J7s+, T7s+, 97s+, 86s+, 75s+, 64s+, "
           "54s, 43s:0.5, A7o+, A5o, A4o:0.5, K9o+, Q9o+, J9o+, T9o", ""),
    "BTN": ("22+, A2s+, K2s+, Q2s+, J4s+, J3s:0.5, T5s+, 95s+, 85s+, 74s+, 63s+, 53s+, 43s, "
            "32s:0.5, A2o+, K6o+, K5o:0.5, Q8o+, Q7o:0.5, J8o+, J7o:0.5, T8o+, 97o+, 87o, "
            "76o:0.5, 65o:0.25", ""),
    "SB": ("22+, A2s+, K2s+, Q3s+, J5s+, T6s+, 96s+, 85s+, 75s+, 64s+, 53s+, 43s, A2o+, "
           "K7o+, K5o:0.5, K6o:0.5, Q9o+, Q8o:0.5, J9o+, J8o:0.5, T9o, T8o:0.5, 98o:0.5, "
           "87o:0.25", ""),
}

VS_OPEN = {   # (heros, groupe de l'ouvreur) -> (3-bet, continuation totale)
    ("BB", "EP"): (
        "KK+, QQ:0.5, AKs, AKo:0.5, A5s:0.5, A4s:0.5, KJs:0.2",
        "22+, A2s+, K8s+, Q9s+, J9s+, T8s+, 97s+, 86s+, 75s+, 65s, 54s, AJo+, KQo, "
        "KJo:0.5, QJo:0.3"),
    ("BB", "CO"): (
        "QQ+, JJ:0.5, AKs, AQs:0.5, AKo, A5s-A3s:0.5, K9s:0.3, QTs:0.3, JTs:0.2, "
        "76s:0.25, 65s:0.25, AJo:0.3, KQo:0.3",
        "22+, A2s+, K5s+, Q7s+, J7s+, T7s+, 96s+, 85s+, 74s+, 64s+, 53s+, 43s:0.5, A8o+, "
        "A5o:0.5, KTo+, QTo+, JTo, T9o:0.5"),
    ("BB", "BTN"): (
        "QQ+, JJ:0.5, TT:0.3, AKs, AQs:0.5, A5s-A2s:0.5, K9s:0.3, K5s-K2s:0.3, Q9s:0.3, "
        "J9s:0.3, T8s:0.3, 76s:0.3, 65s:0.3, AKo, AQo:0.5, A9o:0.2, KJo:0.3, QJo:0.2",
        "22+, A2s+, K2s+, Q2s+, J4s+, T6s+, 96s+, 85s+, 74s+, 63s+, 53s+, 43s, A2o+, "
        "K5o+, Q8o+, J8o+, T8o+, 97o+, 87o, 76o, 65o:0.5"),
    ("BB", "SB"): (
        "TT+, 99:0.5, AJs+, A5s-A2s:0.5, KQs, K9s-K6s:0.4, Q9s:0.4, J9s:0.4, T9s:0.4, "
        "98s:0.3, 87s:0.3, AJo+, A9o:0.3, KQo:0.5, K9o:0.3, Q9o:0.3, J9o:0.3, T9o:0.3",
        "22+, A2s+, K2s+, Q2s+, J3s+, T5s+, 95s+, 84s+, 74s+, 63s+, 52s+, 42s+, 32s, "
        "A2o+, K4o+, Q6o+, J7o+, T7o+, 97o+, 86o+, 76o, 65o, 54o:0.5"),
    ("SB", "EP"): (
        "QQ+, JJ:0.5, AKs, AQs:0.6, AJs:0.3, KQs:0.5, A5s:0.5, AKo", ""),
    ("SB", "CO"): (
        "TT+, 99:0.5, 88:0.3, AJs+, ATs:0.6, A5s-A4s, KJs+, KTs:0.5, QJs:0.5, JTs:0.4, "
        "76s:0.2, AQo+, AJo:0.4, KQo:0.4", ""),
    ("SB", "BTN"): (
        "88+, 77:0.5, 66:0.4, ATs+, A9s:0.5, A5s-A2s, KTs+, K9s:0.5, QTs+, JTs, T9s:0.5, "
        "98s:0.3, 87s:0.3, ATo+, KJo+, QJo:0.3", ""),
    ("BTN", "EP"): (
        "QQ+, JJ:0.3, AKs, AQs:0.5, AKo:0.7, A5s:0.5, A4s:0.3, KQs:0.2",
        "22+, ATs+, KTs+, QTs+, JTs, T9s, 98s, 87s:0.5, AQo+, AJo:0.3, KQo:0.5"),
    ("BTN", "CO"): (
        "JJ+, TT:0.5, AQs+, AJs:0.5, A5s-A2s:0.5, KJs:0.3, K9s:0.4, QTs:0.3, J9s:0.3, "
        "T8s:0.3, 76s:0.3, AKo, AQo:0.6, KQo:0.3, A9o:0.2",
        "22+, A2s+, K9s+, Q9s+, J9s+, T8s+, 98s, 87s, 76s, 65s, AJo+, KQo, KJo:0.5"),
    ("IP", "EP"): (
        "QQ+, JJ:0.3, AKs, AQs:0.5, AKo:0.8, A5s:0.4, KQs:0.3",
        "22:0.3, 33:0.4, 44:0.5, 55+, AJs+, KQs, KJs:0.6, QJs:0.6, JTs:0.6, T9s:0.4, "
        "AQo:0.5, AKo"),
}

VS_3BET = {   # groupe de l'ouvreur (heros) -> (4-bet, continuation totale)
    "EP": ("KK+, QQ:0.4, AKs:0.6, AKo:0.6, A5s:0.4",
           "TT+, 99:0.6, AQs+, AJs:0.6, KQs, KJs:0.4, QJs:0.4, JTs:0.4, AKo"),
    "CO": ("QQ+, JJ:0.3, AKs, AKo:0.7, A5s-A4s:0.5, A9s:0.2, KQs:0.2",
           "77+, ATs+, A5s:0.5, KTs+, QTs+, JTs, T9s, 98s:0.5, AQo+, KQo:0.4"),
    "BTN": ("QQ+, JJ:0.4, AKs, AQs:0.4, AKo, A5s-A3s:0.5, K9s:0.2, A8o:0.15, KJo:0.15",
            "55+, A6s+, A5s-A2s:0.5, K9s+, Q9s+, J9s+, T8s+, 97s+, 87s, 76s, 65s, ATo+, "
            "KJo+, QJo:0.5"),
    "SB": ("QQ+, JJ:0.5, AKs, AQs:0.5, AKo, A5s-A2s:0.5, K8s:0.2, A7o:0.2, K9o:0.2",
           "44+, A2s+, K8s+, Q9s+, J9s+, T8s+, 97s+, 86s+, 76s, 65s, 54s, ATo+, KTo+, "
           "QTo+, JTo"),
}


class RangeBook:
    """Acces aux charts : RFI, face a un open, face a un 3-bet."""

    def __init__(self):
        self.charts = {}
        self.sources = {}
        for k, (r, c) in RFI.items():
            self._add(f"RFI:{k}", r, c)
        for (h, g), (r, c) in VS_OPEN.items():
            self._add(f"VS_OPEN:{h}:{g}", r, c)
        for g, (r, c) in VS_3BET.items():
            self._add(f"VS_3BET:{g}", r, c)

    def _add(self, key, raise_txt, cont_txt):
        self.sources[key] = {"raise": raise_txt, "continue": cont_txt}
        self.charts[key] = build_chart(raise_txt, cont_txt)

    # -- surcharge par fichier
    def load_json(self, path):
        """{"RFI:BTN": {"raise": "...", "continue": "..."}, ...}"""
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        for key, v in data.items():
            self._add(key, v.get("raise", ""), v.get("continue", ""))
        return len(data)

    def export_json(self, path):
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.sources, f, indent=2, ensure_ascii=False)

    # -- resolution d'un spot
    def resolve(self, table_size, hero, scenario, opener=None):
        """-> (cle, chart, libelle, note). `chart` vaut None si le spot n'existe pas."""
        size = 8 if int(table_size) >= 7 else 6
        order = POSITIONS[size]
        if hero not in order:
            hero = "BTN"
        if scenario == "RFI":
            if hero == "BB":
                # Personne n'ouvre avant la BB : le spot utile est BB face a l'open SB.
                return self.resolve(size, "BB", "vs_open", "SB")
            key = "RFI:" + RFI_KEY[size][hero]
            return key, self.charts[key], f"{hero} RFI (open 2.5BB) - {size}-max 100BB", ""
        if scenario == "vs_open":
            opener = opener if opener in order else "CO"
            if order.index(opener) >= order.index(hero):
                note = f"{opener} parle apres {hero} : ouvreur force a la position precedente"
                opener = order[max(0, order.index(hero) - 1)]
            else:
                note = ""
            g = opener_group(opener)
            if hero == "BB":
                key = f"VS_OPEN:BB:{g}"
            elif hero == "SB":
                key = f"VS_OPEN:SB:{'EP' if g == 'SB' else g}"
            elif hero == "BTN":
                key = f"VS_OPEN:BTN:{'CO' if g == 'CO' else 'EP'}"
            else:
                key = "VS_OPEN:IP:EP"
            return key, self.charts[key], f"{hero} vs open {opener} (3-bet / call)", note
        if scenario == "vs_3bet":
            g = opener_group(hero)
            key = f"VS_3BET:{g}"
            return key, self.charts[key], f"{hero} open, face a un 3-bet (4-bet / call)", ""
        return None, None, "Spot inconnu", f"scenario {scenario!r}"

    def weights(self, key, part="continue"):
        """Range d'un joueur derivee d'un chart : 'raise', 'call' ou 'continue'."""
        chart = self.charts.get(key)
        if not chart:
            return None
        idx = {"raise": [0], "call": [1], "continue": [0, 1]}[part]
        w = {h: sum(f[i] for i in idx) for h, f in chart.items()}
        return {h: v for h, v in w.items() if v > 0}
