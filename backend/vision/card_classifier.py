"""Petit classifieur de cartes : 13 rangs et 4 enseignes, sans OCR.

Entree : le glyphe binaire isole par la vision (rang : 24 x 32 ; enseigne :
24 x 24), aplati. Modele : perceptron a une couche cachee, entraine en NumPy
(aucune dependance lourde). Les poids vivent dans `models/cards.npz`, produit
par `python tools/train_cards.py` a partir des captures annotees.

Pourquoi : Tesseract coute ~400 ms par carte (un processus par essai) et les
regles geometriques des enseignes cassent des que le skin change. Le
classifieur repond en moins d'une milliseconde et se re-entraine sur de
nouvelles captures.
"""
import os

import cv2
import numpy as np

RANKS = ["2", "3", "4", "5", "6", "7", "8", "9", "10", "J", "Q", "K", "A"]
SUITS = ["c", "d", "h", "s"]
RANK_SIZE = (24, 32)                 # largeur, hauteur
SUIT_SIZE = (24, 24)
MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models", "cards.npz")


def prep(glyph_bin, size):
    """Glyphe binaire (encre > 0) -> vecteur float32 dans [0, 1], taille fixe."""
    im = cv2.resize(glyph_bin.astype(np.uint8), size, interpolation=cv2.INTER_AREA)
    v = im.astype(np.float32)
    m = float(v.max())
    return (v / m if m > 0 else v).reshape(-1)


def tight(mask):
    """Recadre un masque binaire sur son encre."""
    ys, xs = np.nonzero(mask)
    if ys.size == 0:
        return mask
    return mask[ys.min():ys.max() + 1, xs.min():xs.max() + 1]


# ---------------------------------------------------------------- augmentation
def augment(img, rng, size):
    """Variante realiste d'un glyphe (h, w) dans [0, 1] : echelle de capture,
    decalage du recadrage, epaisseur du trait, bruit de seuillage."""
    w, h = size
    im = (img.reshape(h, w) * 255).astype(np.uint8)
    # perte de resolution : la fenetre du client peut etre deux fois plus petite
    if rng.random() < 0.7:
        f = rng.uniform(0.35, 0.9)
        small = cv2.resize(im, (max(4, int(w * f)), max(4, int(h * f))),
                           interpolation=cv2.INTER_AREA)
        im = cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)
    # recadrage imparfait : marge ou rognage de quelques pixels
    pad = rng.integers(0, 4, size=4)
    im = cv2.copyMakeBorder(im, int(pad[0]), int(pad[1]), int(pad[2]), int(pad[3]),
                            cv2.BORDER_CONSTANT, value=0)
    if rng.random() < 0.3:
        c = rng.integers(0, 3, size=4)
        im = im[c[0]:im.shape[0] - c[1] or None, c[2]:im.shape[1] - c[3] or None]
    # epaisseur du trait
    r = rng.random()
    k = np.ones((2, 2), np.uint8)
    if r < 0.2:
        im = cv2.erode(im, k)
    elif r < 0.4:
        im = cv2.dilate(im, k)
    # legere rotation (cartes du hero inclinees)
    if rng.random() < 0.5:
        hh, ww = im.shape
        M = cv2.getRotationMatrix2D((ww / 2, hh / 2), rng.uniform(-8, 8), 1.0)
        im = cv2.warpAffine(im, M, (ww, hh))
    im = cv2.resize(im, (w, h), interpolation=cv2.INTER_AREA)
    if rng.random() < 0.5:
        im = (im > rng.integers(90, 160)).astype(np.uint8) * 255
    v = im.astype(np.float32) / 255.0
    return np.clip(v + rng.normal(0, 0.04, v.shape), 0, 1).reshape(-1).astype(np.float32)


# ---------------------------------------------------------------- modele
class MLP:
    def __init__(self, w1, b1, w2, b2):
        self.w1, self.b1, self.w2, self.b2 = w1, b1, w2, b2

    @classmethod
    def init(cls, n_in, n_hidden, n_out, rng):
        return cls((rng.normal(0, np.sqrt(2.0 / n_in), (n_in, n_hidden))).astype(np.float32),
                   np.zeros(n_hidden, np.float32),
                   (rng.normal(0, np.sqrt(2.0 / n_hidden), (n_hidden, n_out))).astype(np.float32),
                   np.zeros(n_out, np.float32))

    def forward(self, x):
        h = np.maximum(x @ self.w1 + self.b1, 0.0)
        z = h @ self.w2 + self.b2
        z = z - z.max(axis=-1, keepdims=True)
        p = np.exp(z)
        return h, p / p.sum(axis=-1, keepdims=True)

    def proba(self, x):
        return self.forward(np.atleast_2d(x))[1]

    def fit(self, make_batch, steps=1500, lr=2e-3, weight_decay=1e-4):
        """Adam sur l'entropie croisee ; make_batch() -> (x, y) deja augmentes."""
        params = [self.w1, self.b1, self.w2, self.b2]
        m = [np.zeros_like(p) for p in params]
        v = [np.zeros_like(p) for p in params]
        for t in range(1, steps + 1):
            x, y = make_batch()
            h, p = self.forward(x)
            g = p.copy()
            g[np.arange(len(y)), y] -= 1.0
            g /= len(y)
            gw2, gb2 = h.T @ g, g.sum(0)
            gh = (g @ self.w2.T) * (h > 0)
            gw1, gb1 = x.T @ gh, gh.sum(0)
            grads = [gw1 + weight_decay * self.w1, gb1, gw2 + weight_decay * self.w2, gb2]
            for i, (p_, g_) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * g_
                v[i] = 0.999 * v[i] + 0.001 * g_ * g_
                p_ -= lr * (m[i] / (1 - 0.9 ** t)) / (np.sqrt(v[i] / (1 - 0.999 ** t)) + 1e-8)
        return self


def train(x, y, n_out, size, seed=0, steps=1500, hidden=96, batch=128):
    """Entraine un MLP sur (x, y) avec augmentation a la volee et classes equilibrees."""
    rng = np.random.default_rng(seed)
    by_class = [np.nonzero(y == c)[0] for c in range(n_out)]
    present = [c for c in range(n_out) if len(by_class[c])]

    def make_batch():
        cls = rng.choice(present, size=batch)
        idx = np.array([rng.choice(by_class[c]) for c in cls])
        xb = np.stack([augment(x[i], rng, size) if rng.random() < 0.9 else x[i] for i in idx])
        return xb.astype(np.float32), cls

    return MLP.init(x.shape[1], hidden, n_out, rng).fit(make_batch, steps=steps)


# ---------------------------------------------------------------- persistance et prediction
def save(rank_model, suit_model, path=MODEL_PATH, meta=None):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez_compressed(path, rw1=rank_model.w1, rb1=rank_model.b1, rw2=rank_model.w2,
                        rb2=rank_model.b2, sw1=suit_model.w1, sb1=suit_model.b1,
                        sw2=suit_model.w2, sb2=suit_model.b2, meta=np.array(str(meta or "")))


class CardClassifier:
    def __init__(self, path=MODEL_PATH):
        d = np.load(path, allow_pickle=False)
        self.rank = MLP(d["rw1"], d["rb1"], d["rw2"], d["rb2"])
        self.suit = MLP(d["sw1"], d["sb1"], d["sw2"], d["sb2"])
        self.meta = str(d["meta"])

    def predict_rank(self, glyph_bin):
        """-> (rang, confiance)."""
        p = self.rank.proba(prep(glyph_bin, RANK_SIZE))[0]
        k = int(np.argmax(p))
        return RANKS[k], float(p[k])

    def predict_suit(self, blob_bin, red):
        """-> (enseigne, confiance). La couleur du symbole limite le choix a deux enseignes."""
        p = self.suit.proba(prep(blob_bin, SUIT_SIZE))[0]
        allowed = [1, 2] if red else [0, 3]           # d, h / c, s
        q = p[allowed] / max(1e-9, float(p[allowed].sum()))
        k = int(np.argmax(q))
        return SUITS[allowed[k]], float(q[k])


def load(path=MODEL_PATH):
    """Classifieur, ou None si le modele n'a pas encore ete entraine."""
    try:
        return CardClassifier(path)
    except (OSError, KeyError, ValueError):
        return None
