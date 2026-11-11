"""Capture d'ecran rapide (mss) : ecran complet, region ou fenetre ciblee.

- `mss` n'est pas thread-safe : chaque thread obtient sa propre instance.
- La conversion BGRA -> BGR est une simple vue NumPy (pas de cvtColor).
- `FrameDiff` compare des vignettes en niveaux de gris (MSE) pour savoir si la
  table a bouge et s'il faut relancer l'analyse OpenCV/OCR.
"""
import ctypes
import ctypes.wintypes
import sys
import threading

import cv2
import numpy as np

try:
    import mss
except ImportError:                      # le mode "image" reste utilisable sans mss
    mss = None

IS_WIN = sys.platform == "win32"

if IS_WIN:
    # Sans DPI awareness, Windows renvoie des coordonnees de fenetre "logiques"
    # qui ne correspondent pas aux pixels captures par mss sur un ecran a 125-150 %.
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
    except Exception:
        try:
            ctypes.windll.user32.SetProcessDPIAware()
        except Exception:
            pass


def imread(path):
    """cv2.imread qui accepte les chemins accentues sous Windows ("Capture d'ecran").

    cv2.imread passe par l'API C en ANSI et echoue silencieusement (None) sur
    un chemin non ASCII ; np.fromfile + imdecode n'a pas ce probleme.
    """
    try:
        data = np.fromfile(path, dtype=np.uint8)
    except (OSError, ValueError):
        return None
    return cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None


# ---------------------------------------------------------------- fenetres (Windows)
if IS_WIN:
    _u32 = ctypes.windll.user32
    _gdi = ctypes.windll.gdi32
    _HWND = ctypes.wintypes.HWND
    # Prototypes explicites : sans eux, ctypes tronque les HWND 64 bits en int 32 bits.
    _ENUMPROC = ctypes.WINFUNCTYPE(ctypes.wintypes.BOOL, _HWND, ctypes.wintypes.LPARAM)
    _u32.EnumWindows.argtypes = [_ENUMPROC, ctypes.wintypes.LPARAM]
    for _fn in ("IsWindowVisible", "IsIconic", "IsWindow"):
        getattr(_u32, _fn).argtypes = [_HWND]
    _u32.InternalGetWindowText.argtypes = [_HWND, ctypes.wintypes.LPWSTR, ctypes.c_int]
    _u32.GetWindowRect.argtypes = [_HWND, ctypes.POINTER(ctypes.wintypes.RECT)]
    _u32.GetClientRect.argtypes = [_HWND, ctypes.POINTER(ctypes.wintypes.RECT)]
    _u32.ClientToScreen.argtypes = [_HWND, ctypes.POINTER(ctypes.wintypes.POINT)]
    _u32.GetWindowDC.argtypes = [_HWND]
    _u32.GetWindowDC.restype = ctypes.wintypes.HDC
    _u32.ReleaseDC.argtypes = [_HWND, ctypes.wintypes.HDC]
    _u32.PrintWindow.argtypes = [_HWND, ctypes.wintypes.HDC, ctypes.wintypes.UINT]
    _gdi.CreateCompatibleDC.argtypes = [ctypes.wintypes.HDC]
    _gdi.CreateCompatibleDC.restype = ctypes.wintypes.HDC
    _gdi.CreateCompatibleBitmap.argtypes = [ctypes.wintypes.HDC, ctypes.c_int, ctypes.c_int]
    _gdi.CreateCompatibleBitmap.restype = ctypes.wintypes.HBITMAP
    _gdi.SelectObject.argtypes = [ctypes.wintypes.HDC, ctypes.wintypes.HGDIOBJ]
    _gdi.SelectObject.restype = ctypes.wintypes.HGDIOBJ
    _gdi.GetDIBits.argtypes = [ctypes.wintypes.HDC, ctypes.wintypes.HBITMAP, ctypes.wintypes.UINT,
                               ctypes.wintypes.UINT, ctypes.c_void_p, ctypes.c_void_p,
                               ctypes.wintypes.UINT]
    _gdi.DeleteObject.argtypes = [ctypes.wintypes.HGDIOBJ]
    _gdi.DeleteDC.argtypes = [ctypes.wintypes.HDC]


def _title(hwnd):
    # InternalGetWindowText lit le titre sans envoyer de message a la fenetre :
    # GetWindowTextW/GetWindowTextLengthW, eux, attendent une fenetre figee
    # ("ne repond pas") et bloquaient toute l'enumeration pendant des minutes.
    buf = ctypes.create_unicode_buffer(512)
    _u32.InternalGetWindowText(hwnd, buf, 512)
    return buf.value


def list_windows():
    """[(hwnd, titre)] des fenetres visibles avec un titre (reduites comprises)."""
    if not IS_WIN:
        return []
    out = []

    def cb(hwnd, _):
        if _u32.IsWindowVisible(hwnd):
            t = _title(hwnd)
            if t and t != "Program Manager":
                out.append((int(hwnd), t))
        return True

    _u32.EnumWindows(_ENUMPROC(cb), 0)
    return out


def is_minimized(hwnd):
    return bool(IS_WIN and _u32.IsIconic(hwnd))


def window_rect(hwnd):
    """Rectangle ecran reel (sans l'ombre DWM) d'une fenetre : dict mss ou None."""
    if not IS_WIN or not _u32.IsWindow(hwnd) or _u32.IsIconic(hwnd):
        return None
    rect = ctypes.wintypes.RECT()
    try:
        ok = ctypes.windll.dwmapi.DwmGetWindowAttribute(
            _HWND(hwnd), 9, ctypes.byref(rect), ctypes.sizeof(rect)) == 0
    except Exception:
        ok = False
    if not ok and not _u32.GetWindowRect(hwnd, ctypes.byref(rect)):
        return None
    w, h = rect.right - rect.left, rect.bottom - rect.top
    if w < 50 or h < 50:
        return None
    return {"left": rect.left, "top": rect.top, "width": w, "height": h}


def find_window(title_part):
    """Fenetre dont le titre contient `title_part` (insensible a la casse).

    Priorite au titre exact, puis au titre le plus court qui le contient : avec
    "Betclic", on prefere "Betclic Poker" a un onglet de navigateur qui cite Betclic.
    """
    if not title_part:
        return None
    t = title_part.lower().strip()
    hits = [(h, ti) for h, ti in list_windows() if t in ti.lower()]
    if not hits:
        return None
    hits.sort(key=lambda x: (x[1].lower() != t, len(x[1])))
    return hits[0]


def print_window(hwnd):
    """Contenu d'une fenetre via PrintWindow (PW_RENDERFULLCONTENT).

    Fonctionne meme si la fenetre est recouverte ou deborde de l'ecran.
    Renvoie une image BGR ou None (fenetre reduite, ou rendu GPU non pris en
    charge : image noire).
    """
    rect = window_rect(hwnd)
    if rect is None:
        return None
    wr = ctypes.wintypes.RECT()
    _u32.GetWindowRect(hwnd, ctypes.byref(wr))
    w, h = wr.right - wr.left, wr.bottom - wr.top
    hdc = _u32.GetWindowDC(hwnd)
    mdc = _gdi.CreateCompatibleDC(hdc)
    bmp = _gdi.CreateCompatibleBitmap(hdc, w, h)
    old = _gdi.SelectObject(mdc, bmp)
    try:
        if not _u32.PrintWindow(hwnd, mdc, 2):
            return None
        bmi = (ctypes.c_uint32 * 10)(40, w, ctypes.c_uint32(-h).value, 1 | (32 << 16), 0, 0, 0, 0, 0, 0)
        buf = np.empty((h, w, 4), dtype=np.uint8)
        if not _gdi.GetDIBits(mdc, bmp, 0, h, buf.ctypes.data, ctypes.byref(bmi), 0):
            return None
    finally:
        _gdi.SelectObject(mdc, old)
        _gdi.DeleteObject(bmp)
        _gdi.DeleteDC(mdc)
        _u32.ReleaseDC(hwnd, hdc)
    # On retire l'ombre DWM : decoupe sur le rectangle visible reel.
    ox, oy = rect["left"] - wr.left, rect["top"] - wr.top
    img = buf[oy:oy + rect["height"], ox:ox + rect["width"], :3]
    if img.size == 0 or img.max() < 8:          # rendu noir = non supporte
        return None
    return np.ascontiguousarray(img)


# ---------------------------------------------------------------- moniteurs
def list_monitors():
    """Moniteurs mss : index 0 = bureau virtuel complet, 1..n = ecrans physiques."""
    if mss is None:
        return []
    with mss.mss() as sct:
        return [dict(index=i, **{k: m[k] for k in ("left", "top", "width", "height")})
                for i, m in enumerate(sct.monitors)]


# ---------------------------------------------------------------- capture
class ScreenCapture:
    """Source d'images. `target` :
        {"mode": "monitor", "monitor": 1}
        {"mode": "region", "region": {"left":..,"top":..,"width":..,"height":..}}
        {"mode": "window", "window_title": "Betclic"}
        {"mode": "image", "image_path": "table1.png"}      (rejeu / tests)
    `grab()` renvoie (frame_bgr, rect) ; rect = zone ecran capturee.
    """

    WINDOW_REFRESH_S = 2.0

    def __init__(self, target=None):
        self._local = threading.local()
        self._lock = threading.Lock()
        self._target = {}
        self._img_cache = None
        self._win = None              # (hwnd, titre, -, t_derniere_recherche)
        self._pw_ok, self._pw_retry = True, 0.0
        self.method = ""
        self.set_target(target or {"mode": "monitor", "monitor": 1})

    # -- configuration
    def set_target(self, target):
        with self._lock:
            self._target = dict(target)
            self._img_cache = None
            self._win = None

    @property
    def target(self):
        with self._lock:
            return dict(self._target)

    def _sct(self):
        sct = getattr(self._local, "sct", None)
        if sct is None:
            if mss is None:
                raise RuntimeError("mss n'est pas installe (pip install mss)")
            sct = self._local.sct = mss.mss()
        return sct

    def _monitor_rect(self, idx):
        mons = self._sct().monitors
        m = mons[idx] if 0 <= idx < len(mons) else mons[1 if len(mons) > 1 else 0]
        return {k: m[k] for k in ("left", "top", "width", "height")}

    def _window(self, title, now):
        """(hwnd, titre) de la fenetre suivie ; re-recherche seulement si perdue.

        Le handle est garde : sa position est relue a chaque frame (appel
        instantane), ce qui suit la fenetre quand on la deplace. L'enumeration
        complete n'a lieu qu'au demarrage ou si la fenetre disparait (au plus
        une fois par WINDOW_REFRESH_S).
        """
        w = self._win
        if w and _u32.IsWindow(w[0]):
            return w[0], w[1]
        if w is None or now - w[3] >= self.WINDOW_REFRESH_S:
            found = find_window(title)
            self._win = (found[0], found[1], None, now) if found else (0, None, None, now)
            self._pw_ok, self._pw_retry = True, 0.0
            return (found[0], found[1]) if found else (None, None)
        return None, None

    def resolve_rect(self, now=0.0):
        """Rectangle ecran courant (ou None en mode image / fenetre introuvable)."""
        t = self.target
        mode = t.get("mode", "monitor")
        if mode == "region" and t.get("region"):
            r = t["region"]
            return {k: int(r[k]) for k in ("left", "top", "width", "height")}, "region"
        if mode == "window":
            if not IS_WIN:
                return None, "suivi de fenetre : Windows uniquement"
            hwnd, title = self._window(t.get("window_title", ""), now)
            if hwnd is None:
                return None, f"fenetre introuvable : {t.get('window_title', '')!r}"
            if _u32.IsIconic(hwnd):
                return None, f"fenetre reduite : {title}"
            return window_rect(hwnd), f"fenetre: {title}"
        if mode == "image":
            return None, "image"
        return self._monitor_rect(int(t.get("monitor", 1))), f"ecran {t.get('monitor', 1)}"

    def _clip(self, rect):
        """Coupe le rectangle au bureau virtuel (une fenetre peut deborder de l'ecran)."""
        v = self._sct().monitors[0]
        l, tp = max(rect["left"], v["left"]), max(rect["top"], v["top"])
        r = min(rect["left"] + rect["width"], v["left"] + v["width"])
        b = min(rect["top"] + rect["height"], v["top"] + v["height"])
        if r - l < 50 or b - tp < 50:
            return None
        return {"left": l, "top": tp, "width": r - l, "height": b - tp}

    def grab(self, now=0.0):
        t = self.target
        if t.get("mode") == "image":
            if self._img_cache is None:
                img = imread(t.get("image_path", ""))
                if img is None:
                    raise FileNotFoundError(f"image introuvable: {t.get('image_path')}")
                self._img_cache = img
            h, w = self._img_cache.shape[:2]
            return self._img_cache, {"left": 0, "top": 0, "width": w, "height": h}
        rect, src = self.resolve_rect(now)
        if rect is None:
            raise RuntimeError(src if src else "zone de capture introuvable")
        if t.get("mode") == "window" and t.get("window_method", "auto") != "screen":
            # PrintWindow : contenu propre de la fenetre, meme recouverte. Si le
            # client ne le supporte pas (image noire), repli sur la capture
            # d'ecran, avec un nouvel essai toutes les 5 s.
            if self._pw_ok or now - self._pw_retry > 5.0:
                img = print_window(self._win[0])
                self._pw_ok = img is not None
                if img is not None:
                    self.method = "printwindow"
                    return img, rect
                self._pw_retry = now
        clipped = self._clip(rect)
        if clipped is None:
            raise RuntimeError("la zone capturee est hors de l'ecran")
        shot = self._sct().grab(clipped)
        self.method = "ecran"
        # BGRA -> BGR : vue sans copie, puis contiguite pour OpenCV.
        frame = np.ascontiguousarray(np.asarray(shot)[:, :, :3])
        return frame, clipped

    def close(self):
        sct = getattr(self._local, "sct", None)
        if sct is not None:
            sct.close()
            self._local.sct = None


# ---------------------------------------------------------------- detection de changement
class FrameDiff:
    """MSE entre vignettes niveaux de gris (~160 px de large) : < 1 ms par frame."""

    def __init__(self, width=160):
        self.width = width

    def thumb(self, frame):
        h, w = frame.shape[:2]
        s = self.width / float(w)
        small = cv2.resize(frame, (self.width, max(1, int(h * s))),
                           interpolation=cv2.INTER_AREA)
        return cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32)

    @staticmethod
    def mse(a, b):
        if a is None or b is None or a.shape != b.shape:
            return float("inf")
        d = a - b
        return float(np.mean(d * d))


def encode_jpeg(frame, width=1280, quality=70):
    """Redimensionne (si plus large que `width`) et encode en JPEG. -> (bytes, scale)."""
    h, w = frame.shape[:2]
    scale = 1.0
    if width and w > width:
        scale = width / float(w)
        frame = cv2.resize(frame, (width, int(h * scale)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
    return (buf.tobytes() if ok else b""), scale
