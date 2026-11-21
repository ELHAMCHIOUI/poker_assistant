"""Boucle temps reel : capture -> (si changement) analyse vision -> solver -> etat.

Trois fils d'execution, aucun ne bloque la boucle asyncio du serveur :

  capture  (thread)  grab mss a `capture_fps`, vignette + MSE, encodage JPEG
                     brut et annote (base64 pret a envoyer), declenchement de
                     l'analyse si la table a bouge ;
  analyse  (thread)  TableExtractor (OpenCV + Tesseract, lui-meme parallelise)
                     puis lissage temporel puis Solver ; recalcule aussi le
                     solver seul quand la configuration change ;
  serveur  (asyncio) ne fait que lire les derniers resultats et les pousser.

Si la vignette n'a pas bouge (MSE < seuil), l'analyse precedente est
reutilisee : zero OCR tant que rien ne change a l'ecran.

Decision GTO : calculee uniquement en mode revue (source "image", c.-a-d. une
capture analysee apres coup). Sur une table en direct, la vision tourne
normalement (flux, calque, cartes, pot) mais aucune recommandation n'est
produite pendant la main.
"""
import base64
import copy
import json
import os
import threading
import time
import traceback
from collections import Counter, deque

import cv2

try:  # import normal : module d'un package (python run.py / python -m backend.live)
    from .capture_recorder import CaptureRecorder
    from .hand_state import HandTracker
    from .gto_engine.equity import hand_rank
    from .gto_engine.solver import Solver, Spot
    from .vision.extract_table import TableExtractor
    from .vision.screen_capture import FrameDiff, ScreenCapture, encode_jpeg
except ImportError:  # execute directement (python backend/live.py, bouton Run de l'IDE)
    import os
    import sys

    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from backend.capture_recorder import CaptureRecorder
    from backend.hand_state import HandTracker
    from backend.gto_engine.equity import hand_rank
    from backend.gto_engine.solver import Solver, Spot
    from backend.vision.extract_table import TableExtractor
    from backend.vision.screen_capture import FrameDiff, ScreenCapture, encode_jpeg

DEFAULT_CONFIG = {
    # -- capture
    "capture": {"mode": "monitor", "monitor": 1, "region": None,
                "window_title": "", "image_path": ""},
    "capture_fps": 20,          # cadence du flux video
    "analysis_hz": 3.0,         # cadence MAX de l'analyse vision
    "diff_threshold": 6.0,      # MSE (niveaux de gris 0-255) sur vignette 160 px
    "idle_refresh_s": 0.0,      # >0 : re-analyse forcee meme sans changement
    "stream_width": 1280,
    "jpeg_quality": 70,
    "smoothing": 3,             # fenetre de vote des lectures (1 = desactive)
    "save_captures": True,      # enregistre les images bien calibrees pendant le jeu (vision)
    "save_mode": "street",      # street : chaque nouvelle main / street ; action : chaque action
    "save_dir": "captures",     # dossier des images enregistrees (PNG + JSON de lecture)
    # -- jeu
    "table_size": 6,
    "hero_position": "BTN",
    "auto_position": True,      # position du hero deduite du bouton donneur quand il est vu
    "scenario": "auto",         # auto | RFI | vs_open | vs_3bet
    "opener": "CO",
    "facing_bet_bb": 0.0,
    "big_blind": 0.10,          # valeur d'une BB en euros (pot lu en EUR / BB = pot en BB)
    "stack_bb": 100.0,
    "mc_iterations": 6000,
    "live_decision": True,        # autorise le calcul de la decision en direct
    "auto_tracking": True,      # scenario, ouvreur, mise a payer et tapis lus sur la table
    "auto_bb": True,            # valeur de la BB lue sur les blindes posees
}


# Reglages retenus d'un lancement a l'autre : la source suivie (fenetre,
# ecran, zone), l'enregistrement des captures et les parametres de la table.
# Le mode revue (source "image") n'est jamais retenu : il se choisit a chaque fois.
SETTINGS_FILE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                             "opengto_settings.json")
PERSIST_KEYS = ("capture", "save_captures", "save_mode", "save_dir", "big_blind",
                "table_size", "auto_position", "analysis_hz", "diff_threshold")


def load_settings(path=SETTINGS_FILE):
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, ValueError):
        return {}
    return {k: v for k, v in data.items() if k in PERSIST_KEYS} if isinstance(data, dict) else {}


def save_settings(cfg, path=SETTINGS_FILE):
    keep = {k: cfg[k] for k in PERSIST_KEYS if k in cfg}
    if (keep.get("capture") or {}).get("mode") == "image":
        keep.pop("capture")
    try:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(keep, f, ensure_ascii=False, indent=2)
    except OSError as e:
        print(f"[reglages] non enregistres : {e}")


def _merge(dst, src):
    for k, v in src.items():
        if isinstance(v, dict) and isinstance(dst.get(k), dict):
            _merge(dst[k], v)
        else:
            dst[k] = v
    return dst


class Stabilizer:
    """Vote majoritaire sur les N dernieres lectures (filtre les frames d'animation).

    Une valeur n'est adoptee que si elle apparait au moins 2 fois sur la
    fenetre ; sinon la valeur adoptee precedente est conservee.
    """

    FIELDS = ("hero", "board", "pot", "opponents", "hero_position", "bets", "stacks")

    def __init__(self, window=3):
        self.window = max(1, int(window))
        self.hist = {f: deque(maxlen=self.window) for f in self.FIELDS}
        self.accepted = {}

    def reset(self):
        for d in self.hist.values():
            d.clear()
        self.accepted = {}

    def pending(self):
        """True si la derniere lecture differe de la valeur adoptee (a confirmer)."""
        if self.window == 1:
            return False
        for f in self.FIELDS:
            if self.hist[f] and self.hist[f][-1] != self.accepted.get(f):
                return True
        return False

    def push(self, st):
        out = dict(st)
        if self.window == 1:
            return out
        need = 2 if self.window >= 2 else 1
        for f in self.FIELDS:
            v = st.get(f)
            key = tuple(v) if isinstance(v, list) else v
            self.hist[f].append(key)
            val, n = Counter(self.hist[f]).most_common(1)[0]
            if n >= need:
                self.accepted[f] = val
            if f in self.accepted:
                a = self.accepted[f]
                out[f] = list(a) if isinstance(a, tuple) else a
        out["players_in_hand"] = (out.get("opponents") or 0) + 1
        return out


class LiveEngine:
    def __init__(self, config=None, settings_file=SETTINGS_FILE):
        # Ordre : valeurs par defaut < reglages retenus < options de la ligne de commande.
        self.settings_file = settings_file
        base = _merge(copy.deepcopy(DEFAULT_CONFIG), load_settings(settings_file) if settings_file else {})
        self.cfg = _merge(base, config or {})
        self.capture = ScreenCapture(self.cfg["capture"])
        self.extractor = TableExtractor()
        self.solver = Solver()
        self.diff = FrameDiff()
        self.stab = Stabilizer(self.cfg["smoothing"])
        self.recorder = CaptureRecorder(self.cfg["save_dir"])
        self.tracker = HandTracker()

        self.lock = threading.Lock()
        self.cfg_lock = threading.Lock()
        self.stats_lock = threading.Lock()
        self.stop_evt = threading.Event()
        self.work_evt = threading.Event()

        # Publie (lu par le serveur)
        self.frame_seq = 0
        self.jpeg_raw = None            # base64 str
        self.jpeg_overlay = None
        self.state_seq = 0
        self.state = {"status": "demarrage"}
        self.overlay_clients = 0
        self.stats = {"capture_fps": 0.0, "analysis_hz": 0.0, "analyses": 0,
                      "skipped": 0, "last_analysis_ms": None, "last_solver_ms": None,
                      "mse": None, "source": "", "error": None,
                      "saved": 0, "last_saved": None, "save_skip": None}

        # Interne
        self._pending_frame = None
        self._resolve_only = False
        self._vision = None             # derniere lecture lissee (coords pleine resolution)
        self._ref_thumb = None
        self._last_trigger = 0.0
        self._busy = False
        self._confirm = False           # lecture non confirmee : re-analyser meme sans changement
        self._capture_rect = None
        self._last_frame = None         # derniere image capturee (bouton "Capture")
        self._threads = []

    # ---------------------------------------------------------------- cycle de vie
    def start(self):
        for name, fn in (("capture", self._capture_loop), ("analysis", self._analysis_loop)):
            t = threading.Thread(target=fn, name=name, daemon=True)
            t.start()
            self._threads.append(t)

    def stop(self):
        self.stop_evt.set()
        self.work_evt.set()
        for t in self._threads:
            t.join(timeout=2)
        self.extractor.close()
        self.recorder.close()          # termine les ecritures en cours

    # ---------------------------------------------------------------- statistiques
    def _stat(self, **kw):
        """Ecrit des statistiques (trois fils les mettent a jour : verrou)."""
        with self.stats_lock:
            self.stats.update(kw)

    def _stat_inc(self, key, n=1):
        with self.stats_lock:
            self.stats[key] += n

    def get_stats(self):
        """Copie coherente des statistiques, pour le serveur."""
        with self.stats_lock:
            return dict(self.stats)

    # ---------------------------------------------------------------- configuration
    def get_config(self):
        with self.cfg_lock:
            return copy.deepcopy(self.cfg)

    def update_config(self, patch):
        with self.cfg_lock:
            old_cap = copy.deepcopy(self.cfg["capture"])
            _merge(self.cfg, patch)
            cfg = copy.deepcopy(self.cfg)
        if cfg["capture"] != old_cap:
            self.capture.set_target(cfg["capture"])
            with self.lock:
                self.stab = Stabilizer(cfg["smoothing"])
                self.tracker = HandTracker()
                self._vision = None
                self._ref_thumb = None
        if "save_dir" in patch:
            self.recorder.folder = cfg["save_dir"]
        if self.settings_file:
            save_settings(cfg, self.settings_file)
        if "smoothing" in patch:
            with self.lock:
                self.stab = Stabilizer(cfg["smoothing"])
        # Le solver seul est relance (position, scenario, mise...) sans OCR.
        with self.lock:
            self._resolve_only = True
        self.work_evt.set()
        return cfg

    # ---------------------------------------------------------------- capture
    def _capture_loop(self):
        n, t_win = 0, time.perf_counter()
        while not self.stop_evt.is_set():
            cfg = self.get_config()
            period = 1.0 / max(1.0, float(cfg["capture_fps"]))
            t0 = time.perf_counter()
            try:
                frame, rect = self.capture.grab(t0)
                self._stat(error=None)
            except Exception as e:                          # fenetre fermee, reduite...
                self._stat(error=str(e), source="hors ligne")
                time.sleep(0.5)
                continue
            self._capture_rect = rect
            with self.lock:
                self._last_frame = frame
            _, src = self.capture.resolve_rect(t0)
            if cfg["capture"].get("mode") == "window" and self.capture.method:
                src = f"{src} ({self.capture.method})"
            self._stat(source=src)

            # -- faut-il relancer l'analyse ?
            thumb = self.diff.thumb(frame)
            with self.lock:
                mse = self.diff.mse(thumb, self._ref_thumb)
                busy = self._busy
                vision = self._vision
                confirm = self._confirm
            self._stat(mse=None if mse == float("inf") else round(mse, 2))
            min_gap = 1.0 / max(0.2, float(cfg["analysis_hz"]))
            idle = cfg["idle_refresh_s"]
            changed = mse > cfg["diff_threshold"]
            stale = idle and (t0 - self._last_trigger) > idle
            # Le lissage exige 2 lectures identiques : sans cette relance, une
            # image immobile n'etait jamais re-analysee et l'etat restait fige
            # sur une ancienne lecture ("Lecture du board incomplete").
            if (changed or stale or confirm) and not busy and (t0 - self._last_trigger) >= min_gap:
                with self.lock:
                    self._pending_frame = frame
                    self._ref_thumb = thumb
                    self._busy = True
                    self._confirm = False
                self._last_trigger = t0
                self.work_evt.set()
            elif not changed:
                self._stat_inc("skipped")

            # -- flux video (raw + calque redessine sur la frame courante)
            raw, scale = encode_jpeg(frame, cfg["stream_width"], cfg["jpeg_quality"])
            ovl_b64 = None
            if self.overlay_clients > 0 and vision is not None:
                small = frame if scale == 1.0 else cv2.resize(
                    frame, (int(frame.shape[1] * scale), int(frame.shape[0] * scale)),
                    interpolation=cv2.INTER_AREA)
                ann = self.extractor.annotate(small, _scale_state(vision, scale),
                                              copy=small is frame)
                ok, buf = cv2.imencode(".jpg", ann, [cv2.IMWRITE_JPEG_QUALITY,
                                                     int(cfg["jpeg_quality"])])
                ovl_b64 = base64.b64encode(buf.tobytes()).decode() if ok else None
            raw_b64 = base64.b64encode(raw).decode()
            with self.lock:
                self.jpeg_raw = raw_b64
                self.jpeg_overlay = ovl_b64 or raw_b64
                self.frame_seq += 1

            n += 1
            now = time.perf_counter()
            if now - t_win >= 1.0:
                self._stat(capture_fps=round(n / (now - t_win), 1))
                n, t_win = 0, now
            dt = time.perf_counter() - t0
            if dt < period:
                time.sleep(period - dt)

    # ---------------------------------------------------------------- analyse
    def _analysis_loop(self):
        times = deque(maxlen=10)
        while not self.stop_evt.is_set():
            self.work_evt.wait(timeout=0.5)
            self.work_evt.clear()
            if self.stop_evt.is_set():
                break
            with self.lock:
                frame, self._pending_frame = self._pending_frame, None
                resolve_only, self._resolve_only = self._resolve_only, False
            if frame is None and not resolve_only:
                continue
            try:
                if frame is not None:
                    raw = self.extractor.analyze(frame)
                    with self.lock:
                        stab = self.stab          # update_config peut le remplacer
                    vision = stab.push(raw)
                    vision["raw_hero"], vision["raw_board"] = raw["hero"], raw["board"]
                    pending = stab.pending()
                    if not pending:
                        # Lecture confirmee : la machine a etats de la main avance.
                        cfg0 = self.get_config()
                        with self.lock:
                            tracker = self.tracker
                        manual = float(cfg0["big_blind"])
                        if cfg0.get("auto_bb", True):
                            tracker.update(vision, fallback=manual)
                        else:
                            tracker.update(vision, bb=manual)
                    with self.lock:
                        self._vision = vision
                        self._confirm = pending
                    cfg = self.get_config()
                    if cfg.get("save_captures") and cfg["capture"].get("mode") != "image":
                        name = self.recorder.maybe_auto(frame, vision, confirmed=not pending,
                                                        mode=cfg.get("save_mode", "street"))
                        if name:
                            self._stat(saved=self.recorder.count, last_saved=name)
                        self._stat(save_skip=self.recorder.last_skip)
                    self._stat_inc("analyses")
                    self._stat(last_analysis_ms=raw["analysis_ms"])
                    times.append(time.perf_counter())
                    if len(times) >= 2:
                        self._stat(analysis_hz=round(
                            (len(times) - 1) / (times[-1] - times[0]), 2))
                self._publish()
            except Exception as e:
                self._stat(error=f"analyse: {e}")
                traceback.print_exc()
            finally:
                with self.lock:
                    self._busy = False

    def snapshot_now(self):
        """Bouton "Capture" : enregistre l'image courante et la derniere lecture."""
        with self.lock:
            frame = self._last_frame
            vision = copy.deepcopy(self._vision)
        name = self.recorder.save(frame, vision, reason="manuel")
        if name:
            self._stat(saved=self.recorder.count, last_saved=name)
        return name

    def _publish(self):
        cfg = self.get_config()
        with self.lock:
            vision = copy.deepcopy(self._vision)
        if vision is None:
            vision = {"hero": [], "board": [], "pot": None, "opponents": 0,
                      "street_key": "preflop", "players_in_hand": 1}
        board = [c for c in vision.get("board") or [] if c]
        # Board partiellement lu (une carte '??') : on ne joue pas un board faux.
        if len(board) != len(vision.get("board") or []):
            board_for_solver = None
        else:
            board_for_solver = board
        # Position : celle lue sur la table (bouton donneur) si elle est connue,
        # sinon celle choisie dans l'interface. L'etat publie porte la position
        # effective, pour que l'interface l'affiche et la surligne.
        detected = vision.get("hero_position")
        if cfg.get("auto_position", True) and detected:
            cfg["hero_position"] = detected
            cfg["hero_position_source"] = "auto"
        else:
            cfg["hero_position_source"] = "manuel"
        # Rang de la main du hero (paire, full...), a chaque street et quel que
        # soit le mode : c'est une lecture de la table, pas une decision.
        hero_cards = [c for c in vision.get("hero") or [] if c]
        vision["hand_rank"] = None
        if len(hero_cards) == 2 and board_for_solver is not None:
            try:
                vision["hand_rank"] = hand_rank(hero_cards, board_for_solver)
            except (ValueError, IndexError):
                pass                     # carte mal lue : pas de nom plutot qu'un faux
        # Suivi de main : ce que la table montre (ligne preflop, ouvreur, mise a
        # payer, tapis, historique) remplace la saisie manuelle tant que le
        # scenario est sur "auto". Un scenario choisi a la main garde la main.
        with self.lock:
            tracker = self.tracker
        track = tracker.spot() if cfg.get("auto_tracking", True) else {}
        if cfg.get("auto_bb", True) and track.get("bb"):
            cfg["big_blind"] = track["bb"]
            cfg["big_blind_source"] = "auto"
        else:
            cfg["big_blind_source"] = "manuel"
        bb = float(cfg["big_blind"]) or 1.0
        pot = vision.get("pot")
        kw = dict(scenario=cfg["scenario"], opener=cfg["opener"],
                  facing_bet_bb=float(cfg["facing_bet_bb"] or 0),
                  stack_bb=float(cfg["stack_bb"]))
        auto = bool(track) and cfg["scenario"] == "auto"
        if auto:
            for k in ("scenario", "opener", "facing_bet_bb", "stack_bb", "villain_position",
                      "hero_invested_bb", "history"):
                if track.get(k) is not None:
                    kw[k] = track[k]
            for k in ("scenario", "opener", "facing_bet_bb", "stack_bb"):
                cfg[k + "_effective"] = kw[k]
        cfg["tracking_source"] = "auto" if auto else "manuel"
        vision["tracking"] = track or None
        spot = Spot(hero=[c for c in vision.get("hero") or [] if c],
                    board=board_for_solver or [],
                    pot_bb=(pot / bb) if pot else None,
                    n_opp=max(1, vision.get("opponents") or 1),
                    position=cfg["hero_position"], table_size=int(cfg["table_size"]),
                    iters=int(cfg["mc_iterations"]), **kw)
        #review = cfg["capture"].get("mode") == "image"
        review = True  
        live_decision = bool(cfg.get("live_decision", False))
        if not review and not live_decision:
            gto = self.solver._empty(spot, vision.get("street_key", "unknown"),
                                     "Decision desactivee en direct : elle se calcule en revue, "
                                     "sur une capture (python run.py --image capture.png)")
            gto["live_locked"] = True
        elif board_for_solver is None:
            gto = self.solver._empty(spot, "unknown", "Lecture du board incomplete")
        elif auto and track.get("waiting"):
            gto = self.solver._empty(spot, vision.get("street_key", "unknown"),
                                     "Le hero a deja mise : en attente de l'adversaire")
        else:
            gto = self.solver.solve(spot)
            if auto and gto.get("spot"):
                # Ce que le suivi de main a deduit, visible sous le libelle du spot.
                bits = [f"ligne {kw['scenario']}"]
                if kw.get("villain_position"):
                    bits.append(f"adversaire {kw['villain_position']}")
                if kw["facing_bet_bb"]:
                    bits.append(f"a payer {kw['facing_bet_bb']:g} BB")
                bits.append(f"tapis {kw['stack_bb']:g} BB")
                note = gto["spot"].get("note") or ""
                gto["spot"]["note"] = (note + " - " if note else "") + "Suivi auto : " + ", ".join(bits)
        self._stat(last_solver_ms=gto.get("compute_ms"))
        state = {
            "status": "ok",
            "ts": time.time(),
            "vision": vision,
            "gto": gto,
            "capture_rect": self._capture_rect,
            "config": cfg,
        }
        with self.lock:
            self.state = state
            self.state_seq += 1

    # ---------------------------------------------------------------- lecture (serveur)
    def snapshot(self, overlay=False):
        with self.lock:
            return (self.frame_seq, self.jpeg_overlay if overlay else self.jpeg_raw,
                    self.state_seq, self.state)


def _scale_state(st, s):
    """Recale les boites de detection sur une image reduite d'un facteur s."""
    def b(box):
        return [int(v * s) for v in box]

    out = dict(st)
    out["felt"] = b(st["felt"])
    for k in ("board_boxes", "hero_boxes", "opponent_boxes"):
        out[k] = [b(x) for x in st.get(k, [])]
    if st.get("dealer"):
        d = st["dealer"]
        out["dealer"] = dict(d, x=int(d["x"] * s), y=int(d["y"] * s), r=max(1, int(d["r"] * s)))
    # Les listes de codes doivent rester alignees avec les boites
    out["board"] = st.get("raw_board", st.get("board", []))
    out["hero"] = st.get("raw_hero", st.get("hero", []))
    return out
