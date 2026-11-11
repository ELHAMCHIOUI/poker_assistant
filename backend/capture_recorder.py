"""Enregistrement des captures pendant le jeu, pour la revue et l'evaluation.

Deux declencheurs :
  - automatique : a chaque nouvelle main ou nouvelle street (cartes du hero ou
    board qui changent), et seulement sur une lecture CONFIRMEE par le lissage,
    pour ne pas enregistrer d'image prise en pleine animation ;
  - manuel : bouton "Capture" de l'interface (route POST /api/snapshot).

Chaque image PNG est accompagnee d'un fichier JSON de meme nom contenant ce
que le script a lu, au format de captures/labels.json : apres verification, il
suffit de le recopier dans labels.json pour l'evaluation (tools/evaluate.py).
L'ecriture se fait dans un thread dedie : l'encodage PNG (~50-100 ms en 1920 px)
ne ralentit ni la capture ni l'analyse.
"""
import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import cv2


class CaptureRecorder:
    def __init__(self, folder="captures", max_files=500):
        self.folder = folder
        self.max_files = max_files
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="recorder")
        self.lock = threading.Lock()
        self.session = time.strftime("%Y%m%d-%H%M%S")
        self.count = 0
        self.last_file = None
        self._last_key = None

    # ------------------------------------------------------------ declencheurs
    @staticmethod
    def _key(vision):
        return (tuple(vision.get("hero") or ()), tuple(vision.get("board") or ()))

    def maybe_auto(self, frame, vision, confirmed):
        """Enregistre si la lecture est confirmee et que la main ou la street a change."""
        hero = vision.get("hero") or []
        board = vision.get("board") or []
        if not confirmed or len(hero) != 2 or not all(hero) or not all(board):
            return None
        key = self._key(vision)
        with self.lock:
            if key == self._last_key:
                return None
            self._last_key = key
        return self.save(frame, vision, reason="auto")

    def save(self, frame, vision=None, reason="manuel"):
        """Enregistre l'image (et la lecture si fournie). Renvoie le nom du fichier."""
        if frame is None:
            return None
        with self.lock:
            if self.count >= self.max_files:
                return None
            self.count += 1
            n = self.count
        vision = vision or {}
        street = vision.get("street_key") or "inconnue"
        hero = "".join(c for c in (vision.get("hero") or []) if c) or "x"
        name = f"session_{self.session}_{n:03d}_{street}_{hero}"
        label = {
            "board": vision.get("board"),
            "hero": vision.get("hero"),
            "pot": vision.get("pot"),
            "opponents": vision.get("opponents"),
            "hero_position": vision.get("hero_position"),
            "bets": vision.get("bets"),
            "stacks": vision.get("stacks"),
            "note": f"lu automatiquement ({reason}, {time.strftime('%H:%M:%S')}) : a verifier",
        }
        self.last_file = name + ".png"
        # Copie : la frame capturee peut etre reutilisee par la boucle de capture.
        self.pool.submit(self._write, frame.copy(), name, label)
        return self.last_file

    # ------------------------------------------------------------ ecriture
    def _write(self, frame, name, label):
        try:
            os.makedirs(self.folder, exist_ok=True)
            ok, buf = cv2.imencode(".png", frame)
            if ok:
                # tofile : chemins accentues sous Windows (cv2.imwrite echoue)
                buf.tofile(os.path.join(self.folder, name + ".png"))
            with open(os.path.join(self.folder, name + ".json"), "w", encoding="utf-8") as f:
                json.dump({name + ".png": label}, f, ensure_ascii=False, indent=2)
        except OSError as e:
            print(f"[captures] echec d'ecriture de {name} : {e}")

    def close(self):
        self.pool.shutdown(wait=True)
