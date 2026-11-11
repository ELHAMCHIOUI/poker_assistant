"""Lance OpenGTO-Hero : threads capture + analyse, puis le serveur web.

    python run.py                          # ecran principal
    python run.py --monitor 2              # second ecran
    python run.py --window "Betclic"       # suit une fenetre par son titre
    python run.py --region 100 80 1280 900 # left top width height
    python run.py --image table1.png       # mode revue : decision GTO sur une capture

Puis ouvrir http://127.0.0.1:8000
"""
import argparse
import os
import threading
import webbrowser

import uvicorn

from backend.live import LiveEngine
from backend.server import create_app


def main():
    ap = argparse.ArgumentParser(description="OpenGTO-Hero - assistant d'analyse poker")
    src = ap.add_mutually_exclusive_group()
    src.add_argument("--monitor", type=int, help="index d'ecran mss (1 = principal, 0 = tous)")
    src.add_argument("--window", help="partie du titre de la fenetre a capturer")
    src.add_argument("--region", type=int, nargs=4, metavar=("LEFT", "TOP", "W", "H"))
    src.add_argument("--image", help="image fixe a analyser en boucle (tests / rejeu)")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--fps", type=float, default=20, help="cadence du flux video")
    ap.add_argument("--hz", type=float, default=3.0, help="cadence max de l'analyse vision")
    ap.add_argument("--table-size", type=int, choices=(6, 8), default=6)
    ap.add_argument("--position", default="BTN", help="position du hero")
    ap.add_argument("--bb", type=float, default=0.10, help="valeur de la big blind en euros")
    ap.add_argument("--ranges", help="fichier JSON de ranges personnalisees")
    ap.add_argument("--save-captures", nargs="?", const="captures", metavar="DOSSIER",
                    help="enregistre une image a chaque nouvelle main / street (defaut : captures)")
    ap.add_argument("--no-browser", action="store_true")
    a = ap.parse_args()

    if a.image:
        cap = {"mode": "image", "image_path": os.path.abspath(a.image)}
    elif a.window:
        cap = {"mode": "window", "window_title": a.window}
    elif a.region:
        l, t, w, h = a.region
        cap = {"mode": "region", "region": {"left": l, "top": t, "width": w, "height": h}}
    else:
        cap = {"mode": "monitor", "monitor": a.monitor if a.monitor is not None else 1}

    engine = LiveEngine({"capture": cap, "capture_fps": a.fps, "analysis_hz": a.hz,
                         "table_size": a.table_size, "hero_position": a.position.upper(),
                         "big_blind": a.bb,
                         "save_captures": bool(a.save_captures),
                         "save_dir": a.save_captures or "captures"})
    if a.ranges:
        n = engine.solver.book.load_json(a.ranges)
        print(f"[ranges] {n} charts charges depuis {a.ranges}")
    engine.start()

    url = f"http://{a.host}:{a.port}"
    print(f"[OpenGTO-Hero] interface : {url}")
    if not a.no_browser:
        threading.Timer(1.2, lambda: webbrowser.open(url)).start()
    try:
        uvicorn.run(create_app(engine), host=a.host, port=a.port, log_level="warning")
    finally:
        engine.stop()


if __name__ == "__main__":
    main()
