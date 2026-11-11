"""Aide au calibrage d'un profil de table (backend/vision/profiles/*.json).

    python tools/calibrate.py capture.png                       # profil par defaut
    python tools/calibrate.py capture.png --profile mon_profil  # autre profil
    python tools/calibrate.py capture.png --out calibrage.png

Dessine sur la capture toutes les zones du profil (feutre, bande du board,
cartes du hero, pot, plaques, emplacements du bouton donneur, des mises et des
tapis) et affiche ce que la vision y lit. Pour adapter un nouveau client ou
un nouveau skin : copier un profil, ajuster les fractions, relancer.
"""
import argparse
import os
import sys

import cv2

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from backend.vision import extract_table as E  # noqa: E402
from backend.vision.screen_capture import imread  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("image")
    ap.add_argument("--profile", default="betclic_6max")
    ap.add_argument("--out", default="_calibrage.png")
    a = ap.parse_args()
    E.load_profile(a.profile)
    img = imread(a.image)
    if img is None:
        sys.exit(f"image introuvable : {a.image}")
    felt = E.find_felt(img)
    fx, fy, fw, fh = felt
    out = img.copy()
    t = max(2, out.shape[1] // 700)
    fs = 0.5 * t / 2

    def zone(z, color, label):
        x0, x1, y0, y1 = z
        p0 = (int(fx + fw * x0), int(fy + fh * y0))
        cv2.rectangle(out, p0, (int(fx + fw * x1), int(fy + fh * y1)), color, t)
        cv2.putText(out, label, (p0[0] + 3, p0[1] + 14 * t // 2 + 6), cv2.FONT_HERSHEY_SIMPLEX,
                    fs, color, t)

    cv2.rectangle(out, (fx, fy), (fx + fw, fy + fh), (0, 255, 255), t)
    zone(E.BOARD_BAND, (255, 0, 0), "BOARD_BAND")
    zone(E.HERO_ROI, (255, 120, 0), "HERO_ROI")
    zone(E.POT_BAND, (0, 255, 0), "POT_BAND")
    zone(E.SEATS_ROI, (120, 120, 120), "SEATS_ROI")
    hw, hh = E.BET_HALF
    for k in range(len(E.SEAT_ANCHORS)):
        ax, ay = E.SEAT_ANCHORS[k]
        cv2.drawMarker(out, (int(fx + fw * ax), int(fy + fh * ay)), (255, 255, 255),
                       cv2.MARKER_CROSS, 12 * t, t)
        dx, dy = E.DEALER_SPOTS[k]
        cv2.circle(out, (int(fx + fw * dx), int(fy + fh * dy)), 6 * t, (255, 0, 255), t)
        bx, by = E.BET_SPOTS[k]
        zone((bx - hw, bx + hw, by - hh, by + hh), (0, 200, 255), f"mise {k}")
        sx, sy, sw, sh = E.STACK_ROIS[k]
        zone((sx - sw, sx + sw, sy - sh, sy + sh), (200, 255, 0), f"tapis {k}")
    ok, buf = cv2.imencode(".png", out)
    if ok:
        buf.tofile(a.out)

    ex = E.TableExtractor()
    st = ex.analyze(img)
    ex.close()
    print(f"profil  : {E.PROFILE.get('name')} ({E.PROFILE.get('path')})")
    print(f"feutre  : {felt}")
    print(f"board   : {st['board']}   hero : {st['hero']}   pot : {st['pot']}")
    print(f"donneur : {st['dealer']}   position du hero : {st['hero_position']}")
    for s in st["seats"]:
        print(f"  siege {s['seat']} : occupe={s['occupied']}  position={s['position']}  "
              f"mise={s['bet']}  tapis={s['stack']}")
    print(f"calque  : {a.out}")


if __name__ == "__main__":
    main()
