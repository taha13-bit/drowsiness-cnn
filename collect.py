"""
Kendi kameranizdan egitim verisi toplar (modelin sizin kamera/isik/yuzunuze uyum saglamasi icin).

Kullanim:
  py collect.py --person taha        # her kisi kendi adiyla bir kez calistirir (own_data/<ad>/...)
ONEMLI: Once 1 (gozler acik) ile baslayin; program gozunuzun konumunu ogrensin.
Pencere acikken tuslar:
  1 = gozler ACIK     (normal bakin)
  2 = gozler KAPALI   (gozleri kapali tutun, hafif basinizi oynatin)
  3 = agiz NORMAL
  4 = ESNEME          (agzi genis acin)
  0 = durdur          q = cikis
Secili sinif icin saniyede ~8 kirpinti otomatik kaydedilir -> own_data/<sinif>/
Her sinif icin ~300 kare (yaklasik 40 sn) idealdir. Farkli isik ve acilarda tekrarlayin.
"""
import argparse
import os
import time
from pathlib import Path

os.environ.setdefault("KERAS_BACKEND", "torch")
import cv2

from demo import RegionFinder, load_cascades

KEYS = {ord("1"): "Open", ord("2"): "Closed", ord("3"): "no_yawn", ord("4"): "yawn"}
LABEL_TR = {"Open": "GOZ ACIK", "Closed": "GOZ KAPALI", "no_yawn": "AGIZ NORMAL", "yawn": "ESNEME"}
EYE_CLASSES = {"Open", "Closed"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--person", default="kisi1", help="kayit yapan kisinin adi")
    out = Path("own_data") / ap.parse_args().person
    for c in KEYS.values():
        (out / c).mkdir(parents=True, exist_ok=True)
    counts = {c: len(list((out / c).glob("*.jpg"))) for c in KEYS.values()}
    finder = RegionFinder(*load_cascades())
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise SystemExit("Kamera acilamadi.")
    cur, last = None, 0.0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        shown = frame.copy()
        reg = finder.find(frame)
        if reg:
            face, boxes, mouth = reg
            x, y, w, h = face
            cv2.rectangle(shown, (x, y), (x + w, y + h), (0, 200, 0), 2)
            for bx, by, bw, bh in boxes:
                cv2.rectangle(shown, (bx, by), (bx + bw, by + bh), (255, 200, 0), 1)
            cv2.rectangle(shown, (mouth[0], mouth[1]), (mouth[0] + mouth[2], mouth[1] + mouth[3]), (200, 0, 200), 1)
            if cur and time.time() - last > 0.12:
                last = time.time()
                ts = int(time.time() * 1000)
                regions = boxes if cur in EYE_CLASSES else [mouth]
                for i, (bx, by, bw, bh) in enumerate(regions):
                    crop = frame[max(by, 0):by + bh, max(bx, 0):bx + bw]
                    if crop.size:
                        cv2.imwrite(str(out / cur / f"{ts}_{i}.jpg"), crop)
                        counts[cur] += 1
        status = LABEL_TR[cur] if cur else "DURDU (1/2/3/4 sec)"
        cv2.putText(shown, status, (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.1,
                    (0, 0, 255) if cur else (255, 255, 255), 3)
        cv2.putText(shown, "  ".join(f"{LABEL_TR[c]}={counts[c]}" for c in KEYS.values()),
                    (10, shown.shape[0] - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        cv2.imshow("Veri Toplama (1 acik 2 kapali 3 agiz 4 esneme 0 dur q cikis)", shown)
        k = cv2.waitKey(1) & 0xFF
        if k == ord("q"):
            break
        if k == ord("0"):
            cur = None
        elif k in KEYS:
            cur = KEYS[k]
    cap.release()
    cv2.destroyAllWindows()
    print("Toplanan:", counts)


if __name__ == "__main__":
    main()
