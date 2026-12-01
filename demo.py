"""
Gercek zamanli uyku + telefon kullanimi demosu (webcam).

Akis: yuz bul (Haar) -> goz bolgesi -> goz CNN'i (Open/Closed) -> sure kurali
      kare -> YOLO (onceden egitilmis CNN dedektoru, "cell phone" sinifi) -> kadrajdaki telefon
      -> durum: UYANIK / UYKULU / TELEFON  (UYKULU ve TELEFON'da sesli alarm)

Kullanim:
  py demo.py                          # webcam
  py demo.py --source video.mp4       # video dosyasi
  py demo.py --no-phone               # telefon tespitini kapat
  py demo.py --label uyanik --log kendi_test.csv   # kendi testiniz icin kare kaydi
Tuslar: q cikis | a/z goz esigi | s/x telefon esigi
"""
import argparse
import csv
import os
import time
from collections import deque
from pathlib import Path

os.environ.setdefault("KERAS_BACKEND", "torch")

import cv2
import numpy as np
import keras

# Goz modelinin sinif sirasi: 0=Open 1=Closed (train.py ile ayni)
CLOSED_IDX = 1


class StateMachine:
    """Kare kare tahminleri zaman penceresiyle birlestirir."""

    def __init__(self, closed_secs=0.35, perclos_win=5.0, perclos_thr=0.5, phone_secs=0.1):
        self.closed_secs, self.perclos_win, self.perclos_thr = closed_secs, perclos_win, perclos_thr
        self.phone_secs = phone_secs
        self.eye_hist = deque()      # (zaman, kapali_mi)
        self.closed_since = None
        self.last_closed_t = -1e9
        self.phone_since = None

    def update(self, t, eyes_closed, phone):
        self.eye_hist.append((t, eyes_closed))
        while self.eye_hist and t - self.eye_hist[0][0] > self.perclos_win:
            self.eye_hist.popleft()
        perclos = sum(c for _, c in self.eye_hist) / max(len(self.eye_hist), 1)

        if eyes_closed:
            self.closed_since = self.closed_since or t
            self.last_closed_t = t
        elif self.closed_since and t - self.last_closed_t > 0.2:   # 0.2 sn'den kisa kopmalar sayilmaz
            self.closed_since = None
        closed_for = (t - self.closed_since) if self.closed_since else 0.0
        recently_closed = eyes_closed or (t - self.last_closed_t) < 0.12   # gozler acilinca hemen UYANIK
        self.phone_since = (self.phone_since or t) if phone else None
        phone_for = (t - self.phone_since) if self.phone_since else 0.0

        if phone_for >= self.phone_secs:            # telefon kadraja girdi: her durumda uyar
            state = "TELEFON"
        elif recently_closed and (closed_for >= self.closed_secs or
                                  (eyes_closed and len(self.eye_hist) > 10 and perclos >= self.perclos_thr)):
            state = "UYKULU"
        else:
            state = "UYANIK"
        return state, perclos, closed_for, phone_for


def load_cascades():
    # Once projeyle gelen kopyayi kullan (OpenCV 5 pip paketi cascade dosyasi icermiyor)
    here = Path(__file__).parent / "cascades"
    base = getattr(getattr(cv2, "data", None), "haarcascades", "")
    def get(name):
        for d in (str(here) + os.sep, base):
            c = cv2.CascadeClassifier(d + name)
            if not c.empty():
                return c
        return cv2.CascadeClassifier()
    face, eye = get("haarcascade_frontalface_default.xml"), get("haarcascade_eye.xml")
    if face.empty():
        raise SystemExit("Haar cascade yuklenemedi: cascades/ klasoru projede olmali.")
    return face, eye


def infer(model, x):
    """model.predict her cagrida yavas; dogrudan cagri ~3-5x daha hizli."""
    return keras.ops.convert_to_numpy(model(x, training=False))


def prep(crop, size):
    crop = cv2.cvtColor(cv2.resize(crop, (size, size)), cv2.COLOR_BGR2RGB)
    return crop.astype(np.float32)[None]


class RegionFinder:
    """Yuz/goz/agiz bolgelerini bulur. Goz kutulari HER ZAMAN ayni yontemle (sabit boyutlu,
    kisiye gore ogrenilen konum) kesilir; Haar goz dedektoru sadece konumu ogrenmek icin kullanilir.
    Boylece acik ve kapali gozler ayni sekilde kirpilir (model kutu bicimini ogrenmez)."""

    def __init__(self, face_cas, eye_cas):
        self.face_cas, self.eye_cas = face_cas, eye_cas
        self.lx, self.rx, self.cy = 0.33, 0.67, 0.40      # goz merkezleri (yuz kutusuna oran)
        self.ew, self.eh = 0.30, 0.22                      # goz kutusu boyutu (yuz kutusuna oran)
        self.n_learn = 0

    def _learn(self, gray, x, y, w, h):
        if self.eye_cas.empty():
            return
        upper = gray[y:y + int(h * 0.6), x:x + w]
        eyes = self.eye_cas.detectMultiScale(upper, 1.1, 5, minSize=(w // 8, w // 8))
        c = sorted([((ex + ew / 2) / w, (ey + eh / 2) / h) for ex, ey, ew, eh in eyes])
        for i in range(len(c) - 1):
            (x1, y1), (x2, y2) = c[i], c[i + 1]
            if x1 < 0.5 < x2 and abs(y1 - y2) < 0.08 and 0.25 < (y1 + y2) / 2 < 0.55 and 0.2 < x2 - x1 < 0.6:
                a = 0.5 if self.n_learn == 0 else 0.08
                self.lx += a * (x1 - self.lx)
                self.rx += a * (x2 - self.rx)
                self.cy += a * ((y1 + y2) / 2 - self.cy)
                self.n_learn += 1
                return

    def find(self, frame):
        """Donus: (yuz, goz_kutulari, agiz_kutusu) veya None."""
        gray = cv2.equalizeHist(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
        faces = self.face_cas.detectMultiScale(gray, 1.2, 5, minSize=(80, 80))
        if len(faces) == 0:
            return None
        x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
        self._learn(gray, x, y, w, h)
        bw, bh = int(w * self.ew), int(h * self.eh)
        boxes = [(x + int(w * cx) - bw // 2, y + int(h * self.cy) - bh // 2, bw, bh)
                 for cx in (self.lx, self.rx)]
        mouth = (x + int(w * 0.2), y + int(h * 0.62), int(w * 0.6), int(h * 0.36))
        return (x, y, w, h), boxes, mouth


def analyze(frame, finder, eye_model, size):
    """Donus: (yuz, p_goz_kapali, goz_kutulari) veya None."""
    reg = finder.find(frame)
    if reg is None:
        return None
    face, boxes, _mouth = reg
    crops = [prep(frame[max(by, 0):by + bh, max(bx, 0):bx + bw], size)
             for bx, by, bw, bh in boxes if frame[max(by, 0):by + bh, max(bx, 0):bx + bw].size]
    p_eye = float(np.mean(infer(eye_model, np.concatenate(crops))[:, CLOSED_IDX])) if crops else 0.0
    return face, p_eye, boxes


COCO_CELL_PHONE = 67


class PhoneDetector:
    """Onceden egitilmis YOLO (CNN tabanli nesne dedektoru) ile 'cell phone' arar.
    Her `every` karede bir calisir, sonucu kisa sure tutar (titremeyi onler)."""

    def __init__(self, weights="yolo11n.pt", conf=0.30, imgsz=320, every=2, hold=0.2):
        from ultralytics import YOLO
        self.model = YOLO(weights)
        self.conf, self.imgsz, self.every, self.hold = conf, imgsz, every, hold
        self.boxes, self.confs, self.last_seen = [], [], -1e9
        self.model.predict(np.zeros((imgsz, imgsz, 3), np.uint8), imgsz=imgsz, verbose=False)  # isinma

    def detect(self, frame):
        r = self.model.predict(frame, classes=[COCO_CELL_PHONE], conf=self.conf,
                               imgsz=self.imgsz, verbose=False)[0]
        return [tuple(int(v) for v in b) for b in r.boxes.xyxy.tolist()], [float(c) for c in r.boxes.conf.tolist()]

    def update(self, frame, n, t, face):
        """Donus: (telefon_var_mi, kutular, en_yuksek_guven)."""
        if n % self.every == 0:
            self.boxes, self.confs = self.detect(frame)
            if self.boxes:                      # kadrajda herhangi bir yerde telefon = uyari
                self.last_seen = t
        present = (t - self.last_seen) < self.hold
        return present, self.boxes, (max(self.confs) if self.confs else 0.0)


def near_face(box, face):
    """Telefon yuzun yakininda mi? (kulak, yanak, yuzun onu, gogus hizasi). Yuz yoksa: asagi bakiyor say."""
    if face is None:
        return True
    x0, y0, x1, y1 = box
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    fx, fy, fw, fh = face
    return fx - 1.2 * fw <= cx <= fx + 2.2 * fw and fy - 0.6 * fh <= cy <= fy + 2.8 * fh


_beeping = False


def beep():
    """Alarmi arka planda cal: ana dongu durmaz, durum degisince gecikme olmaz."""
    global _beeping
    if _beeping:
        return
    _beeping = True

    def _run():
        global _beeping
        try:
            import winsound
            winsound.Beep(1200, 120)
        except Exception:
            print("\a", end="", flush=True)
        finally:
            _beeping = False

    import threading
    threading.Thread(target=_run, daemon=True).start()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="0", help="0 = webcam, ya da video dosyasi")
    ap.add_argument("--eye-model", default="results/eye_model.keras")
    ap.add_argument("--eye-thr", type=float, default=0.4, help="goz kapali esigi")
    ap.add_argument("--closed-secs", type=float, default=0.35, help="goz bu kadar sn kapali kalirsa UYKULU yaz (goz kirpmayi eler)")
    ap.add_argument("--alarm-secs", type=float, default=1.0, help="goz bu kadar sn kapali kalirsa alarm cal")
    ap.add_argument("--no-phone", action="store_true", help="telefon tespitini kapat")
    ap.add_argument("--yolo", default="yolo11n.pt", help="telefon icin YOLO agirligi (ilk seferde indirilir)")
    ap.add_argument("--phone-conf", type=float, default=0.30, help="telefon guven esigi")
    ap.add_argument("--phone-secs", type=float, default=0.1, help="telefon bu kadar sn gorulurse alarm (0.1 = hemen)")
    ap.add_argument("--label", default="", help="kendi testiniz icin gercek durum: uyanik/uykulu/telefon")
    ap.add_argument("--log", default="", help="kare tahminlerini bu CSV'ye yaz")
    ap.add_argument("--no-window", action="store_true", help="pencere acma (test icin)")
    ap.add_argument("--max-frames", type=int, default=0)
    args = ap.parse_args()

    eye_model = keras.saving.load_model(args.eye_model)
    size = eye_model.input_shape[1]
    finder = RegionFinder(*load_cascades())

    phone = None
    if not args.no_phone:
        try:
            phone = PhoneDetector(args.yolo, conf=args.phone_conf)
        except Exception as e:  # ultralytics yok / agirlik inemedi
            print(f"UYARI: telefon dedektoru acilamadi ({e}). Telefon tespiti kapali.")

    src = int(args.source) if args.source.isdigit() else args.source
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise SystemExit("Kamera/video acilamadi.")
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    sm = StateMachine(closed_secs=args.closed_secs, phone_secs=args.phone_secs)
    hist_eye = deque(maxlen=3)
    eye_closed_now = False
    log = None
    if args.log:
        new = not Path(args.log).exists()
        log = open(args.log, "a", newline="", encoding="utf-8")
        wr = csv.writer(log)
        if new:
            wr.writerow(["zaman", "gercek", "tahmin_kare", "tahmin_zamansal", "p_goz_kapali", "p_telefon"])
    t_last_beep, n, fps, t_fps = 0.0, 0, 0.0, time.time()
    colors = {"UYANIK": (0, 180, 0), "TELEFON": (0, 0, 255), "UYKULU": (0, 0, 255)}

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        n += 1
        t = time.time()
        if n % 10 == 0:
            fps, t_fps = 10 / max(t - t_fps, 1e-6), t

        res = analyze(frame, finder, eye_model, size)
        face = res[0] if res else None
        closed, p_eye, ebox = False, 0.0, []
        if res is None:
            eye_closed_now = False
        if res:
            (_, p_eye, ebox) = res
            hist_eye.append(p_eye)
            med = float(np.median(hist_eye))
            # kapanma: son 3 karenin medyani; acilma: aninda (ham deger esigin altina inince)
            if eye_closed_now:      # histerezis: acik demek icin esigin 0.10 altina inmeli (titremeyi onler)
                eye_closed_now = p_eye >= args.eye_thr - 0.10
            else:
                eye_closed_now = med >= args.eye_thr and p_eye >= args.eye_thr
            closed = eye_closed_now
            p_eye = med
        phone_now, pboxes, p_phone = (phone.update(frame, n, t, face) if phone else (False, [], 0.0))

        state, perclos, closed_for, phone_for = sm.update(t, closed, phone_now)
        if res is None and not phone_now:
            state = "YUZ YOK"
        frame_state = "telefon" if state == "TELEFON" else ("uykulu" if closed else "uyanik")
        if res is None and not phone_now:
            frame_state = "yuz_yok"

        # alarm: gozler alarm-secs kapali ya da telefon kullaniliyor
        alarm = (state == "UYKULU" and closed_for >= args.alarm_secs) or state == "TELEFON"
        if alarm and t - t_last_beep > 0.4:
            beep()
            t_last_beep = t

        if log and frame_state != "yuz_yok":
            wr.writerow([f"{t:.2f}", args.label, frame_state, state.lower(), f"{p_eye:.3f}", f"{p_phone:.3f}"])

        if not args.no_window:
            col = colors.get(state, (255, 255, 255))
            if res:
                x, y, w, h = face
                cv2.rectangle(frame, (x, y), (x + w, y + h), col, 2)
                for bx, by, bw, bh in ebox:
                    cv2.rectangle(frame, (bx, by), (bx + bw, by + bh), (255, 200, 0), 1)
            for (x0, y0, x1, y1), c in zip(pboxes, phone.confs if phone else []):
                cv2.rectangle(frame, (x0, y0), (x1, y1), (200, 0, 200), 2)
                cv2.putText(frame, f"telefon {c:.2f}", (x0, max(y0 - 8, 12)), cv2.FONT_HERSHEY_SIMPLEX,
                            0.6, (200, 0, 200), 2)
            cv2.putText(frame, state, (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.2, col, 3)
            cv2.putText(frame, f"esik: goz={args.eye_thr:.2f} (a/z)  telefon={args.phone_conf:.2f} (s/x)",
                        (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
            cv2.putText(frame, f"{fps:.0f}fps goz_kapali={p_eye:.2f} telefon={p_phone:.2f} PERCLOS={perclos:.2f}",
                        (10, frame.shape[0] - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            cv2.imshow("Uyku ve Telefon Tespiti (q: cikis)", frame)
            k = cv2.waitKey(1) & 0xFF
            if k == ord("q"):
                break
            elif k == ord("a"):
                args.eye_thr = min(args.eye_thr + 0.05, 0.95)
            elif k == ord("z"):
                args.eye_thr = max(args.eye_thr - 0.05, 0.05)
            elif k in (ord("s"), ord("x")) and phone:
                phone.conf = float(np.clip(phone.conf + (0.05 if k == ord("s") else -0.05), 0.05, 0.95))
                args.phone_conf = phone.conf
        if args.max_frames and n >= args.max_frames:
            break
    cap.release()
    cv2.destroyAllWindows()
    if log:
        log.close()
    print(f"{n} kare islendi.")


if __name__ == "__main__":
    main()
