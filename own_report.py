"""
Kendi test kayitlarinizi (demo.py --label ... --log kendi_test.csv) degerlendirir.

Kullanim:
  py own_report.py kendi_test.csv
Ciktisi: gercek durum bazinda dogruluk + karisiklik tablosu (kare bazli).
"""
import csv
import sys
from collections import Counter, defaultdict

LABELS = ["uyanik", "uykulu", "esneme"]


def main(path):
    conf = defaultdict(Counter)
    with open(path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["gercek"]:
                conf[r["gercek"]][r["tahmin_kare"]] += 1
    if not conf:
        raise SystemExit("Etiketli kayit yok. demo.py'yi --label ile calistirin.")

    print(f"{'gercek \\ tahmin':<18}" + "".join(f"{l:>10}" for l in LABELS) + f"{'toplam':>10}{'dogruluk':>11}")
    tot_ok = tot = 0
    for g in LABELS:
        if g not in conf:
            continue
        n = sum(conf[g].values())
        ok = conf[g][g]
        tot_ok += ok
        tot += n
        print(f"{g:<18}" + "".join(f"{conf[g][l]:>10}" for l in LABELS) + f"{n:>10}{ok / n:>11.1%}")
    print(f"\nGenel kare dogrulugu: {tot_ok / tot:.1%}  ({tot} kare)")
    if "uykulu" in conf:
        n = sum(conf["uykulu"].values())
        print(f"Uykulu recall (kacirmama orani): {conf['uykulu']['uykulu'] / n:.1%}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("Kullanim: py own_report.py kendi_test.csv")
    main(sys.argv[1])
