"""
CNN tabanli uyku/yorgunluk tespiti - egitim ve deney scripti.

Iki ayri CNN egitir:
  * goz modeli   : Open (acik) / Closed (kapali)
  * agiz modeli  : no_yawn / yawn (esneme)
Her biri icin ders konularina uygun deney tablosu uretir:
  optimizer (SGD/RMSProp/Adam), Dropout, Data Augmentation, L2, Early Stopping,
  sifirdan CNN ve MobileNetV2 (transfer learning).

Kullanim:
  py train.py --data data                # tam deney (CPU'da ~30-60 dk)
  py train.py --data data --quick        # hizli deneme (birkac dakika)
  py train.py --data data --task eye     # sadece goz
"""
import argparse
import csv
import os
import time
from pathlib import Path

# PC'de TensorFlow yok, Keras'i PyTorch ile calistiriyoruz (disaridan ezilebilir).
os.environ.setdefault("KERAS_BACKEND", "torch")

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight

import keras
from keras import layers, regularizers

SEED = 42
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp"}

TASKS = {
    # gorev: (sinif klasorleri [indeks sirasi], riskli sinif adi)
    "eye": (["Open", "Closed"], "Closed"),
    "mouth": (["no_yawn", "yawn"], "yawn"),
}


# --------------------------------------------------------------------------
# Veri
# --------------------------------------------------------------------------
def find_class_dirs(root: Path, cls: str):
    """root altinda adi cls olan klasorleri (buyuk/kucuk harf fark etmez) bulur."""
    return [p for p in root.rglob("*") if p.is_dir() and p.name.lower() == cls.lower()]


def load_folder(folder: Path, size: int):
    imgs = []
    for f in sorted(folder.iterdir()):
        if f.suffix.lower() in IMG_EXT:
            try:
                im = Image.open(f).convert("RGB").resize((size, size))
                imgs.append(np.asarray(im, dtype=np.uint8))
            except Exception:
                pass
    return imgs


def load_extra(extra: Path, classes, size, holdout=""):
    """Kendi topladiginiz veri: own_data/<kisi>/<sinif>. Her kisinin her sinifi zaman sirasina
    gore %70 egitim / %15 dogrulama / %15 test'e bolunur (ardisik kareler cok benzedigi icin
    rastgele bolmek sizinti yapar). --holdout KISI verilirse o kisinin TUM verisi sadece teste
    gider: model o kisiyi hic gormedi, bu en durust olcumdur."""
    persons = [p for p in sorted(extra.iterdir()) if p.is_dir() and any((p / c).is_dir() for c in classes)]
    if not persons and any((extra / c).is_dir() for c in classes):
        persons = [extra]
    out = {k: ([], []) for k in ("tr", "va", "te")}
    for p in persons:
        for idx, cls in enumerate(classes):
            if not (p / cls).is_dir():
                continue
            imgs = load_folder(p / cls, size)
            n = len(imgs)
            if holdout and p.name == holdout:
                cut = {"tr": [], "va": [], "te": imgs}
            else:
                cut = {"tr": imgs[:int(n * .70)], "va": imgs[int(n * .70):int(n * .85)],
                       "te": [] if holdout else imgs[int(n * .85):]}
            for k, v in cut.items():
                out[k][0].extend(v); out[k][1].extend([idx] * len(v))
    print(f"  kisiler: {[p.name for p in persons]}" + (f"  (teste ayrilan: {holdout})" if holdout else ""))
    f = lambda k: (np.array(out[k][0], dtype=np.uint8).reshape(-1, size, size, 3),
                   np.array(out[k][1], dtype=np.int64))
    return f("tr"), f("va"), f("te")


def load_task(root: Path, classes, size):
    """Donus: (X_train, y_train, X_test, y_test). train/test klasoru yoksa rastgele boler."""
    parts = {"train": ([], []), "test": ([], []), "other": ([], [])}
    for idx, cls in enumerate(classes):
        dirs = find_class_dirs(root, cls)
        if not dirs:
            raise SystemExit(f"'{cls}' klasoru {root} altinda bulunamadi.")
        for d in dirs:
            low = [x.lower() for x in d.parts]
            key = "test" if any(x in ("test", "val", "valid", "validation") for x in low) else \
                  "train" if "train" in low else "other"
            imgs = load_folder(d, size)
            parts[key][0].extend(imgs)
            parts[key][1].extend([idx] * len(imgs))

    def arr(k):
        x, y = parts[k]
        return np.array(x, dtype=np.uint8), np.array(y, dtype=np.int64)

    Xtr, ytr = arr("train")
    Xte, yte = arr("test")
    Xo, yo = arr("other")
    if len(Xo):
        Xtr = np.concatenate([Xtr, Xo]) if len(Xtr) else Xo
        ytr = np.concatenate([ytr, yo]) if len(ytr) else yo
    if len(Xte) == 0:
        Xtr, Xte, ytr, yte = train_test_split(Xtr, ytr, test_size=0.2, stratify=ytr, random_state=SEED)
    return Xtr, ytr, Xte, yte


# --------------------------------------------------------------------------
# Modeller
# --------------------------------------------------------------------------
def augmentation_block():
    return keras.Sequential([
        layers.RandomFlip("horizontal"),
        layers.RandomRotation(0.08),
        layers.RandomZoom(0.1),
        layers.RandomBrightness(0.25, value_range=(0, 255)),
        layers.RandomContrast(0.2),
    ], name="augmentation")


def build_cnn(size, n_classes, dropout, l2, aug):
    reg = regularizers.l2(l2) if l2 > 0 else None
    inp = keras.Input((size, size, 3))
    x = inp
    if aug:
        x = augmentation_block()(x)
    x = layers.Rescaling(1.0 / 255)(x)
    for filters in (32, 64, 128):
        x = layers.Conv2D(filters, 3, padding="same", activation="relu", kernel_regularizer=reg)(x)
        x = layers.MaxPooling2D()(x)
    x = layers.Flatten()(x)
    x = layers.Dense(128, activation="relu", kernel_regularizer=reg)(x)
    if dropout > 0:
        x = layers.Dropout(dropout)(x)
    out = layers.Dense(n_classes, activation="softmax")(x)
    return keras.Model(inp, out, name="cnn_sifirdan")


def build_mobilenet(size, n_classes, dropout, l2, aug, pretrained):
    inp = keras.Input((size, size, 3))
    x = inp
    if aug:
        x = augmentation_block()(x)
    x = layers.Rescaling(1.0 / 127.5, offset=-1)(x)  # MobileNetV2 girdisi [-1, 1]
    base = keras.applications.MobileNetV2(
        input_shape=(size, size, 3), include_top=False,
        weights="imagenet" if pretrained else None)
    base.trainable = False
    x = base(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    if dropout > 0:
        x = layers.Dropout(dropout)(x)
    reg = regularizers.l2(l2) if l2 > 0 else None
    out = layers.Dense(n_classes, activation="softmax", kernel_regularizer=reg)(x)
    return keras.Model(inp, out, name="mobilenetv2_transfer")


def make_optimizer(name):
    if name == "sgd":
        return keras.optimizers.SGD(learning_rate=0.01, momentum=0.9)
    if name == "rmsprop":
        return keras.optimizers.RMSprop(learning_rate=1e-3)
    return keras.optimizers.Adam(learning_rate=1e-3)


# Deney tablosu: ders konularina (optimizer, dropout, augmentation, L2, transfer) karsilik gelir
EXPERIMENTS = [
    dict(name="CNN | Adam (taban)",      model="cnn", opt="adam",    dropout=0.5, aug=True,  l2=0.0),
    dict(name="CNN | SGD",               model="cnn", opt="sgd",     dropout=0.5, aug=True,  l2=0.0),
    dict(name="CNN | RMSProp",           model="cnn", opt="rmsprop", dropout=0.5, aug=True,  l2=0.0),
    dict(name="CNN | Dropout yok",       model="cnn", opt="adam",    dropout=0.0, aug=True,  l2=0.0),
    dict(name="CNN | Augmentation yok",  model="cnn", opt="adam",    dropout=0.5, aug=False, l2=0.0),
    dict(name="CNN | L2=1e-4",           model="cnn", opt="adam",    dropout=0.5, aug=True,  l2=1e-4),
    dict(name="MobileNetV2 | Adam",      model="mobilenet", opt="adam", dropout=0.3, aug=True, l2=0.0),
]


# --------------------------------------------------------------------------
# Egitim ve degerlendirme
# --------------------------------------------------------------------------
def plot_history(h, title, path):
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    ax[0].plot(h.history["loss"], label="loss")
    ax[0].plot(h.history["val_loss"], label="val_loss")
    ax[0].set_title("Kayip (loss)"); ax[0].set_xlabel("epoch"); ax[0].legend()
    ax[1].plot(h.history["accuracy"], label="acc")
    ax[1].plot(h.history["val_accuracy"], label="val_acc")
    ax[1].set_title("Dogruluk (accuracy)"); ax[1].set_xlabel("epoch"); ax[1].legend()
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_confusion(cm, names, title, path):
    fig, ax = plt.subplots(figsize=(4, 3.6))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(names)), names)
    ax.set_yticks(range(len(names)), names)
    ax.set_xlabel("Tahmin"); ax.set_ylabel("Gercek"); ax.set_title(title)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, int(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def run_task(task, data_root, args, out):
    classes, risky = TASKS[task]
    print(f"\n===== GOREV: {task}  siniflar={classes} =====")
    Xtr, ytr, Xte, yte = load_task(data_root, classes, args.size)
    Xtr, Xva, ytr, yva = train_test_split(Xtr, ytr, test_size=0.15, stratify=ytr, random_state=SEED)
    if args.extra:
        (Etr, eytr), (Eva, eyva), (Ete, eyte) = load_extra(Path(args.extra), classes, args.size, args.holdout)
        print(f"kendi veriniz: egitim +{len(Etr)}  dogrulama +{len(Eva)}  test +{len(Ete)}")
        for _ in range(max(args.extra_weight, 1)):  # alan uyumu icin kendi verinizi tekrarla
            Xtr, ytr = np.concatenate([Xtr, Etr]), np.concatenate([ytr, eytr])
        Xva, yva = np.concatenate([Xva, Eva]), np.concatenate([yva, eyva])
        if args.holdout:
            Xte, yte = Ete, eyte          # sadece hic gormedigi kisi uzerinde test
        else:
            Xte, yte = np.concatenate([Xte, Ete]), np.concatenate([yte, eyte])
    print(f"egitim={len(Xtr)}  dogrulama={len(Xva)}  test={len(Xte)}")
    for i, c in enumerate(classes):
        print(f"  {c}: egitim={int((ytr == i).sum())} test={int((yte == i).sum())}")

    cw = compute_class_weight("balanced", classes=np.arange(len(classes)), y=ytr)
    class_weight = {i: float(w) for i, w in enumerate(cw)}
    risky_idx = classes.index(risky)

    exps = EXPERIMENTS[:1] if args.quick else EXPERIMENTS
    rows, best = [], {"val_acc": -1}
    for e in exps:
        keras.utils.set_random_seed(SEED)
        if e["model"] == "cnn":
            model = build_cnn(args.size, len(classes), e["dropout"], e["l2"], e["aug"])
        else:
            model = build_mobilenet(args.size, len(classes), e["dropout"], e["l2"], e["aug"],
                                    pretrained=not args.no_pretrained)
        model.compile(optimizer=make_optimizer(e["opt"]),
                      loss="sparse_categorical_crossentropy", metrics=["accuracy"])
        cb = [keras.callbacks.EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True)]
        t0 = time.time()
        h = model.fit(Xtr, ytr, validation_data=(Xva, yva), epochs=args.epochs,
                      batch_size=args.batch, class_weight=class_weight, callbacks=cb, verbose=2)
        dt = time.time() - t0

        pred = model.predict(Xte, batch_size=64, verbose=0).argmax(1)
        acc = float((pred == yte).mean())
        f1 = float(f1_score(yte, pred, average="macro"))
        cm = confusion_matrix(yte, pred, labels=range(len(classes)))
        tp = cm[risky_idx, risky_idx]
        recall_risky = float(tp / max(cm[risky_idx].sum(), 1))
        val_acc = float(max(h.history["val_accuracy"]))
        rows.append(dict(gorev=task, deney=e["name"], test_dogruluk=round(acc, 4),
                         macro_f1=round(f1, 4), riskli_sinif_recall=round(recall_risky, 4),
                         en_iyi_val_dogruluk=round(val_acc, 4),
                         calisan_epoch=len(h.history["loss"]), sure_sn=round(dt, 1),
                         parametre=model.count_params()))
        print(f"-> {e['name']}: test_acc={acc:.4f} f1={f1:.4f} recall({risky})={recall_risky:.4f}")

        safe = e["name"].replace(" ", "").replace("|", "_").replace("=", "")
        plot_history(h, f"{task} - {e['name']}", out / f"{task}_{safe}_egitim.png")
        if val_acc > best["val_acc"]:  # en iyiyi DOGRULAMA'ya gore sec (test'e gore degil)
            best = dict(val_acc=val_acc, model=model, cm=cm, name=e["name"], pred=pred)

    best["model"].save(out / f"{task}_model.keras")
    plot_confusion(best["cm"], classes, f"{task}: {best['name']}", out / f"{task}_confusion_matrix.png")
    with open(out / f"{task}_rapor.txt", "w", encoding="utf-8") as f:
        f.write(f"En iyi model (dogrulamaya gore): {best['name']}\n\n")
        f.write(classification_report(yte, best["pred"], target_names=classes, digits=4))
    print(f"En iyi: {best['name']}  (model {task}_model.keras olarak kaydedildi)")
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="Veri seti klasoru (icinde train/test veya sinif klasorleri)")
    ap.add_argument("--task", choices=["eye", "mouth", "both"], default="both")
    ap.add_argument("--size", type=int, default=96)
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--quick", action="store_true", help="Sadece ilk deney (Adam), kisa test")
    ap.add_argument("--no-pretrained", action="store_true", help="MobileNetV2 imagenet agirliklarini indirme")
    ap.add_argument("--out", default="results")
    ap.add_argument("--extra", default="", help="kendi topladiginiz veri klasoru (collect.py: own_data)")
    ap.add_argument("--holdout", default="", help="own_data altindaki bu kisiyi sadece teste ayir (en durust test)")
    ap.add_argument("--extra-weight", type=int, default=2, help="kendi verinizi kac kez tekrarla")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(exist_ok=True)
    print("Keras", keras.__version__, "| backend:", keras.backend.backend())
    tasks = ["eye", "mouth"] if args.task == "both" else [args.task]
    all_rows = []
    for t in tasks:
        all_rows += run_task(t, Path(args.data), args, out)

    with open(out / "sonuclar.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        w.writeheader()
        w.writerows(all_rows)
    print("\n=== OZET ===")
    for r in all_rows:
        print(f"{r['gorev']:<6}{r['deney']:<26}acc={r['test_dogruluk']:.3f}  "
              f"f1={r['macro_f1']:.3f}  recall={r['riskli_sinif_recall']:.3f}  epoch={r['calisan_epoch']}")
    print(f"\nTum ciktilar: {out.resolve()}")


if __name__ == "__main__":
    main()
