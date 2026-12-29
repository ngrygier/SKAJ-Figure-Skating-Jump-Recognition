"""Trening modelu 3D CNN (domyślnie Deeper3DCNN) i ocena na wybranym zbiorze.

Użycie:
    python scripts/train.py train [--model Deeper3DCNN] [--balance undersample]
                                  [--frames 16 --size 112] [--resume] [--time-limit-h 11]
    python scripts/train.py evaluate --split val
    python scripts/train.py evaluate --split test   # raz, na koniec, po wyborze ustawień

train: uczy na train, po każdej epoce liczy stratę, accuracy, balanced accuracy
i macro-F1 na val. Zapisuje w folderze przebiegu (--runs-dir/--run-name):
    config.json   ustawienia przebiegu
    history.csv   metryki po każdej epoce
    curves.png    wykresy strata / accuracy / macro-F1 (odświeżane co epokę)
    last.pt       stan po ostatniej epoce (do --resume)
    best.pt       model z najlepszym macro-F1 na val
Macro-F1 wybiera najlepszą epokę, bo klasy są niezrównoważone (toe_loop ma ok.
2,6 razy więcej klipów niż salchow) i samo accuracy premiuje częste klasy.

Wyrównanie klas (--balance): undersample (domyślnie) daje w każdej epoce tyle klipów
z każdej klasy, ile ma najmniej liczna (liczniejsze klasy losują inny podzbiór
w każdej epoce, bez powtórzeń); none zostawia proporcje z danych.
Dotyczy tylko train, val i test oceniamy na naturalnym rozkładzie klas.
Early stopping: trening kończy się, gdy val macro-F1 nie poprawi się przez
--patience kolejnych epok (domyślnie 8, przy maksymalnie --epochs 50).

evaluate: wczytuje best.pt i zapisuje metrics_<split>.json (metryki, raport
dla klas, macierz pomyłek) oraz confusion_<split>.png.

Domyślne wartości pochodzą ze zmiennych środowiskowych:
    SKATING_PREPROCESSED_DIR  folder z index.csv, stats.json i plikami .npy
    SKATING_RUNS_DIR          folder na przebiegi (domyślnie runs)
"""

import argparse
import csv
import json
import os
import random
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # zapis do plików, bez okna (Colab, serwer)
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, classification_report, confusion_matrix, f1_score,
)
from torch.utils.data import DataLoader

from audit_and_split import CLASSES
from dataset import BalancedClassSampler, ClipDataset, load_stats
from models import MODELS

HISTORY_FIELDS = [
    "epoch", "lr", "train_loss", "train_acc", "val_loss", "val_acc", "val_balanced_acc",
    "val_macro_f1", "seconds",
]
# Ustawienia, które muszą się zgadzać przy --resume (reszta, np. epochs, może się zmienić).
RESUME_KEYS = [
    "model", "balance", "preprocessed_dir", "frames", "size", "batch_size", "lr",
    "weight_decay", "dropout", "class_weights", "seed", "amp", "preprocessing",
]
# Przebiegi sprzed dodania --model i --balance nie mają tych kluczy w config.json.
LEGACY_CONFIG = {"model": "Baseline3DCNN", "balance": "none"}
TRAIN_COLOR, VAL_COLOR = "#257de0", "#f47230"


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    print("UWAGA: brak GPU, trening na CPU będzie bardzo wolny "
          "(w Colabie: Środowisko wykonawcze -> Zmień typ środowiska -> GPU).")
    return torch.device("cpu")


def make_loader(dataset, batch_size, shuffle, workers, device, seed=0, sampler=None):
    """sampler (np. BalancedClassSampler) sam ustala kolejność, wtedy shuffle musi być False."""
    return DataLoader(
        dataset, batch_size=batch_size, shuffle=shuffle, sampler=sampler, num_workers=workers,
        pin_memory=device.type == "cuda", persistent_workers=workers > 0,
        generator=torch.Generator().manual_seed(seed) if shuffle else None,
    )


def train_epoch(model, loader, criterion, optimizer, scaler, device, amp):
    """Jedna epoka treningu. Accuracy liczone w trakcie (z dropoutem, na zmieniających się wagach)."""
    model.train()
    total_loss, correct, seen = 0.0, 0, 0
    for clips, labels in loader:
        clips = clips.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
            logits = model(clips)
            loss = criterion(logits, labels)
        if not torch.isfinite(loss):
            raise RuntimeError(f"Strata = {loss.item()}; zmniejsz --lr albo wyłącz --amp.")
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        total_loss += loss.item() * labels.size(0)
        correct += (logits.argmax(1) == labels).sum().item()
        seen += labels.size(0)
    return total_loss / seen, correct / seen


@torch.no_grad()
def predict(model, loader, criterion, device, amp):
    """Zwraca (średnia strata, prawdziwe klasy, przewidziane klasy, prawdopodobieństwa)."""
    model.eval()
    total_loss, targets, probabilities = 0.0, [], []
    for clips, labels in loader:
        clips = clips.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
            logits = model(clips)
        total_loss += criterion(logits.float(), labels).item() * labels.size(0)
        targets.append(labels.cpu())
        probabilities.append(torch.softmax(logits.float(), dim=1).cpu())
    targets = torch.cat(targets).numpy()
    probabilities = torch.cat(probabilities).numpy()
    return total_loss / len(targets), targets, probabilities.argmax(1), probabilities


def summary_metrics(targets, predictions):
    return {
        "acc": accuracy_score(targets, predictions),
        "balanced_acc": balanced_accuracy_score(targets, predictions),
        "macro_f1": f1_score(targets, predictions, average="macro", zero_division=0),
    }


def write_history(path, history):
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=HISTORY_FIELDS)
        writer.writeheader()
        writer.writerows(history)


def plot_history(history, path):
    """Trzy wykresy obok siebie: strata, accuracy, macro-F1 (train i val po epokach)."""
    epochs = [int(row["epoch"]) for row in history]
    column = lambda name: [float(row[name]) for row in history]
    panels = [
        ("Strata (cross-entropy)", "train_loss", "val_loss"),
        ("Accuracy", "train_acc", "val_acc"),
        ("Macro-F1 (val)", None, "val_macro_f1"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2), constrained_layout=True)
    for ax, (title, train_key, val_key) in zip(axes, panels):
        if train_key:
            ax.plot(epochs, column(train_key), color=TRAIN_COLOR, linewidth=2,
                    marker="o", markersize=4, label="train (w trakcie epoki, z dropoutem)")
        ax.plot(epochs, column(val_key), color=VAL_COLOR, linewidth=2,
                marker="o", markersize=4, label="val")
        if val_key != "val_loss":
            title += f"   max val: {max(column(val_key)):.3f}"
            ax.set_ylim(0, 1.02)
        ax.set_title(title, loc="left", fontsize=11)
        ax.set_xlabel("epoka")
        ax.grid(axis="y", color="#e5e5e5", linewidth=0.8)
        ax.spines[["top", "right"]].set_visible(False)
        ax.xaxis.get_major_locator().set_params(integer=True)
    axes[0].legend(frameon=False)
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_confusion(matrix, path, title):
    """Macierz pomyłek: kolor i liczba w % wiersza (recall klasy), w nawiasie liczba klipów."""
    row_sums = matrix.sum(axis=1, keepdims=True)
    share = np.divide(matrix, row_sums, out=np.zeros(matrix.shape), where=row_sums > 0)
    fig, ax = plt.subplots(figsize=(7.5, 6.5), constrained_layout=True)
    image = ax.imshow(share, cmap="Blues", vmin=0, vmax=1)
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            ax.text(j, i, f"{share[i, j]:.0%}\n({matrix[i, j]})", ha="center", va="center",
                    fontsize=9, color="white" if share[i, j] > 0.55 else "#191919")
    ax.set_xticks(range(len(CLASSES)), CLASSES, rotation=30, ha="right")
    ax.set_yticks(range(len(CLASSES)), CLASSES)
    ax.set_xlabel("przewidziana klasa")
    ax.set_ylabel("prawdziwa klasa")
    ax.set_title(title, loc="left", fontsize=11)
    fig.colorbar(image, ax=ax, fraction=0.046, label="udział w wierszu")
    fig.savefig(path, dpi=120)
    plt.close(fig)


def read_preprocess_config(preprocessed_dir):
    """Ustawienia preprocessingu klatek; przy --resume chronią przed dokończeniem
    przebiegu na klatkach przygotowanych inaczej (np. inne okno czasowe)."""
    path = Path(preprocessed_dir) / "preprocess_config.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def build_config(args):
    return {
        "model": args.model, "balance": args.balance,
        "preprocessed_dir": str(args.preprocessed_dir),
        "preprocessing": read_preprocess_config(args.preprocessed_dir),
        "frames": args.frames, "size": args.size, "epochs": args.epochs,
        "batch_size": args.batch_size, "lr": args.lr, "weight_decay": args.weight_decay,
        "dropout": args.dropout, "patience": args.patience,
        "class_weights": args.class_weights, "seed": args.seed, "amp": args.amp,
        "workers": args.workers, "classes": list(CLASSES),
    }


def run_train(args):
    run_dir = args.runs_dir / args.run_name
    config = build_config(args)
    last_path, best_path = run_dir / "last.pt", run_dir / "best.pt"

    if args.resume:
        if not last_path.exists():
            raise SystemExit(f"Brak {last_path}, nie ma czego wznawiać.")
        saved = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
        saved_value = lambda key: saved.get(key, LEGACY_CONFIG.get(key))
        changed = {key: (saved_value(key), config[key]) for key in RESUME_KEYS
                   if saved_value(key) != config[key]}
        if changed:
            raise SystemExit(f"Inne ustawienia niż w zapisanym przebiegu (zapisane, obecne): {changed}")
    # Sam config.json bez checkpointów zostaje po próbie przerwanej przed końcem
    # pierwszej epoki; nie ma w nim wyników, więc można zacząć od nowa.
    elif (last_path.exists() or best_path.exists()) and not args.overwrite:
        raise SystemExit(f"Przebieg {run_dir} już istnieje. Użyj --resume, --overwrite "
                         "albo innego --run-name.")
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    set_seed(args.seed)
    device = get_device()
    amp = args.amp and device.type == "cuda"
    mean, std = load_stats(args.preprocessed_dir)
    train_set = ClipDataset(args.preprocessed_dir, "train", mean, std, args.frames, args.size)
    val_set = ClipDataset(args.preprocessed_dir, "val", mean, std, args.frames, args.size)
    sampler = None
    if args.balance != "none":
        sampler = BalancedClassSampler(train_set.labels, args.seed)
    train_loader = make_loader(train_set, args.batch_size, sampler is None, args.workers, device,
                               args.seed, sampler)
    val_loader = make_loader(val_set, args.batch_size, False, args.workers, device)

    sample, _ = train_set[0]
    print(f"Urządzenie: {device}, AMP: {amp}")
    print(f"Klipy train: {len(train_set)}, val: {len(val_set)}")
    print("Klipy train w klasach:", dict(zip(CLASSES, train_set.class_counts().tolist())))
    if sampler is not None:
        print(f"Wyrównanie klas ({args.balance}): {sampler.per_class} klipów z każdej klasy, "
              f"{len(sampler)} na epokę")
    print(f"Batch (tensor 5D N, C, T, H, W): {(args.batch_size, *sample.shape)}")

    model = MODELS[args.model](len(CLASSES), dropout=args.dropout).to(device)
    print(f"Model {args.model}, parametry: {sum(p.numel() for p in model.parameters()):,}")
    weights = None
    if args.class_weights:
        # Waga odwrotnie proporcjonalna do liczby klipów klasy w train, średnio 1.
        counts = train_set.class_counts()
        weights = torch.tensor(counts.sum() / (len(counts) * counts), dtype=torch.float32)
        print("Wagi klas:", dict(zip(CLASSES, weights.numpy().round(3).tolist())))
        weights = weights.to(device)
    criterion = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scaler = torch.amp.GradScaler(device.type, enabled=amp)

    start_epoch, history, best_f1, stale = 1, [], -1.0, 0
    if args.resume:
        state = torch.load(last_path, map_location=device)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scaler.load_state_dict(state["scaler"])
        start_epoch, history = state["epoch"] + 1, state["history"]
        best_f1, stale = state["best_f1"], state["stale"]
        print(f"Wznawiam od epoki {start_epoch} (najlepsze val macro-F1: {best_f1:.4f})")

    session_started = time.time()
    for epoch in range(start_epoch, args.epochs + 1):
        if stale >= args.patience:
            print(f"Brak poprawy val macro-F1 przez {args.patience} epok, koniec treningu.")
            break
        if args.time_limit_h is not None and epoch > start_epoch:
            # Kończymy przed limitem sesji (Kaggle, Colab), żeby nie przerwać zapisu w połowie epoki.
            elapsed = time.time() - session_started
            per_epoch = elapsed / (epoch - start_epoch)
            if elapsed + per_epoch > args.time_limit_h * 3600:
                print(f"Następna epoka przekroczyłaby limit {args.time_limit_h} h, przerywam. "
                      "Dalszy trening: ta sama komenda z --resume.")
                break
        started = time.time()
        if sampler is not None:
            sampler.set_epoch(epoch)
        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, scaler,
                                            device, amp)
        val_loss, targets, predictions, _ = predict(model, val_loader, criterion, device, amp)
        val = summary_metrics(targets, predictions)
        row = {
            "epoch": epoch, "lr": optimizer.param_groups[0]["lr"],
            "train_loss": round(train_loss, 5), "train_acc": round(train_acc, 5),
            "val_loss": round(val_loss, 5), "val_acc": round(val["acc"], 5),
            "val_balanced_acc": round(val["balanced_acc"], 5),
            "val_macro_f1": round(val["macro_f1"], 5), "seconds": round(time.time() - started, 1),
        }
        history.append(row)
        print(f"Epoka {epoch}/{args.epochs}: strata {train_loss:.4f}/{val_loss:.4f} "
              f"(train/val), acc {train_acc:.3f}/{val['acc']:.3f}, "
              f"val macro-F1 {val['macro_f1']:.3f}, {row['seconds']} s", flush=True)

        if val["macro_f1"] > best_f1:
            best_f1, stale = val["macro_f1"], 0
            torch.save({"model": model.state_dict(), "epoch": epoch, "config": config}, best_path)
        else:
            stale += 1
        torch.save({
            "model": model.state_dict(), "optimizer": optimizer.state_dict(),
            "scaler": scaler.state_dict(), "epoch": epoch, "history": history,
            "best_f1": best_f1, "stale": stale,
        }, last_path)
        write_history(run_dir / "history.csv", history)
        plot_history(history, run_dir / "curves.png")

    if history:
        best = max(history, key=lambda r: float(r["val_macro_f1"]))
        print(f"\nNajlepsza epoka {best['epoch']}: val macro-F1 {best['val_macro_f1']}, "
              f"acc {best['val_acc']}, balanced acc {best['val_balanced_acc']}")
    print(f"Wyniki: {run_dir}")


def run_evaluate(args):
    run_dir = args.runs_dir / args.run_name
    best_path = run_dir / "best.pt"
    if not best_path.exists():
        raise SystemExit(f"Brak {best_path}. Najpierw uruchom trening.")
    out_json = run_dir / f"metrics_{args.split}.json"
    if out_json.exists() and not args.overwrite:
        raise SystemExit(f"{out_json} już istnieje. Użyj --overwrite, aby go zastąpić.")

    device = get_device()
    state = torch.load(best_path, map_location=device)
    config = state["config"]
    amp = config["amp"] and device.type == "cuda"
    # Folder z danymi może być w innej sesji Colaba gdzie indziej niż przy treningu.
    data_dir = args.preprocessed_dir or config["preprocessed_dir"]
    mean, std = load_stats(data_dir)
    dataset = ClipDataset(data_dir, args.split, mean, std,
                          config["frames"], config["size"])
    loader = make_loader(dataset, config["batch_size"], False, args.workers, device)
    model_name = config.get("model", LEGACY_CONFIG["model"])
    model = MODELS[model_name](len(CLASSES), dropout=config["dropout"]).to(device)
    model.load_state_dict(state["model"])

    loss, targets, predictions, _ = predict(model, loader, nn.CrossEntropyLoss(), device, amp)
    matrix = confusion_matrix(targets, predictions, labels=range(len(CLASSES)))
    metrics = {key: round(value, 5) for key, value in summary_metrics(targets, predictions).items()}
    report = classification_report(targets, predictions, labels=range(len(CLASSES)),
                                   target_names=CLASSES, zero_division=0, output_dict=True)
    result = {
        "split": args.split, "checkpoint_epoch": state["epoch"], "clips": len(targets),
        "loss_unweighted": round(loss, 5), **metrics,
        "per_class": report, "confusion_matrix": matrix.tolist(), "classes": list(CLASSES),
    }
    out_json.write_text(json.dumps(result, indent=2), encoding="utf-8")
    plot_confusion(matrix, run_dir / f"confusion_{args.split}.png",
                   f"Macierz pomyłek: {args.split}, epoka {state['epoch']}, "
                   f"macro-F1 {metrics['macro_f1']:.3f}")

    print(classification_report(targets, predictions, labels=range(len(CLASSES)),
                                target_names=CLASSES, zero_division=0, digits=3))
    print(f"Balanced accuracy: {metrics['balanced_acc']:.3f}")
    print(f"Zapisano: {out_json}, {run_dir / f'confusion_{args.split}.png'}")


def parse_args():
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--runs-dir", type=Path,
                        default=Path(os.environ.get("SKATING_RUNS_DIR", "runs")),
                        help="folder na przebiegi (domyślnie SKATING_RUNS_DIR albo runs)")
    common.add_argument("--run-name", default="deeper3dcnn", help="nazwa podfolderu przebiegu")
    common.add_argument("--workers", type=int, default=2, help="procesy wczytujące dane")
    common.add_argument("--overwrite", action="store_true", help="zastąp istniejące wyniki")

    parser = argparse.ArgumentParser(description="Trening i ocena modelu 3D CNN")
    commands = parser.add_subparsers(dest="command", required=True)

    train = commands.add_parser("train", parents=[common], help="trenuj model")
    train.add_argument("--preprocessed-dir", type=Path,
                       default=os.environ.get("SKATING_PREPROCESSED_DIR"),
                       help="folder z index.csv i stats.json (domyślnie SKATING_PREPROCESSED_DIR)")
    train.add_argument("--frames", type=int, help="liczba klatek (domyślnie jak w preprocessingu)")
    train.add_argument("--size", type=int, help="bok klatki (domyślnie jak w preprocessingu)")
    train.add_argument("--model", choices=sorted(MODELS), default="Deeper3DCNN")
    train.add_argument("--balance", choices=("undersample", "none"), default="undersample",
                       help="wyrównanie liczby klipów klas w każdej epoce treningu")
    train.add_argument("--epochs", type=int, default=50,
                       help="maksymalna liczba epok (early stopping może skończyć wcześniej)")
    train.add_argument("--batch-size", type=int, default=8)
    train.add_argument("--lr", type=float, default=1e-3)
    train.add_argument("--weight-decay", type=float, default=1e-4)
    train.add_argument("--dropout", type=float, default=0.3)
    train.add_argument("--patience", type=int, default=8,
                       help="epoki bez poprawy val macro-F1 przed zatrzymaniem")
    train.add_argument("--class-weights", action="store_true",
                       help="ważenie straty odwrotnie do liczności klas")
    train.add_argument("--no-amp", dest="amp", action="store_false",
                       help="wyłącz mieszaną precyzję (float16) na GPU")
    train.add_argument("--seed", type=int, default=42)
    train.add_argument("--resume", action="store_true", help="kontynuuj z last.pt")
    train.add_argument("--time-limit-h", type=float,
                       help="zakończ przed epoką, która przekroczyłaby ten czas (w godzinach)")
    train.set_defaults(run=run_train)

    evaluate = commands.add_parser("evaluate", parents=[common], help="oceń best.pt")
    evaluate.add_argument("--preprocessed-dir", type=Path,
                          help="folder z danymi (domyślnie ten z treningu)")
    evaluate.add_argument("--split", choices=("train", "val", "test"), default="val")
    evaluate.set_defaults(run=run_evaluate)

    args = parser.parse_args()
    if args.command == "train":
        if args.preprocessed_dir is None:
            parser.error("Podaj --preprocessed-dir albo ustaw SKATING_PREPROCESSED_DIR.")
        args.preprocessed_dir = Path(args.preprocessed_dir)
        if any(value is not None and value < 1 for value in (args.frames, args.size)):
            parser.error("--frames i --size muszą być dodatnie.")
        if args.time_limit_h is not None and args.time_limit_h <= 0:
            parser.error("--time-limit-h musi być dodatnie.")
        if args.class_weights and args.balance != "none":
            # Oba sposoby kompensują tę samą nierównowagę; razem faworyzowałyby rzadkie klasy.
            parser.error("--class-weights łącz tylko z --balance none.")
    return args


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    arguments = parse_args()
    arguments.run(arguments)
