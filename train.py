"""
Experiments (the report's Experiments and Results section): every model at every
window length.

For each window length, each model is evaluated by 5-fold cross-validation on the
training recordings (whole recordings per fold), then trained on all training
recordings and tested once on the held-out test recordings. The MLP, CNN and LSTM
are trained with several random seeds and their accuracies averaged. The test
recordings and the folds are the same for every window length.

Prints the accuracy tables of the report and writes them to results.csv.

    python train.py hr_dataset
    python train.py hr_dataset --wins 0.75,1.5 --seeds 5
"""
import argparse
import csv

import numpy as np

from models import MODELS, fit_predict
from preprocess import WINDOW_LENGTHS, build_dataset, cv_folds, test_recordings

SEEDED = ("mlp", "cnn", "lstm")         # models whose results depend on the seed


def evaluate(data, is_test, fold, name, seeds):
    """Cross-validated, test and training accuracy of one model, averaged over seeds."""
    y, pool = data["y"], ~is_test
    cv, test, train = [], [], []
    for seed in (seeds if name in SEEDED else seeds[:1]):
        pred, train_acc = np.full(len(y), -1), []
        for k in np.unique(fold[pool]):
            fit, held_out = pool & (fold != k), pool & (fold == k)
            pred[held_out], acc = fit_predict(name, data, fit, held_out, seed)
            train_acc.append(acc)
        cv.append(np.mean(pred[pool] == y[pool]))
        train.append(np.mean(train_acc))
        test_pred, _ = fit_predict(name, data, pool, is_test, seed)
        test.append(np.mean(test_pred == y[is_test]))
    return np.mean(cv), np.mean(test), np.mean(train)


def print_table(title, rows, key, wins):
    print(f"\n{title}")
    print(f"{'window':>8}" + "".join(f"{m:>10}" for m in MODELS))
    for w in wins:
        acc = {r["model"]: r[key] for r in rows if r["window_s"] == w}
        print(f"{w:>6g} s" + "".join(f"{100 * acc[m]:>10.1f}" for m in MODELS))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", nargs="?", default="hr_dataset",
                    help="folder of <recording>_hr.npz exports")
    ap.add_argument("--wins", default=",".join(f"{w:g}" for w in WINDOW_LENGTHS),
                    help="window lengths in seconds")
    ap.add_argument("--seeds", type=int, default=3,
                    help="random seeds for the MLP, CNN and LSTM")
    ap.add_argument("--out", default="results.csv")
    args = ap.parse_args()

    wins = [float(w) for w in args.wins.split(",")]
    data = {w: build_dataset(args.folder, w) for w in wins}

    # The test recordings are drawn from the recordings with 1-s windows (as in the
    # milestone) and kept for every window length; all other recordings are split
    # into 5 folds. Test windows get fold -1.
    ref = data[1.0] if 1.0 in data else build_dataset(args.folder, 1.0)
    test_recs = test_recordings(ref["rec"])
    folds = cv_folds(set().union(*(d["rec"] for d in data.values())) - test_recs)

    rows = []
    for w, d in data.items():
        is_test = np.isin(d["rec"], list(test_recs))
        fold = np.array([folds.get(r, -1) for r in d["rec"]])
        print(f"{w:g} s: {(~is_test).sum()} cross-validation windows, "
              f"{is_test.sum()} test windows")
        for name in MODELS:
            cv, test, train = evaluate(d, is_test, fold, name, range(args.seeds))
            rows.append(dict(window_s=w, model=name, cv_accuracy=cv,
                             test_accuracy=test, train_accuracy=train))

    print_table("Cross-validated accuracy (%)", rows, "cv_accuracy", wins)
    print_table("Held-out test accuracy (%)", rows, "test_accuracy", wins)
    print_table("Training accuracy (%)", rows, "train_accuracy", wins)

    # The configuration chosen by cross-validation: furthest above the majority class.
    majority = {r["window_s"]: r for r in rows if r["model"] == "majority"}
    best = max((r for r in rows if r["model"] != "majority"),
               key=lambda r: r["cv_accuracy"] - majority[r["window_s"]]["cv_accuracy"])
    base = majority[best["window_s"]]
    print(f"\nChosen by cross-validation: {best['model']} at {best['window_s']:g} s "
          f"({100 * best['cv_accuracy']:.1f}% vs {100 * base['cv_accuracy']:.1f}% "
          f"for the majority class); test accuracy {100 * best['test_accuracy']:.1f}% "
          f"vs {100 * base['test_accuracy']:.1f}%")

    with open(args.out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
