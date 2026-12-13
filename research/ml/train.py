#!/usr/bin/env python3
"""Train and validate the setup-quality model, walk-forward by time.

    python3 research/ml/train.py --data /tmp/ml_data.csv --out report_ml.md

The headline is not AUC. It is: on data the model never saw, does it beat
(a) taking every candidate and (b) the simple confluence score, in expectancy
per trade, profit factor and trade count.
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import pandas as pd

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(_HERE, "..")))
sys.path.insert(0, os.path.abspath(os.path.join(_HERE, "..", "..")))

from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: E402
from sklearn.metrics import brier_score_loss, roc_auc_score  # noqa: E402

NUMERIC = ["hour", "weekday", "side", "atr", "atr_ratio", "dist_vwap_atr",
           "vwap_slope_atr", "dist_pdh_atr", "dist_pdl_atr", "htf_above",
           "htf_gap_atr", "range_pos", "swing_hi_dist_atr", "swing_lo_dist_atr",
           "rsi", "rsi_change", "ema_gap_atr", "divergence", "bars_since_pdh",
           "bars_since_pdl", "agreement", "stop_atr"]

MIN_TRAIN = 1500
MIN_TRADES = 30


def metrics(rows: pd.DataFrame) -> dict:
    if rows.empty:
        return {"trades": 0, "win": 0.0, "avg_r": 0.0, "pf": None, "dd": 0.0}
    r = rows["r"].to_numpy()
    wins = r[r > 0]
    losses = r[r <= 0]
    curve = np.cumsum(r)
    peak = np.maximum.accumulate(curve)
    dd = float(np.max(peak - curve)) if len(curve) else 0.0
    return {"trades": int(len(r)), "win": 100.0 * len(wins) / len(r),
            "avg_r": float(r.mean()),
            "pf": float(wins.sum() / abs(losses.sum())) if len(losses) and losses.sum() != 0 else None,
            "dd": dd}


COLUMNS = None


def build_columns(frame: pd.DataFrame):
    """One fixed feature layout for the whole study.

    Rare rules drop out of individual folds, and a fold missing a dummy column
    would otherwise train a model the next fold cannot score.
    """
    global COLUMNS
    dummies = pd.get_dummies(frame["strategy"], prefix="rule")
    COLUMNS = list(NUMERIC) + list(dummies.columns)


def design(frame: pd.DataFrame):
    X = frame[NUMERIC].copy()
    dummies = pd.get_dummies(frame["strategy"], prefix="rule")
    X = pd.concat([X, dummies], axis=1)
    if COLUMNS:
        X = X.reindex(columns=COLUMNS, fill_value=0.0)
    return X.astype(float)


def fit_model(train: pd.DataFrame):
    model = HistGradientBoostingClassifier(
        max_depth=3, learning_rate=0.05, max_iter=300, min_samples_leaf=40,
        l2_regularization=1.0, early_stopping=True, validation_fraction=0.15,
        random_state=7)
    model.fit(design(train), train["win"])
    return model


def pick_threshold(val: pd.DataFrame, proba: np.ndarray) -> float:
    """Choose on the validation slice: highest expectancy with enough trades."""
    best, best_r = 0.5, -9.9
    for th in np.arange(0.40, 0.76, 0.02):
        sel = val[proba >= th]
        if len(sel) < MIN_TRADES:
            continue
        avg = sel["r"].mean()
        if avg > best_r:
            best, best_r = float(th), float(avg)
    return best


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="/tmp/ml_data.csv")
    ap.add_argument("--test-months", type=int, default=6)
    ap.add_argument("--initial-months", type=int, default=18)
    ap.add_argument("--out", default="report_ml.md")
    ap.add_argument("--save-model", default=None,
                    help="fit once on everything before the last fold and save it here")
    args = ap.parse_args(argv)

    frame = pd.read_csv(args.data, parse_dates=["time"]).sort_values("time")
    frame = frame[frame["tradable"]].reset_index(drop=True)
    if len(frame) < MIN_TRAIN * 2:
        print("not enough rows: %d" % len(frame))
        return 2

    build_columns(frame)
    start = frame["time"].min()
    first_test = start + pd.DateOffset(months=args.initial_months)
    end = frame["time"].max()

    folds = []
    t0 = first_test
    while t0 < end:
        t1 = t0 + pd.DateOffset(months=args.test_months)
        train_all = frame[frame["time"] < t0]
        test = frame[(frame["time"] >= t0) & (frame["time"] < t1)]
        if len(train_all) >= MIN_TRAIN and len(test) >= 20:
            folds.append((t0, t1, train_all, test))
        t0 = t1

    if not folds:
        print("no fold had enough data; need more history")
        return 2

    results = []
    pooled = {"model": [], "score": [], "base": []}
    aucs, briers = [], []
    for t0, t1, train_all, test in folds:
        cut = int(len(train_all) * 0.8)
        train, val = train_all.iloc[:cut], train_all.iloc[cut:]
        model = fit_model(train)
        th = pick_threshold(val, model.predict_proba(design(val))[:, 1])
        p_test = model.predict_proba(design(test))[:, 1]
        aucs.append(roc_auc_score(test["win"], p_test) if test["win"].nunique() > 1 else np.nan)
        briers.append(brier_score_loss(test["win"], p_test))
        model_sel = test[p_test >= th]
        score_sel = test[test["score"] >= 50]
        pooled["model"].append(model_sel)
        pooled["score"].append(score_sel)
        pooled["base"].append(test)
        results.append({
            "window": "%s to %s" % (t0.strftime("%Y-%m"), t1.strftime("%Y-%m")),
            "threshold": th,
            "train": len(train), "val": len(val), "test": len(test),
            "base": metrics(test), "score": metrics(score_sel), "model": metrics(model_sel),
        })

    # Control: same pipeline with the training labels shuffled. If the model is
    # learning something real, this must collapse to the base rate.
    control = []
    rng = np.random.default_rng(11)
    for t0, t1, train_all, test in folds:
        cut = int(len(train_all) * 0.8)
        train, val = train_all.iloc[:cut].copy(), train_all.iloc[cut:].copy()
        for part in (train, val):
            part["win"] = rng.permutation(part["win"].to_numpy())
        model_c = fit_model(train)
        th_c = pick_threshold(val, model_c.predict_proba(design(val))[:, 1])
        p_c = model_c.predict_proba(design(test))[:, 1]
        control.append(test[p_c >= th_c])
    control_df = pd.concat(control) if control else pd.DataFrame()

    cat = {k: pd.concat(v) if v else pd.DataFrame() for k, v in pooled.items()}
    L = ["# Setup-quality model, walk-forward by time", ""]
    L.append("Data: %d tradeable candidate setups from %s to %s." % (
        len(frame), start.strftime("%Y-%m-%d"), end.strftime("%Y-%m-%d")))
    L.append("")
    L.append("Model: gradient-boosted trees (HistGradientBoosting, depth 3, 300 iters, "
             "early stopping), %d features including the rule identity. Chosen because the "
             "labelled set is thousands of rows of tabular features, where trees beat both "
             "linear models and sequence networks; a neural net would need far more data "
             "to beat it and would cost more to train and explain." % len(design(frame).columns))
    L.append("")
    L.append("Validation: expanding window, test blocks of %d months, threshold chosen on "
             "the last 20%% of each training window, never on the test block." % args.test_months)
    L.append("")
    L.append("## Headline: out-of-sample, all folds pooled")
    L.append("")
    L.append("| system | trades | win % | expectancy R | profit factor | max DD R |")
    L.append("| --- | --- | --- | --- | --- | --- |")
    for name, label in (("base", "take every candidate"), ("score", "confluence score >= 50"),
                        ("model", "model at its chosen threshold")):
        m = metrics(cat[name])
        L.append("| %s | %d | %.1f | %+.3f | %s | %.1f |" % (
            label, m["trades"], m["win"], m["avg_r"],
            "n/a" if m["pf"] is None else "%.2f" % m["pf"], m["dd"]))
    L.append("")
    cm = metrics(control_df)
    L.append("Control, same pipeline with the training labels shuffled: %+.3fR over %d trades. "
             "That is what the method produces when there is nothing to learn, so the gap "
             "between it and the model is the part worth believing." % (
                 cm["avg_r"], cm["trades"]))
    L.append("")
    L.append("AUC by fold: " + ", ".join("%.3f" % a for a in aucs if not np.isnan(a)))
    L.append("")
    L.append("Brier score by fold: " + ", ".join("%.3f" % b for b in briers) +
             " (lower is better; the base rate of a win in this sample is %.2f)."
             % frame["win"].mean())
    L.append("")
    L.append("## Fold by fold")
    L.append("")
    L.append("| test window | threshold | test setups | base R | score>=50 R | model R | model trades |")
    L.append("| --- | --- | --- | --- | --- | --- | --- |")
    for r in results:
        L.append("| %s | %.2f | %d | %+.3f | %+.3f | %+.3f | %d |" % (
            r["window"], r["threshold"], r["test"], r["base"]["avg_r"],
            r["score"]["avg_r"], r["model"]["avg_r"], r["model"]["trades"]))
    L.append("")

    base_m, score_m, model_m = metrics(cat["base"]), metrics(cat["score"]), metrics(cat["model"])
    verdict = []
    if model_m["trades"] < MIN_TRADES:
        verdict.append("The model kept only %d out-of-sample trades, which is not enough to "
                       "claim anything." % model_m["trades"])
    elif model_m["avg_r"] > score_m["avg_r"] + 0.02 and model_m["avg_r"] > 0:
        verdict.append("The model beats the confluence score out of sample (%+.3fR vs %+.3fR)."
                       % (model_m["avg_r"], score_m["avg_r"]))
    else:
        verdict.append("**The model does not beat the confluence score out of sample** "
                       "(%+.3fR vs %+.3fR), so it is not shipped as a filter."
                       % (model_m["avg_r"], score_m["avg_r"]))
    verdict.append("Base rate on the same period: %+.3fR over %d setups." % (
        base_m["avg_r"], base_m["trades"]))
    L.append("## Verdict")
    L.append("")
    for v in verdict:
        L.append("- " + v)
    L.append("")
    if args.save_model:
        import joblib
        last_start = folds[-1][0]
        final_train = frame[frame["time"] < last_start]
        final = fit_model(final_train)
        os.makedirs(os.path.dirname(args.save_model) or ".", exist_ok=True)
        joblib.dump({"model": final, "columns": COLUMNS,
                     "trained_until": str(last_start),
                     "rows": int(len(final_train))}, args.save_model)
        print("model saved: %s (trained on %d rows before %s)" % (
            args.save_model, len(final_train), last_start))

    text = "\n".join(L)
    with open(args.out, "w", encoding="utf-8") as fh:
        fh.write(text + "\n")
    print(text)
    print("\nwritten: %s" % args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
