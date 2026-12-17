"""Эксперименты с числом деревьев 50–100 и сравнение с лабораторной 3."""
import json
import platform
import time
import hashlib
import pandas as pd
import sklearn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from data import BASE, load_data, split_data, metrics
from ensemble import make_forest
from tree import make_encoder

OUT = BASE / "results"
MEMBERS = [50, 60, 70, 80, 90, 100]
METRICS = ["accuracy", "precision", "recall", "f1"]
NAMES = {"information_gain": "Information gain", "gain_ratio": "Gain ratio", "gini": "Gini index"}


def main():
    OUT.mkdir(exist_ok=True)
    X, y = load_data()
    Xtr, Xte, ytr, yte = split_data(X, y, .8, 42)
    enc = make_encoder(Xtr)
    tr = enc.fit_transform(Xtr).astype("float32")
    te = enc.transform(Xte).astype("float32")
    forest = make_forest(members=50, warm_start=True)
    rows = []
    for n in MEMBERS:
        forest.set_params(n_estimators=n)
        start = time.perf_counter()
        forest.fit(tr, ytr)
        row = dict(members=n, **metrics(yte, forest.predict(te)))
        row["fit_seconds"] = time.perf_counter() - start
        rows.append(row)
        print(row, flush=True)
    baseline = pd.read_csv(BASE / "lab3_metrics.csv")
    baseline = baseline.loc[baseline.train_share.eq(.8), ["criterion", *METRICS]]
    if set(baseline.criterion) != set(NAMES):
        raise ValueError("Missing lab 3 baseline")
    pd.DataFrame(rows).to_csv(OUT / "forest_metrics.csv", index=False, encoding="utf-8-sig")
    baseline.to_csv(OUT / "baseline_80.csv", index=False, encoding="utf-8-sig")
    summary = dict(n=len(y), n_train=len(ytr), n_test=len(yte), seed=42, train_share=.8,
                   parameters=dict(max_depth=12, min_samples_leaf=10, max_features="sqrt", bootstrap=True),
                   python=platform.python_version(), sklearn=sklearn.__version__,
                   data_sha256=hashlib.sha256((BASE/"census_income.csv").read_bytes()).hexdigest(),
                   forest=rows, baseline=baseline.to_dict(orient="records"))
    (OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf8")
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5))
    for ax, metric in zip(axes.flat, METRICS):
        ax.plot(MEMBERS, [r[metric] for r in rows], "o-", color="#205680", label="Случайный лес")
        groups = {}
        for _, r in baseline.iterrows():
            groups.setdefault(round(float(r[metric]), 12), []).append(NAMES[r.criterion])
        for (value, labels), color, line in zip(groups.items(), ["#b45f06", "#8d4a9e", "#388454"], ["--", ":", "-."]):
            ax.axhline(value, color=color, linestyle=line, linewidth=1.5, label=" / ".join(labels))
        ax.set(title=metric.upper(), xlabel="Количество деревьев", ylabel="Значение", xticks=MEMBERS)
        ax.grid(alpha=.22)
        ax.legend(fontsize=7, loc="best")
    fig.tight_layout()
    fig.savefig(OUT / "metrics.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
