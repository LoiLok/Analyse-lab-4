"""Классификация случайным лесом. Пример: python ensemble.py --members 80."""
import argparse
import json
from sklearn.ensemble import RandomForestClassifier
from tree import make_encoder
from data import load_data, split_data, metrics


def make_forest(members=100, depth=12, min_leaf=10, max_features="sqrt",
                seed=42, jobs=4, warm_start=False):
    if members < 1 or min_leaf < 1 or (depth is not None and depth < 1):
        raise ValueError("Invalid forest parameters")
    features = None if max_features == "all" else max_features
    return RandomForestClassifier(n_estimators=members, max_depth=depth,
        min_samples_leaf=min_leaf, max_features=features, bootstrap=True,
        random_state=seed, n_jobs=jobs, warm_start=warm_start)


def main():
    p = argparse.ArgumentParser(description="Ансамблевая классификация Census Income")
    p.add_argument("--data", default=None, help="Путь к CSV")
    p.add_argument("--technique", choices=["random_forest"], default="random_forest")
    p.add_argument("--members", type=int, default=100)
    p.add_argument("--max-depth", type=int, default=12)
    p.add_argument("--min-leaf", type=int, default=10)
    p.add_argument("--max-features", choices=["sqrt", "log2", "all"], default="sqrt")
    p.add_argument("--train-share", type=float, default=0.8)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--jobs", type=int, default=4)
    a = p.parse_args()
    X, y = load_data(a.data)
    Xtr, Xte, ytr, yte = split_data(X, y, a.train_share, a.seed)
    enc = make_encoder(Xtr)
    tr = enc.fit_transform(Xtr).astype("float32")
    te = enc.transform(Xte).astype("float32")
    forest = make_forest(a.members, a.max_depth, a.min_leaf, a.max_features, a.seed, a.jobs)
    forest.fit(tr, ytr)
    print(json.dumps(metrics(yte, forest.predict(te)), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
