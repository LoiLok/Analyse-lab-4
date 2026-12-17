"""Дерево решений с бинарными разбиениями и тремя критериями."""
from dataclasses import dataclass
import argparse
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder

CRITERIA = ("information_gain", "gain_ratio", "gini")


def impurity(positives, total, kind):
    p = np.asarray(positives, dtype=float) / np.asarray(total, dtype=float)
    if kind == "gini":
        return 2 * p * (1 - p)
    q = 1 - p
    return -(p * np.log2(np.maximum(p, 1e-300))
             + q * np.log2(np.maximum(q, 1e-300)))


@dataclass
class Node:
    n: int
    positives: int
    feature: int = -1
    threshold: float = 0.0
    score: float = 0.0
    left: object = None
    right: object = None


class DecisionTree:
    def __init__(self, criterion="information_gain", max_depth=4, min_leaf=100):
        if criterion not in CRITERIA or max_depth < 0 or min_leaf < 1:
            raise ValueError("Invalid tree parameters")
        self.criterion, self.max_depth, self.min_leaf = criterion, max_depth, min_leaf
        self.root = None

    def fit(self, X, y):
        X, y = np.asarray(X), np.asarray(y, dtype=np.int64)
        if X.ndim != 2 or len(X) != len(y) or not len(y) or not np.isin(y, [0, 1]).all():
            raise ValueError("Expected nonempty X and binary y")
        self.root = self._grow(X, y, 0)
        return self

    def _grow(self, X, y, depth):
        n, pos = len(y), int(y.sum())
        node = Node(n, pos)
        if depth >= self.max_depth or n < 2 * self.min_leaf or pos in (0, n):
            return node
        kind = "gini" if self.criterion == "gini" else "entropy"
        parent = impurity(pos, n, kind)
        best = 1e-12
        for j in range(X.shape[1]):
            col = X[:, j]
            order = np.argsort(col, kind="stable")
            v = col[order]
            cuts = np.flatnonzero(v[:-1] < v[1:]) + 1
            cuts = cuts[(cuts >= self.min_leaf) & (cuts <= n - self.min_leaf)]
            if not len(cuts):
                continue
            left_pos = np.cumsum(y[order])[cuts - 1]
            right_n = n - cuts
            gain = parent - (cuts * impurity(left_pos, cuts, kind)
                             + right_n * impurity(pos - left_pos, right_n, kind)) / n
            scores = gain
            if self.criterion == "gain_ratio":
                scores = gain / impurity(cuts, n, "entropy")
            k = int(np.argmax(scores))
            if scores[k] > best:
                best = float(scores[k])
                cut = int(cuts[k])
                node.feature = j
                node.threshold = float((float(v[cut - 1]) + float(v[cut])) / 2)
                node.score = best
        if node.feature < 0:
            return node
        mask = X[:, node.feature] <= node.threshold
        node.left = self._grow(X[mask], y[mask], depth + 1)
        node.right = self._grow(X[~mask], y[~mask], depth + 1)
        return node

    def predict(self, X):
        if self.root is None:
            raise ValueError("Tree is not fitted")
        out = np.empty(len(X), dtype=int)
        def visit(node, indices):
            if node.feature < 0:
                out[indices] = int(node.positives * 2 > node.n)
                return
            mask = X[indices, node.feature] <= node.threshold
            visit(node.left, indices[mask])
            visit(node.right, indices[~mask])
        visit(self.root, np.arange(len(X)))
        return out


def make_encoder(frame):
    from data import NUMERIC
    categorical = [c for c in frame.columns if c not in NUMERIC]
    return ColumnTransformer([
        ("numeric", "passthrough", NUMERIC),
        ("category", OneHotEncoder(handle_unknown="ignore", sparse_output=False,
                                   dtype=np.float32), categorical),
    ], verbose_feature_names_out=False)


def main():
    from data import load_data
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
    p = argparse.ArgumentParser(description="Классификация Census Income")
    p.add_argument("--data", default=None, help="CSV с заголовком")
    p.add_argument("--criterion", choices=CRITERIA, default="information_gain")
    p.add_argument("--train-share", type=float, default=0.8)
    p.add_argument("--max-depth", type=int, default=4)
    p.add_argument("--min-leaf", type=int, default=100)
    args = p.parse_args()
    X, y = load_data(args.data)
    if args.train_share == 1:
        enc = make_encoder(X)
        tree = DecisionTree(args.criterion, args.max_depth, args.min_leaf)
        tree.fit(enc.fit_transform(X).astype(np.float32), y)
        print("Дерево построено на всех данных. Тестовая выборка отсутствует.")
        return
    if not 0 < args.train_share < 1:
        p.error("train-share must be in (0, 1] ")
    Xtr, Xte, ytr, yte = train_test_split(X, y, train_size=args.train_share,
                                          stratify=y, random_state=42)
    enc = make_encoder(Xtr)
    tree = DecisionTree(args.criterion, args.max_depth, args.min_leaf)
    tree.fit(enc.fit_transform(Xtr).astype(np.float32), ytr)
    pred = tree.predict(enc.transform(Xte).astype(np.float32))
    print(f"Accuracy: {accuracy_score(yte, pred):.4f}")
    print(f"Precision: {precision_score(yte, pred, zero_division=0):.4f}")
    print(f"Recall: {recall_score(yte, pred, zero_division=0):.4f}")
    print(f"F1: {f1_score(yte, pred, zero_division=0):.4f}")


if __name__ == "__main__":
    main()
