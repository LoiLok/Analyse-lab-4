"""Проверка результатов одиночных деревьев из лабораторной 3."""
import pandas as pd
import numpy as np
from data import BASE, load_data, split_data, metrics
from tree import DecisionTree, CRITERIA, make_encoder


def main():
    X, y = load_data()
    Xtr, Xte, ytr, yte = split_data(X, y, .8, 42)
    enc = make_encoder(Xtr)
    tr = enc.fit_transform(Xtr).astype("float32")
    te = enc.transform(Xte).astype("float32")
    reference = pd.read_csv(BASE / "lab3_metrics.csv")
    reference = reference[reference.train_share.eq(.8)].set_index("criterion")
    for criterion in CRITERIA:
        model = DecisionTree(criterion, max_depth=4, min_leaf=100).fit(tr, ytr)
        result = metrics(yte, model.predict(te))
        for key, value in result.items():
            if not np.isclose(value, reference.loc[criterion, key], atol=1e-12, rtol=0):
                raise AssertionError((criterion, key, value, reference.loc[criterion, key]))
        print(criterion, result)


if __name__ == "__main__":
    main()
