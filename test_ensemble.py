import unittest
import numpy as np
from ensemble import make_forest
from data import metrics

class ForestTests(unittest.TestCase):
    def test_warm_start_matches_full_fit(self):
        X = np.arange(120, dtype=np.float32).reshape(40, 3)
        y = (X[:, 0] > 55).astype(int)
        a = make_forest(3, depth=3, min_leaf=1, jobs=1, warm_start=True)
        a.fit(X, y)
        a.set_params(n_estimators=5).fit(X, y)
        b = make_forest(5, depth=3, min_leaf=1, jobs=1).fit(X, y)
        np.testing.assert_allclose(a.predict_proba(X), b.predict_proba(X))

    def test_metrics(self):
        self.assertEqual(metrics([0, 1], [0, 1])["f1"], 1.0)

if __name__ == "__main__":
    unittest.main()
