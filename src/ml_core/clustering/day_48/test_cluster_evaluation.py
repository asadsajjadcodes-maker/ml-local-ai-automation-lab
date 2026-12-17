import unittest

import numpy as np
from sklearn.datasets import make_blobs

from cluster_evaluation import evaluate_labels


class EvaluateLabelsTests(unittest.TestCase):
    def setUp(self):
        self.X, self.true_labels = make_blobs(
            n_samples=80,
            centers=2,
            cluster_std=0.35,
            random_state=7,
        )

    def test_well_separated_clusters_have_high_silhouette(self):
        score, coverage = evaluate_labels(self.X, self.true_labels)
        self.assertGreater(score, 0.7)
        self.assertEqual(coverage, 1.0)

    def test_dbscan_noise_is_excluded_and_coverage_is_reported(self):
        labels = self.true_labels.copy()
        labels[:10] = -1
        score, coverage = evaluate_labels(self.X, labels)
        self.assertTrue(-1.0 <= score <= 1.0)
        self.assertAlmostEqual(coverage, 0.875)

    def test_one_cluster_has_no_silhouette_score(self):
        labels = np.zeros(len(self.X), dtype=int)
        score, coverage = evaluate_labels(self.X, labels)
        self.assertTrue(np.isnan(score))
        self.assertEqual(coverage, 1.0)


if __name__ == "__main__":
    unittest.main()
