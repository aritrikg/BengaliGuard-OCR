import unittest

from bengaliguard.review import calibration_comparison, refinement_counts


def prediction(crop, writer, label, predicted, score, refined=False):
    return dict(crop_id=crop, writer_id=writer, text=label,
                prediction=predicted, score=score, refined=refined)


class ReviewTest(unittest.TestCase):
    def setUp(self):
        self.raw = [
            prediction("1", "w1", "a", "a", .8),
            prediction("2", "w1", "b", "x", .1),
            prediction("3", "w2", "c", "c", .6),
            prediction("4", "w2", "d", "d", .2),
        ]

    def test_bootstrap_aligns_crops(self):
        scores = [.1, .9, .1, .1]
        improved = [dict(row, score=score) for row, score in zip(self.raw, scores)]
        result = calibration_comparison(self.raw, improved[::-1], resamples=20)
        self.assertEqual(result["writers"], 2)
        self.assertLess(result["Brier"]["difference"], 0)
        self.assertLess(result["ECE"]["difference"], 0)
        self.assertGreaterEqual(len(result["Brier"]["CI95"]), 2)

    def test_refinement_reports_corrections_and_regressions(self):
        refined = [dict(row) for row in self.raw]
        refined[0].update(prediction="x", refined=True)
        refined[1].update(prediction="b", refined=True)
        audit = refinement_counts(self.raw, refined)
        self.assertEqual(audit["changed_predictions"], 2)
        self.assertEqual(audit["corrected_exact_match_errors"], 1)
        self.assertEqual(audit["introduced_exact_match_errors"], 1)
        with self.assertRaises(ValueError):
            calibration_comparison(self.raw, refined, resamples=3)


if __name__ == "__main__":
    unittest.main()
