import unittest
import numpy as np
import pandas as pd
import ggwp_threshold_summary as gs


class ThresholdSummaryTests(unittest.TestCase):
    def setUp(self):
        self.calendar = ["20150105", "20150106", "20150107", "20150108"]
        self.frame = pd.DataFrame(dict(date=["20150105", "20150106", "20150107"],
            note=["Normal_Close", "Stop_Loss", "Non_Open"], Backtest_Profit=[2., -1., 0.],
            Capital=[100., 100., 0.], probability=[.5, 1., .9]))

    def test_threshold_inclusive_and_full_calendar(self):
        baseline, _ = gs.summarize_records(self.frame, self.calendar)
        context = dict(eligible=self.frame, excluded=pd.DataFrame(), calendar=self.calendar,
                       baseline=baseline, fields={}, scope="test")
        row, daily = gs.filtered_summary(context, .5)
        self.assertEqual(row["Total P&L"], 1.)
        self.assertEqual(row["Total open count"], 2)
        self.assertEqual(len(daily), 4)
        row, daily = gs.filtered_summary(context, 1.)
        self.assertEqual(row["Total open count"], 1)
        self.assertEqual(row["Total P&L"], -1.)
        self.assertEqual(row["Record count"], 1)
        np.testing.assert_allclose(daily["return"], [0., -.01, 0., 0.])
        self.assertTrue(np.isnan(row["MDD_percent"]))
        self.assertEqual(row["MDD_percent status"], "undefined_zero_denominator_with_loss")

    def test_empty_selection_and_original_note_denominators(self):
        summary, daily = gs.summarize_records(self.frame.iloc[:0], self.calendar)
        self.assertEqual(summary["Total open count"], 0)
        self.assertEqual(summary["Total P&L"], 0)
        self.assertTrue(np.isnan(summary["Win per open"]))
        self.assertTrue(np.isnan(summary["Sharp ratio(daily)"]))
        self.assertEqual(summary["Sortino ratio(daily)"], 0)
        self.assertEqual(summary["MDD"], 0)
        self.assertTrue((daily["return"] == 0).all())
        summary, _ = gs.summarize_records(self.frame, self.calendar)
        self.assertAlmostEqual(summary["Win per record"], 1/3)
        self.assertAlmostEqual(summary["Non Open per record"], 1/3)
        self.assertEqual(summary["Win per open"], .5)

    def test_mdd_preserves_legacy_formula(self):
        for profits in [[2., -1., 3., -2.], [-2., -1., 4., -1.], [1., 2., 3., 4.]]:
            frame = pd.DataFrame(dict(date=self.calendar, note="Normal_Close", Backtest_Profit=profits, Capital=100.))
            summary, daily = gs.summarize_records(frame, self.calendar)
            curve = daily.cumulative_profit.to_numpy()
            expected = max([0.] + [(curve[j]-curve[i])/curve[j] for i in range(len(curve)) for j in range(i) if curve[j] != 0])
            self.assertAlmostEqual(summary["MDD_percent"], expected)


if __name__ == "__main__":
    unittest.main()
