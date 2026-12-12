import unittest
import numpy as np
import pandas as pd
import ggwp_threshold_summary as gs


class RemovalRatioTests(unittest.TestCase):
    def setUp(self):
        self.records = pd.DataFrame(dict(
            date=['20150105'] * 6, pair_id=list('abcdef'),
            Backtest_Profit=[10., -20., 30., -80., 0., 0.],
            note=['Normal_Close'] * 4 + ['Exit', 'Non_Open']))
        self.eligible = self.records.iloc[2:].copy()
        self.eligible['probability'] = [.5, 1., .8, .9]
        self.excluded = self.records.iloc[:2].copy()
        self.excluded['exclusion_reason'] = ['unseen_pair_id', 'invalid_data']
        self.context = dict(records=self.records, eligible=self.eligible, excluded=self.excluded)

    def test_distinct_denominators_and_signed_amounts(self):
        selected, sweep, reasons = gs.build_removal_report(self.context, .75)
        first, second = selected.iloc[0], selected.iloc[1]
        self.assertEqual(first['Negative P&L removed ratio'], .2)
        self.assertEqual(first['Positive P&L removed ratio'], .25)
        self.assertEqual(first['Removed Negative P&L'], -20.)
        self.assertEqual(first['Loss count removed ratio'], .5)
        self.assertEqual(second['Baseline Negative P&L'], -80.)
        self.assertEqual(second['Negative P&L removed ratio'], 0.)
        self.assertEqual(second['Positive P&L removed ratio'], 1.)
        self.assertEqual(second['Removed Open count'], 1)
        self.assertEqual(first['Retained Net P&L'], second['Baseline Net P&L'])
        self.assertEqual(reasons['Negative P&L removed ratio'].sum(), first['Negative P&L removed ratio'])
        self.assertEqual(sweep.iloc[0]['Removed Record count'], 0)
        self.assertEqual(sweep.iloc[-1]['Retained Record count'], 1)
        self.assertEqual(sweep.iloc[50]['Removed Record count'], 0)
        self.assertTrue((sweep['Removed Record count'].diff().dropna() >= 0).all())
        self.assertTrue((sweep['Baseline Record count'] == 4).all())

    def test_zero_denominator_and_no_trade(self):
        stats = gs.removal_statistics(self.records.iloc[4:], self.records.iloc[5:])
        self.assertTrue(np.isnan(stats['Negative P&L removed ratio']))
        self.assertTrue(np.isnan(stats['Win count removed ratio']))
        self.assertEqual(stats['No-trade count removed ratio'], 1.)
        self.assertEqual(stats['Zero-P&L open count removed ratio'], 0.)

    def test_invalid_partition_and_threshold(self):
        for threshold in [-.1, 1.1, np.nan]:
            with self.assertRaises(ValueError):
                gs.build_removal_report(self.context, threshold)
        bad = dict(self.context, excluded=self.records.iloc[:3])
        with self.assertRaises(ValueError):
            gs.build_removal_report(bad)


if __name__ == '__main__':
    unittest.main()
