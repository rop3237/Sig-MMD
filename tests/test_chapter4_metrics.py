import unittest
from types import SimpleNamespace
import numpy as np
import pandas as pd
import chapter4_metrics as ch4


class Chapter4Tests(unittest.TestCase):
    def records(self, profit, probability=None):
        n = len(profit)
        frame = pd.DataFrame(dict(date=[f'201501{i+1:02d}' for i in range(n)], pair_id=[str(i) for i in range(n)],
            Backtest_Profit=profit, note=['Normal_Close']*n, Capital=[100.]*n))
        if probability is not None:
            frame['probability'] = probability
            frame['evaluable'] = frame.probability.notna()
            frame['exclusion_reason'] = np.where(frame.evaluable, 'ok', 'unseen_pair_id')
        return frame

    def test_initial_zero_drawdown_and_empty_denominators(self):
        f = self.records([-5., 2., -4.])
        stats, curve = ch4.trade_metrics(f, list(f.date))
        self.assertEqual(stats['Maximum Drawdown'], 7.)
        self.assertEqual(stats['Profit Factor'], 2/9)
        self.assertEqual(stats['Total Profit'], -7.)
        empty, _ = ch4.trade_metrics(f.iloc[:0], list(f.date))
        self.assertTrue(np.isnan(empty['Win Rate']))
        self.assertTrue(np.isnan(empty['Profit Factor']))
        self.assertEqual(empty['Maximum Drawdown'], 0.)

    def test_two_stage_partition_and_threshold_equality(self):
        f = self.records([10., -20., 30., -80., 0.], [np.nan, np.nan, .75, 1., .2])
        f.loc[4, 'note'] = 'Exit'  # zero-P&L OPEN trade stays in denominator
        tables, curves = ch4.trading_tables([dict(year='2015', records=f, calendar=list(f.date))], .75)
        stages = tables['Two_stage_ratios'].query('Year == "2015"').set_index('Stage')
        self.assertEqual(stages.loc['Stage 1', 'LAR'], .2)
        self.assertEqual(stages.loc['Stage 2', 'LAR'], 0.)
        self.assertEqual(stages.loc['Stage 2', 'TER'], 1/3)
        sweep = tables['Thresholds_0_100'].query('Year == "2015"').set_index('Threshold')
        self.assertEqual(sweep.loc[0, 'TRR'], 1.)
        self.assertEqual(sweep.loc[.75, 'Total Open'], 2)
        self.assertEqual(sweep.loc[1, 'Total Open'], 1)
        self.assertTrue((sweep['Total Open'].diff().dropna() <= 0).all())
        self.assertEqual(curves['2015']['p>=000%'].iloc[-1], -50.)
        groups = tables['Four_groups'].query('Year == "2015"')
        self.assertEqual(groups.Trades.sum(), 3)
        self.assertEqual(groups['Total Profit'].sum(), -50.)
        self.assertEqual(tables['Top10_summary'].iloc[0].LER10, 0.)

    def test_brier_calibration_includes_one_empty_bins_and_excludes_invalid(self):
        data = pd.DataFrame(dict(probability=[0., .1, 1., np.nan], true_returned=[False, True, True, np.nan],
                                 reversion_status=['ok','ok','ok','already_at_equilibrium']))
        score, bins = ch4.probability_metrics(data, 10)
        self.assertAlmostEqual(score['Brier Score'], .81/3)
        self.assertEqual(bins['Date-Pairs'].sum(), 3)
        self.assertEqual(bins.iloc[-1]['Date-Pairs'], 1)
        self.assertTrue(np.isnan(bins.iloc[2]['Observed reversion rate']))

    def test_pointwise_spread_bands_and_parameter_pooling(self):
        # Identical paths at a time point: certain coverage, zero width; mean moves over time.
        prices = np.ones((200, 100, 2)) * np.arange(1,101)[None,:,None]
        truth = np.ones((250,2)); truth[150:] = prices[0]
        saved = dict(generated_prices=prices, raw_prices=truth, generated_features=np.zeros((200,100,4)),
            true_features=np.zeros((100,4)), conditional_std_mean=np.ones((100,4))*2,
            conditional_std_std=np.ones((100,4))*3, correlation_mean=np.zeros((100,6)),
            correlation_std=np.ones((100,6))*.1)
        row = SimpleNamespace(date='20150101',pair_id='a-b',w1=1.,w2=-.5)
        stats, mean, second, medrv = ch4.path_statistics(row,saved)
        self.assertEqual(stats['PICP'],1.)
        self.assertEqual(stats['MPIW'],0.)
        np.testing.assert_allclose(second[:,0],13.)
        np.testing.assert_allclose(second[:,4],.01*199/200)
        np.testing.assert_allclose(medrv,1.)

    def test_pooled_years_are_not_mean_of_ratios(self):
        a = self.records([10.,-5.],[.8,.8]); b = self.records([1.],[.8])
        b.date = ['20160101']
        tables, _ = ch4.trading_tables([
            dict(year='2015',records=a,calendar=list(a.date)),
            dict(year='2016',records=b,calendar=list(b.date))],.75)
        combined = tables['Trading_performance'].query('Year == "2014-2016" and Method == "Evaluable GGWP"').iloc[0]
        self.assertEqual(combined['Win Rate'],2/3)
        self.assertEqual(combined['Profit Factor'],11/5)
        self.assertEqual(combined['Total Profit'],6.)


if __name__ == '__main__':
    unittest.main()
