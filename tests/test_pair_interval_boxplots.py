import unittest
import pandas as pd
import numpy as np
from pair_interval_boxplots import aggregate_pairs, summarize_pairs


class PairIntervalTests(unittest.TestCase):
    def frame(self):
        return pd.DataFrame(dict(Rolling=['Rolling 1']*3, **{'Test year':['2014']*3},
            pair_id=['a-b','a-b','c-d'],Variable=['Stock 1']*3,Stock=['a','a','c'],
            date=['20140101','20140102','20140101'],PICP=[0.,1.,1.],MPIW=[2.,4.,10.]))

    def test_pair_weighting_not_date_pair_weighting(self):
        pairs=aggregate_pairs(self.frame())
        a=pairs[pairs.pair_id.eq('a-b')].iloc[0]
        self.assertEqual(a.PICP,.5); self.assertEqual(a.MPIW,3.)
        self.assertEqual(a['Forecast minutes'],200)
        summary=summarize_pairs(pairs).set_index('Metric')
        self.assertEqual(summary.loc['PICP','Mean'],.75)
        self.assertEqual(summary.loc['MPIW','Median'],6.5)
        self.assertEqual(summary.loc['PICP','Pairs with one date'],1)

    def test_duplicates_and_invalid_values_are_not_silently_removed(self):
        frame=self.frame()
        with self.assertRaises(ValueError): aggregate_pairs(pd.concat([frame,frame.iloc[:1]]))
        for metric,value in [('PICP',1.1),('PICP',np.nan),('MPIW',-1.)]:
            altered=frame.copy(); altered.loc[0,metric]=value
            with self.assertRaises(ValueError): aggregate_pairs(altered)


if __name__=='__main__': unittest.main()
