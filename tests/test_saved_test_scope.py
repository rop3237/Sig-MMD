import tempfile
import unittest
from pathlib import Path
import pandas as pd
import rolling_sigmmd as rs


class SavedTestScopeTests(unittest.TestCase):
    def setup_run(self, root):
        folder = root / 'formation_sig/run/fold_1_train2013_test2014'
        folder.mkdir(parents=True)
        rows = pd.DataFrame(dict(date=['20140102', '20140103', '20140103', '20140103'],
            pair_id=['1101-1102', '1101-1102', '1101-1103', '1101-1104']))
        rows.to_csv(folder / 'test_date_pairs.csv', index=False)
        for date, models in [('20140102', [1]), ('20140103', [4, 5])]:
            p = root / f'formation_table/BIC_based_model_selection/2014/{date}_150min_nonStationary_lag5_pvalue95.csv'
            p.parent.mkdir(parents=True, exist_ok=True)
            pd.DataFrame(dict(S1=['1101']*len(models), S2=['1102', '1103'][:len(models)],
                              VECM_Model_Type=models)).to_csv(p, index=False)
        mapping = {p:i for i,p in enumerate(rows.pair_id.unique())}
        rs.write_json(folder / 'config.json', dict(pair_id_to_index=mapping))
        checkpoint = folder / 'best_checkpoint.pt'; checkpoint.write_bytes(b'unchanged trained model')
        output = folder / 'test_generation'; output.mkdir()
        rows.assign(file='saved.npz', status='generated', reason='').to_csv(output / 'prediction_index.csv', index=False)
        rs.write_json(output / 'generation_config.json', dict(schema=rs.SCHEMA, status='completed',
            pair_id_to_index=mapping, checkpoint_sha256=rs.sha256(checkpoint)))
        pd.DataFrame(columns=['date', 'pair_id', 'split', 'reason']).to_csv(folder / 'excluded_date_pairs.csv', index=False)
        return folder, rows

    def test_legacy_model_reuse_filters_by_date_not_pair_without_mutation(self):
        with tempfile.TemporaryDirectory() as temp:
            folder, rows = self.setup_run(Path(temp))
            before = {p:rs.sha256(p) for p in folder.rglob('*') if p.is_file()}
            meta, _ = rs.completed_predictions(folder)
            self.assertEqual(list(zip(meta.date, meta.pair_id)), [('20140102', '1101-1102')])
            self.assertEqual(meta.vecm_model.tolist(), [1])
            metrics = rows.assign(probability=.8)
            self.assertEqual(len(rs.filter_saved_test_rows(folder, metrics)), 1)
            excluded = rs.saved_test_exclusions(folder)
            self.assertEqual(excluded.reason.value_counts().to_dict(),
                {'excluded_vecm_model_4_5':2, 'missing_or_invalid_vecm_model':1})
            self.assertEqual(before, {p:rs.sha256(p) for p in before})

    def test_scope_cache_invalidates_when_daily_model_changes(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp); folder, _ = self.setup_run(root)
            first = rs.test_scope_hash(folder)
            p = root / 'formation_table/BIC_based_model_selection/2014/20140102_150min_nonStationary_lag5_pvalue95.csv'
            frame = pd.read_csv(p); frame.VECM_Model_Type = 5; frame.to_csv(p,index=False)
            self.assertNotEqual(first, rs.test_scope_hash(folder))
            self.assertTrue(rs.completed_predictions(folder)[0].empty)

    def test_saved_generation_integrity_still_checked_before_filtering(self):
        with tempfile.TemporaryDirectory() as temp:
            folder, rows = self.setup_run(Path(temp))
            p = folder / 'test_generation/prediction_index.csv'
            rs.read_meta(p).iloc[:1].to_csv(p,index=False)
            with self.assertRaisesRegex(ValueError, 'Every eligible Test'):
                rs.completed_predictions(folder)
            info_path = folder / 'test_generation/generation_config.json'
            info = rs.read_json(info_path); info['test_allowed_vecm_models'] = [1,2,3]
            rs.write_json(info_path,info)
            self.assertEqual(len(rs.completed_predictions(folder)[0]),1)


if __name__ == '__main__': unittest.main()
