"""Run with: python -m unittest discover -s tests -p test_rolling_sigmmd.py -v

Temporary synthetic data only. No production model training or trading.
"""
import contextlib
import ast
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use("Agg")
import rolling_sigmmd as rs


SIG_ROOT = Path(r"C:\Users\USER\Desktop\algorithm_sigMMD")


def metadata(entries, mapping=None):
    rows = []
    for date, pid in entries:
        a, b = pid.split("-")
        row = dict(date=date, pair_id=pid, stock1=a, stock2=b, w1=.5, w2=-.5,
                   intercept=0., slope=0., formation_std=.01)
        if mapping is not None:
            row["pair_index"] = mapping[pid]
        rows.append(row)
    return pd.DataFrame(rows)


class MemoryBank:
    def pair(self, row):
        rng = np.random.default_rng(int(row.date)+int(row.stock1))
        f = rng.normal(size=(250, 4))
        f[:, [0, 2]] *= .001
        f[:, [1, 3]] -= 10.
        prices = np.array([50., 70.])*np.exp(np.cumsum(f[:, [0, 2]], axis=0))
        return f, prices


def config(mapping):
    return dict(schema=rs.SCHEMA, status="prepared", split=rs.rolling_splits()[0],
        pair_id_to_index=mapping, n_pairs=len(mapping), feature_names=rs.FEATURES,
        settings={**rs.DEFAULT_SETTINGS, "hidden_dims": [12, 12]}, bank_directory="synthetic")


class RollingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rs.configure_backend(SIG_ROOT)
        torch.set_num_threads(2)

    def test_train_only_mapping_and_unknowns(self):
        a, b, c = "1101-1102", "1101-1103", "1102-1103"
        rows = metadata([("20130102", a), ("20130103", a), ("20130102", c),
            ("20131101", a), ("20131102", a), ("20131101", b), ("20131102", b),
            ("20140102", a), ("20140102", b)])
        invalid = pd.DataFrame([dict(date="20140103", pair_id=b, reason="invalid_250min_price_or_features")])
        mapping, datasets, skips = rs.select_fold(rows, invalid, rs.rolling_splits()[0])
        self.assertEqual(mapping, {a: 0})
        self.assertEqual(datasets["test"].pair_id.tolist(), [a])
        self.assertEqual(set(skips.loc[skips.split == "test", "reason"]), {"unseen_pair_id"})
        self.assertEqual(len(skips.loc[skips.reason == "unseen_pair_id"]), 4)
        self.assertEqual(len(skips.loc[skips.reason == "train_fewer_than_two_dates"]), 1)
        with self.assertRaisesRegex(ValueError, "unseen_pair_id"):
            rs.encode_pairs([b], mapping)

    def test_sampler_full_coverage_variable_counts(self):
        mapping = {"1101-1102": 0, "1101-1103": 1, "1102-1103": 2}
        entries = [(f"201301{d+1:02d}", pid) for pid, n in zip(mapping, [2, 9, 17]) for d in range(n)]
        ds = rs.PairDataset(metadata(entries, mapping), MemoryBank(), np.zeros((1, 1, 4)), np.ones((1, 1, 4)), mapping)
        sampler = rs.PairBatchSampler(ds, 8)
        for epoch in [0, 1, 2]:
            batches = sampler.batches(epoch)
            self.assertEqual(sorted(i for batch in batches for i in batch), list(range(28)))
            for batch in batches:
                self.assertGreaterEqual(len(batch), 2)
                self.assertEqual(ds.pids[batch].unique().numel(), 1)
        self.assertEqual(sorted(map(len, sampler.batches())), [2, 8, 9, 9])
        self.assertEqual(sampler.batches(shuffle=False), sampler.batches(shuffle=False))

    def test_scaler_only_train_history(self):
        mapping = {"1101-1102": 0}
        rows = metadata([("20130102", "1101-1102"), ("20130103", "1101-1102")], mapping)
        bank = MemoryBank(); mean, std = rs.fit_train_scaler(rows, bank, ["20130101", "20131031"])
        expected = np.stack([bank.pair(r)[0][:150] for r in rows.itertuples()])
        np.testing.assert_allclose(mean, expected.mean(axis=(0, 1), keepdims=True))
        np.testing.assert_allclose(std, expected.std(axis=(0, 1), keepdims=True))
        class FutureChanged(MemoryBank):
            def pair(self, row):
                f, p = super().pair(row); f[150:] = 1e9; return f, p
        changed = rs.fit_train_scaler(rows, FutureChanged(), ["20130101", "20131031"])
        np.testing.assert_array_equal(mean, changed[0]); np.testing.assert_array_equal(std, changed[1])
        with self.assertRaisesRegex(ValueError, "Train"):
            rs.fit_train_scaler(rows, bank, ["20140101", "20141031"])

    def test_real_kernel_recursive_gradient_and_reload(self):
        torch.manual_seed(17)
        cfg = config({"1101-1102": 0, "1101-1103": 1})
        model = rs.build_model(cfg)
        x = torch.randn(2, 150, 4)*.1; y = torch.randn(2, 100, 4)*.1
        noise = torch.randn(2, 100, 4, requires_grad=True)
        pid = torch.zeros(2, dtype=torch.long)
        generated = model.sample(100, x, pid, noise)
        early = torch.autograd.grad(generated[:, -1].sum(), noise, retain_graph=True)[0][:, 0]
        self.assertTrue(torch.isfinite(early).all())
        self.assertGreater(early.abs().sum().item(), 0.)
        kernel = rs.make_kernel()
        loss = rs.joint_loss(x, y, generated, pid, kernel)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        gradient = model.pair_embedding.weight.grad
        self.assertTrue(torch.isfinite(gradient).all())
        self.assertGreater(gradient[0].abs().sum().item(), 0.)
        self.assertEqual(gradient[1].abs().sum().item(), 0.)
        with self.assertRaisesRegex(ValueError, "ONE pair"):
            rs.joint_loss(x, y, generated, torch.tensor([0, 1]), kernel)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"best.pt"
            torch.save(dict(config=cfg, model_state_dict=model.state_dict(),
                scaler_mean=np.zeros((1, 1, 4)), scaler_std=np.ones((1, 1, 4))), path)
            restored, _ = rs.load_checkpoint(path, expected_config=cfg)
            xx = x[:1].repeat(200, 1, 1); zz = torch.randn(200, 100, 4); pp = torch.zeros(200, dtype=torch.long)
            with torch.no_grad():
                expected = model.sample(100, xx, pp, zz)
                actual = restored.sample(100, xx, pp, zz)
            self.assertEqual(actual.shape, (200, 100, 4))
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            self.assertGreater(actual.std(dim=0).mean().item(), 0.)
            old = {**cfg, "schema": "fixed25"}
            with self.assertRaisesRegex(ValueError, "Incompatible"):
                rs.build_model(old)

    def test_pointwise_intervals_and_equal_pair_validation(self):
        noise = np.linspace(-1, 1, 200)[:, None, None]
        paths = 100+noise*np.arange(1, 101)[None, :, None]*np.ones((1, 1, 2))
        lower, upper, inside = rs.envelope(paths, np.full((100, 2), 100.))
        self.assertTrue(inside.all())
        self.assertGreater((upper-lower)[-1, 0], (upper-lower)[0, 0])
        mapping = {"1101-1102": 0, "1101-1103": 1}
        rows = metadata([(f"201311{d+1:02d}", pid) for pid, n in zip(mapping, [2, 9]) for d in range(n)], mapping)
        ds = rs.PairDataset(rows, MemoryBank(), np.zeros((1, 1, 4)), np.ones((1, 1, 4)), mapping)
        model = rs.build_model(config(mapping))
        captured = []
        def sample(steps, x, pid, noise):
            captured.append(noise.clone()); return torch.zeros(len(x), 100, 4)
        with patch.object(model, "sample", side_effect=sample), patch.object(rs, "joint_loss", side_effect=lambda x,y,g,p,k: torch.tensor(1. if int(p[0]) == 0 else 3.)):
            loss, _ = rs.validation_score(model, ds, None)
            first = [t.clone() for t in captured]; captured.clear()
            rs.validation_score(model, ds, None)
        self.assertEqual(loss, 2.)
        for a, b in zip(first, captured):
            torch.testing.assert_close(a, b)

    def test_profit_threshold_same_universe(self):
        frame = pd.DataFrame(dict(date=["20140102", "20140103", "20140104", "20140105"],
            evaluable=[True, True, False, True], traded=[True, True, True, False],
            probability=[.5, 1., np.nan, .9], Backtest_Profit=[-10., 4., -100., 0.]))
        daily, cumulative = rs.cumulative_thresholds(frame)
        self.assertEqual(daily.shape, (4, 102))
        self.assertEqual(cumulative.unfiltered_evaluable.iloc[-1], -6.)
        self.assertEqual(cumulative.threshold_000pct.iloc[-1], -6.)
        self.assertEqual(cumulative.threshold_050pct.iloc[-1], -6.)
        self.assertEqual(cumulative.threshold_051pct.iloc[-1], 4.)
        self.assertEqual(cumulative.threshold_100pct.iloc[-1], 4.)
        for percent in range(101):
            mask = frame.evaluable & frame.traded & (frame.probability >= percent/100)
            self.assertAlmostEqual(cumulative[f"threshold_{percent:03d}pct"].iloc[-1], frame.loc[mask, "Backtest_Profit"].sum())

    def test_small_synthetic_end_to_end(self):
        # Real feature converter, real kernel, one tiny epoch in a temporary directory.
        # Production settings/data/checkpoints are untouched.
        notebook = json.loads((Path(rs.__file__).parent / "main_sigformation.ipynb").read_text(encoding="utf-8"))
        feature_code = "".join(notebook["cells"][1]["source"])
        function = next(n for n in ast.parse(feature_code).body if isinstance(n, ast.FunctionDef) and n.name == "convert_daily_price_features")
        ns = dict(np=np, pd=pd)
        exec(compile(ast.Module(body=[function], type_ignores=[]), "feature converter", "exec"), ns)
        with tempfile.TemporaryDirectory() as temp, contextlib.redirect_stdout(io.StringIO()), patch.object(rs.plt, "show"):
            root = Path(temp)
            manifest = dict(status="completed", started_at="synthetic", medrv_window=10, log_eps=1e-8, days=[])
            for year in range(2013, 2017):
                for month in range(1, 13):
                    date = f"{year}{month:02d}01"
                    rng = np.random.default_rng(int(date))
                    price = 50*np.exp(np.cumsum(rng.normal(0, .001, (271, 3)), axis=0))
                    frame = pd.DataFrame(price, columns=["1101", "1102", "1103"])
                    path = root / f"stock_data/min_data/{year}/minprice/{date}_min_stock.csv"
                    path.parent.mkdir(parents=True, exist_ok=True); frame.to_csv(path, index=False)
                    # Use round-tripped input exactly as the real conversion cell does.
                    frame = pd.read_csv(path)
                    lr, medrv, _ = ns["convert_daily_price_features"](frame)
                    for name, data in [("log_return", lr), ("log_median_realized_volatility", medrv)]:
                        directory = root / "stock_data" / name; directory.mkdir(exist_ok=True)
                        data.to_csv(directory / f"{date}_{name}.csv", index=False)
                    manifest["days"].append(dict(date=date, source_sha256=rs.sha256(path)))
                    form = [dict(S1="1101", S2="1102", w1=.5, w2=-.5, Johansen_intercept=0.,
                        Johansen_slope=0., Johansen_std=.01, Del_min=16, VECM_Model_Type=1)]
                    if year == 2014:
                        form.append({**form[0], "S2": "1103"})
                    if month == 1:
                        form[0].update(S1="1102", S2="1101", w1=-.5, w2=.5)
                    fp = root / f"formation_table/BIC_based_model_selection/{year}/{date}_150min_nonStationary_lag5_pvalue95.csv"
                    fp.parent.mkdir(parents=True, exist_ok=True); pd.DataFrame(form).to_csv(fp, index=False)
            for name in ["log_return", "log_median_realized_volatility"]:
                rs.write_json(root / "stock_data" / name / "conversion_manifest.json", manifest)
            ggwp = dict(folds=[])
            for split in rs.rolling_splits():
                year = int(split["test"][0][:4])
                directory = root / "Record" / split["name"]; sub = directory / "test"; sub.mkdir(parents=True)
                periods = dict(zip(["train_start", "train_end", "validate_start", "validate_end", "test_start", "test_end"],
                                   map(int, split["train"]+split["valid"]+split["test"])))
                records = []
                for month in range(1, 13):
                    records.append(dict(Date=f"{year}{month:02d}01", S1="1101", S2="1102", note="Normal_Close", Backtest_Profit=1. if month % 2 else -2.))
                    if year == 2014:
                        records.append(dict(Date=f"{year}{month:02d}01", S1="1101", S2="1103", note="Exit", Backtest_Profit=-10.))
                pd.DataFrame(records).to_csv(sub / "record.csv", index=False)
                rs.write_json(sub / "split_info.json", dict(split_dict=periods))
                ggwp["folds"].append(dict(status="completed", split=periods, record_directory=str(directory)))
            rs.write_json(root / "ggwp.json", ggwp)
            run = rs.prepare_rolling(root, root / "ggwp.json", dict(max_epochs=1, hidden_dims=[12, 12]))
            first = rs.fold_directories(run)[0]
            cfg = rs.read_json(first / "config.json")
            self.assertEqual(cfg["pair_id_to_index"], {"1101-1102": 0})
            unknown = rs.read_meta(first / "unseen_pair_ids.csv")
            self.assertEqual(len(unknown.loc[unknown.split == "test"]), 12)
            rs.train_fold(first, "cpu")
            self.assertEqual(rs.read_json(first / "config.json")["best_epoch"], 1)
            rs.generate_fold(first, "cpu")
            pred, _ = rs.completed_predictions(first)
            self.assertEqual(len(pred), 12)
            self.assertEqual(set(pred.pair_id), {"1101-1102"})
            rs.replay_conditional_parameters(first, "20140101", "1101-1102")
            metrics, intervals = rs.evaluate_fold(first)
            self.assertEqual(len(metrics), 12)
            self.assertEqual(len(intervals), 24)
            self.assertTrue((first / "evaluation/conditional_correlations.xlsx").is_file())
            detail, coverage, reasons = rs.build_profit_detail(first)
            excluded = detail.loc[detail.pair_id == "1101-1103"]
            self.assertTrue(excluded.exclusion_reason.eq("unseen_pair_id").all())
            self.assertFalse(excluded.evaluable.any())
            self.assertAlmostEqual(coverage.set_index("scope").loc["excluded_trades", "profit"], -120.)
            rs.threshold_report(detail, .75)
            rs.plot_profit_sweep(detail, first / "charts", "synthetic")
            rs.plot_date_pair(first, "20140101", "1101-1102")
            rs.plot_conditional_std(first, "20140101", "1101-1102")
            rs.plot_pair_extremes(first, "1101-1102")
            rs.plot_year_spread(first, "1101-1102", "20140101")
            rs.plot_interval_failures(first, max_plots=1)
            # Re-running generation must reproduce/reuse exactly the same files.
            sample = first / "test_generation/paths/20140101/1101-1102.npz"
            before = rs.sha256(sample); rs.generate_fold(first, "cpu")
            self.assertEqual(before, rs.sha256(sample))


if __name__ == "__main__":
    unittest.main(verbosity=2)
