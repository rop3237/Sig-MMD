"""Rolling Sig-MMD implementation used by main_sigformation.ipynb.

Daily formation candidates, Train-only identities/scaling, same-pair Joint MMD.
Importing this module does not prepare data, train, or generate predictions.
"""
from pathlib import Path
from datetime import datetime
from functools import lru_cache
import hashlib
import importlib.util
import json
import math
import random
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
from torch.utils.data import Dataset
from threadpoolctl import threadpool_limits

FEATURES = ["stock1_log_return", "stock1_log_medrv", "stock2_log_return", "stock2_log_medrv"]
CORR_PAIRS = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
SCHEMA = "rolling_daily_cointegration_pair_embedding_v1"
ALLOWED_VECM_MODELS = (1, 2, 3)
DEFAULT_SETTINGS = dict(batch_size=8, learning_rate=5e-4, hidden_dims=[50, 50, 50],
    conditional_min_scale=1e-4, embedding_dim=8, seed=42, patience=3, min_delta=0.,
    grad_clip=1., max_epochs=None, rbf_sigma=1., n_levels=2, add_lags=3,
    past=150, future=100, open_delete=16, n_simulations=200, cpu_threads=2)
META = ["date", "pair_id", "stock1", "stock2", "w1", "w2", "intercept", "slope", "formation_std", "vecm_model"]


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def rolling_splits():
    return [dict(name=f"fold_{i+1}_train{y}_test{y+1}",
                 train=[f"{y}0101", f"{y}1031"], valid=[f"{y}1101", f"{y}1231"],
                 test=[f"{y+1}0101", f"{y+1}1231"]) for i, y in enumerate(range(2013, 2016))]


def load_sig_components(root):
    # Unique module names avoid overwriting GGWP's model/loss/kernels modules.
    result = []
    for name in ["model", "kernels"]:
        path = Path(root) / f"{name}.py"
        spec = importlib.util.spec_from_file_location(f"rolling_sig_{name}", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        result.append(module)
    return result


def validate_mapping(mapping):
    if not isinstance(mapping, dict) or not mapping:
        raise ValueError("Empty Pair ID mapping")
    if any(type(v) is not int for v in mapping.values()) or sorted(mapping.values()) != list(range(len(mapping))):
        raise ValueError("Pair indices must be unique contiguous integers")
    for key in mapping:
        stocks = key.split("-")
        if len(stocks) != 2 or not stocks[0] < stocks[1]:
            raise ValueError(f"Noncanonical Pair ID: {key}")
    return mapping


def encode_pairs(ids, mapping, device="cpu"):
    unknown = sorted(set(ids) - set(mapping))
    if unknown:
        raise ValueError(f"unseen_pair_id: {unknown}")
    return torch.tensor([mapping[x] for x in ids], dtype=torch.long, device=device)


def read_meta(path):
    return pd.read_csv(path, dtype={"date": str, "pair_id": str, "stock1": str, "stock2": str})


def canonical_pair(a, b):
    return "-".join(sorted([str(a), str(b)]))


def formation_rows(root, date):
    path = Path(root) / f"formation_table/BIC_based_model_selection/{date[:4]}/{date}_150min_nonStationary_lag5_pvalue95.csv"
    if not path.is_file():
        return pd.DataFrame(columns=META), [], "missing_formation_file"
    table = pd.read_csv(path, dtype={"S1": str, "S2": str})
    required = {"S1", "S2", "w1", "w2", "Johansen_intercept", "Johansen_slope", "Johansen_std", "Del_min", "VECM_Model_Type"}
    if not required.issubset(table):
        raise ValueError(f"Missing formation columns: {path}")
    table["VECM_Model_Type"] = pd.to_numeric(table["VECM_Model_Type"], errors="coerce")
    records, skipped, seen = [], [], set()
    for row in table.itertuples(index=False):
        a, b = str(row.S1).strip(), str(row.S2).strip()
        pid = canonical_pair(a, b)
        if pid in seen:
            raise ValueError(f"Duplicate daily formation pair: {date}/{pid}")
        seen.add(pid)
        if row.VECM_Model_Type not in ALLOWED_VECM_MODELS:
            reason = "excluded_vecm_model_4_5" if row.VECM_Model_Type in (4, 5) else "invalid_vecm_model"
            skipped.append(dict(date=date, pair_id=pid, reason=reason))
            continue
        numbers = np.array([row.w1, row.w2, row.Johansen_intercept, row.Johansen_slope,
                            row.Johansen_std, row.Del_min], dtype=float)
        if (a == b or not a.isdigit() or not b.isdigit() or not np.isfinite(numbers).all()
                or numbers[4] <= 0 or numbers[5] != 16 or np.abs(numbers[:2]).sum() == 0):
            skipped.append(dict(date=date, pair_id=pid, reason="invalid_formation_parameters"))
            continue
        s1, s2 = sorted([a, b]); weights = {a: numbers[0], b: numbers[1]}
        records.append(dict(date=date, pair_id=pid, stock1=s1, stock2=s2,
            w1=weights[s1], w2=weights[s2], intercept=numbers[2], slope=numbers[3], formation_std=numbers[4],
            vecm_model=int(row.VECM_Model_Type)))
    return pd.DataFrame(records, columns=META), skipped, None


def build_day_bank(root, destination, years=(2013, 2014, 2015, 2016)):
    """Store each stock once per day; enumerate only that day's formation rows."""
    root, destination = Path(root), Path(destination)
    destination.mkdir(parents=True, exist_ok=False)
    bank = destination / "days"; bank.mkdir()
    feature_root = root / "stock_data"
    dirs = [feature_root / "log_return", feature_root / "log_median_realized_volatility"]
    manifests = [read_json(d / "conversion_manifest.json") for d in dirs]
    if any(m.get("status") != "completed" for m in manifests):
        raise ValueError("Complete feature conversion in Cell 2 first")
    for key in ["started_at", "medrv_window", "log_eps"]:
        if manifests[0][key] != manifests[1][key]:
            raise ValueError("Feature conversion manifests do not match")
    if manifests[0]["medrv_window"] > 16:
        raise ValueError("Feature warm-up exceeds history offset")
    provenance = {r["date"]: r for r in manifests[0]["days"]}
    candidates, skipped, day_audit, sources = [], [], [], {}
    for year in years:
        raw_dir = feature_root / f"min_data/{year}/minprice"
        formation_dir = root / f"formation_table/BIC_based_model_selection/{year}"
        dates = sorted({p.name[:8] for p in raw_dir.glob("*_min_stock.csv")} |
                       {p.name[:8] for p in formation_dir.glob("*_150min_nonStationary_lag5_pvalue95.csv")})
        if {d[:6] for d in dates} != {f"{year}{m:02d}" for m in range(1, 13)}:
            raise ValueError(f"Missing input months in {year}")
        for date in dates:
            rows, bad, day_reason = formation_rows(root, date)
            skipped.extend(bad)
            paths = [raw_dir / f"{date}_min_stock.csv", dirs[0] / f"{date}_log_return.csv",
                     dirs[1] / f"{date}_log_median_realized_volatility.csv"]
            missing = [str(p) for p in paths if not p.is_file()]
            if day_reason or missing:
                reason = day_reason or "missing_price_or_feature_file"
                skipped.extend(dict(date=date, pair_id=p, reason=reason) for p in rows.pair_id)
                day_audit.append(dict(date=date, status=reason, candidates=len(rows), usable=0))
                continue
            if date not in provenance or sha256(paths[0]) != provenance[date]["source_sha256"]:
                raise ValueError(f"Feature provenance mismatch: {date}; rerun Cell 2")
            frames = [pd.read_csv(p, float_precision="round_trip") for p in paths]
            raw, returns, medrv = frames
            if any(f.shape != raw.shape or not f.columns.equals(raw.columns) for f in frames):
                raise ValueError(f"Price/feature alignment mismatch: {date}")
            if raw.columns.duplicated().any():
                raise ValueError(f"Duplicate stock columns: {date}")
            stocks = raw.columns.astype(str).to_numpy()
            p, r, v = [f.iloc[16:266].apply(pd.to_numeric, errors="coerce").to_numpy(float) for f in frames]
            features = np.stack([r, v], axis=-1)
            valid = (np.isfinite(features).all(axis=(0, 2)) & np.isfinite(p).all(axis=0) & (p > 0).all(axis=0))
            if len(p) != 250:
                valid[:] = False
            positions = {s: i for i, s in enumerate(stocks)}
            good_rows = []
            for row in rows.itertuples(index=False):
                ids = [positions.get(row.stock1), positions.get(row.stock2)]
                if any(i is None or not valid[i] for i in ids):
                    skipped.append(dict(date=date, pair_id=row.pair_id, reason="invalid_250min_price_or_features"))
                else:
                    good_rows.append(row._asdict())
            if good_rows:
                np.savez(bank / f"{date}.npz", stocks=stocks.astype(str), features=features, prices=p)
                candidates.extend(good_rows)
            day_audit.append(dict(date=date, status="ok", candidates=len(rows), usable=len(good_rows)))
            fpath = formation_dir / f"{date}_150min_nonStationary_lag5_pvalue95.csv"
            sources.update({str(path): sha256(path) for path in paths + [fpath]})
        print(f"Audited {year}: {sum(r['usable'] for r in day_audit if r['date'].startswith(str(year)))} valid Date-Pairs", flush=True)
    pd.DataFrame(candidates, columns=META).to_csv(destination / "candidates.csv", index=False)
    pd.DataFrame(skipped, columns=["date", "pair_id", "reason"]).to_csv(destination / "data_skips.csv", index=False)
    pd.DataFrame(day_audit).to_csv(destination / "day_audit.csv", index=False)
    write_json(destination / "source_hashes.json", sources)
    write_json(destination / "manifest.json", dict(status="completed", years=list(years),
        feature_names=FEATURES, candidate_count=len(candidates), skipped_count=len(skipped),
        selection="same-date formation Model 1-3; complete 250-minute price/features; no filling",
        allowed_vecm_models=list(ALLOWED_VECM_MODELS),
        medrv_window=manifests[0]["medrv_window"], log_eps=manifests[0]["log_eps"]))
    return destination


class DayBank:
    def __init__(self, directory):
        self.directory = Path(directory)
        # A year's stock-level arrays fit in memory; avoid rereading every date for every pair.
        self._load = lru_cache(maxsize=256)(self._read)

    def _read(self, date):
        with np.load(self.directory / "days" / f"{date}.npz", allow_pickle=False) as z:
            return z["features"], z["prices"], {s: i for i, s in enumerate(z["stocks"].astype(str))}

    def pair(self, row):
        features, prices, stocks = self._load(str(row.date))
        ids = [stocks[str(row.stock1)], stocks[str(row.stock2)]]
        return features[:, ids, :].reshape(250, 4), prices[:, ids]


def fit_train_scaler(metadata, bank, date_range):
    if metadata.empty or not metadata.date.between(*date_range).all():
        raise ValueError("Scaler requires Train rows only")
    # Stable batched Welford moments: each eligible Date-Pair history contributes once.
    n, mean, m2 = 0, np.zeros(4), np.zeros(4)
    for row in metadata.itertuples(index=False):
        x = bank.pair(row)[0][:150]
        if not np.isfinite(x).all():
            raise ValueError("Nonfinite Train history")
        count, avg = len(x), x.mean(axis=0)
        delta = avg - mean
        m2 += ((x-avg)**2).sum(axis=0) + delta**2*n*count/(n+count)
        mean += delta*count/(n+count); n += count
    std = np.sqrt(m2/n)
    if not np.isfinite(std).all() or (std <= 0).any():
        raise ValueError("Invalid Train scaler; no silent replacement")
    return mean.reshape(1, 1, 4), std.reshape(1, 1, 4)


def select_fold(candidates, data_skips, split):
    train_all = candidates.loc[candidates.date.between(*split["train"])].copy()
    counts = train_all.groupby("pair_id").date.nunique()
    ids = sorted(counts[counts >= 2].index)
    mapping = validate_mapping(dict(zip(ids, range(len(ids)))))
    metadata, skips = {}, []
    for stage in ["train", "valid", "test"]:
        rows = candidates.loc[candidates.date.between(*split[stage])].copy()
        unknown = ~rows.pair_id.isin(mapping)
        excluded = rows.loc[unknown, ["date", "pair_id"]].copy()
        excluded["reason"] = "train_fewer_than_two_dates" if stage == "train" else "unseen_pair_id"
        excluded["split"] = stage; skips.append(excluded)
        rows = rows.loc[~unknown].copy()
        if stage == "valid":
            counts = rows.groupby("pair_id").date.nunique()
            sparse = rows.pair_id.isin(counts[counts < 2].index)
            excluded = rows.loc[sparse, ["date", "pair_id"]].copy()
            excluded["reason"] = "valid_fewer_than_two_dates"; excluded["split"] = stage
            skips.append(excluded); rows = rows.loc[~sparse].copy()
        rows["pair_index"] = rows.pair_id.map(mapping).astype(int)
        metadata[stage] = rows.sort_values(["pair_index", "date"]).reset_index(drop=True)
        invalid = data_skips.loc[data_skips.date.between(*split[stage])].copy()
        if stage != "train":
            # An invalid unknown case is still listed as unseen, with its data issue retained.
            invalid["data_reason"] = invalid.reason
            model_excluded = invalid.reason.isin(["excluded_vecm_model_4_5", "invalid_vecm_model"])
            invalid.loc[~invalid.pair_id.isin(mapping) & ~model_excluded, "reason"] = "unseen_pair_id"
        invalid["split"] = stage; skips.append(invalid)
        if stage != "test" and rows.empty:
            raise ValueError(f"No eligible {stage} rows: {split['name']}")
    skips = pd.concat(skips, ignore_index=True)
    if skips.duplicated(["split", "date", "pair_id"]).any():
        raise ValueError("Duplicate exclusions")
    return mapping, metadata, skips


def prepare_rolling(root, ggwp_summary, settings=None):
    root = Path(root)
    settings = {**DEFAULT_SETTINGS, **(settings or {})}
    ggwp = read_json(ggwp_summary)
    if len(ggwp["folds"]) != 3:
        raise ValueError("Require exactly three GGWP rolling folds")
    splits = rolling_splits()
    records = []
    for fold, saved in zip(splits, ggwp["folds"]):
        expected = dict(zip(["train_start", "train_end", "validate_start", "validate_end", "test_start", "test_end"],
                            map(int, fold["train"] + fold["valid"] + fold["test"])))
        if saved["status"] != "completed" or saved["split"] != expected:
            raise ValueError("GGWP rolling schedule/status mismatch")
        paths = list(Path(saved["record_directory"]).glob("*/record.csv"))
        if len(paths) != 1:
            raise ValueError(f"Specify an unambiguous GGWP record: {paths}")
        if read_json(paths[0].parent / "split_info.json")["split_dict"] != expected:
            raise ValueError("GGWP record split mismatch")
        records.append(str(paths[0]))
    if len(records) != 3:
        raise ValueError("Require all three GGWP folds")
    run = root / "formation_sig" / ("rolling_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    run.mkdir(parents=True, exist_ok=False)
    write_json(run / "rolling_config.json", dict(schema=SCHEMA, status="preparing", settings=settings,
        splits=splits, ggwp_summary=str(ggwp_summary), ggwp_records=records,
        allowed_vecm_models=list(ALLOWED_VECM_MODELS)))
    bank_dir = build_day_bank(root, run / "data")
    candidates, invalid = read_meta(bank_dir / "candidates.csv"), read_meta(bank_dir / "data_skips.csv")
    if candidates.duplicated(["date", "pair_id"]).any():
        raise ValueError("Duplicate candidate Date-Pair")
    bank = DayBank(bank_dir)
    summaries = []
    for split, record in zip(splits, records):
        folder = run / split["name"]; folder.mkdir()
        mapping, metadata, skips = select_fold(candidates, invalid, split)
        mean, std = fit_train_scaler(metadata["train"], bank, split["train"])
        config = dict(schema=SCHEMA, status="prepared", split=split, settings=settings,
                      allowed_vecm_models=list(ALLOWED_VECM_MODELS),
                      pair_id_to_index=mapping, n_pairs=len(mapping), feature_names=FEATURES,
                      bank_directory=str(bank_dir), ggwp_record=record,
                      normalization="eligible Train Date-Pair first150 only",
                      objective="equal-pair batch-distribution Joint Sig-MMD only",
                      validation_pairs=sorted(metadata["valid"].pair_id.unique()),
                      train_pairs_without_validation=sorted(set(mapping)-set(metadata["valid"].pair_id)))
        write_json(folder / "config.json", config)
        write_json(folder / "pair_id_to_index.json", mapping)
        np.savez(folder / "scaler.npz", mean=mean, std=std)
        pd.DataFrame(dict(feature=FEATURES, mean=mean.ravel(), std=std.ravel())).to_csv(folder / "scaler.csv", index=False)
        for stage, frame in metadata.items():
            frame.to_csv(folder / f"{stage}_date_pairs.csv", index=False)
        skips.to_csv(folder / "excluded_date_pairs.csv", index=False)
        skips.loc[skips.reason.eq("unseen_pair_id")].to_csv(folder / "unseen_pair_ids.csv", index=False)
        row = dict(fold=split["name"], train_pairs=len(mapping), valid_pairs=len(config["validation_pairs"]),
                   **{f"{stage}_rows": len(frame) for stage, frame in metadata.items()},
                   unseen_valid=int(((skips.split == "valid") & (skips.reason == "unseen_pair_id")).sum()),
                   unseen_test=int(((skips.split == "test") & (skips.reason == "unseen_pair_id")).sum()))
        summaries.append(row)
        print(row, flush=True)
    config = read_json(run / "rolling_config.json"); config["status"] = "prepared"
    write_json(run / "rolling_config.json", config)
    pd.DataFrame(summaries).to_csv(run / "coverage_summary.csv", index=False)
    return run


class ConditionalGaussianARFNN(torch.nn.Module):
    """Learn a joint four-feature Gaussian; draw then update each path independently."""
    generator_kind = "rolling_pair_embedded_gaussian_arfnn_v3"

    def __init__(self, p=150, q=100, d=4, hidden_dims=(50, 50, 50), min_scale=1e-4, n_pairs=1, embedding_dim=8):
        super().__init__()
        if p < 1 or q < 1 or d < 1 or not 0 < min_scale < 1:
            raise ValueError("Invalid dimensions or min_scale")
        self.p, self.q, self.d, self.noise_dim = p, q, d, d
        self.hidden_dims, self.min_scale = tuple(hidden_dims), float(min_scale)
        lower = torch.tril_indices(d, d)
        self.register_buffer("lower_rows", lower[0])
        self.register_buffer("lower_cols", lower[1])
        self.n_pairs, self.embedding_dim = n_pairs, embedding_dim
        self.pair_embedding = torch.nn.Embedding(n_pairs, embedding_dim)
        self.network = _sig_model.ResFNN(p*d+embedding_dim, d+d*(d+1)//2, hidden_dims=hidden_dims)
        # Initial covariance approximately identity in TRAIN-standardized units.
        # Scale remains learned; the tiny diagonal floor is numerical protection.
        head = self.network.network[-1]
        torch.nn.init.normal_(head.weight, mean=0.0, std=0.01)
        torch.nn.init.zeros_(head.bias)
        with torch.no_grad():
            diagonal_positions = torch.nonzero(lower[0] == lower[1], as_tuple=False).flatten()
            head.bias[d+diagonal_positions] = math.log(math.expm1(1.0-self.min_scale))

    def distribution_parameters(self, history, pair_indices):
        if history.ndim != 3 or tuple(history.shape[1:]) != (self.p, self.d):
            raise ValueError(f"Expected history [batch,{self.p},{self.d}]")
        if pair_indices.shape != (len(history),) or pair_indices.dtype != torch.long:
            raise ValueError("Pair indices must be a LongTensor [batch]")
        if pair_indices.device != history.device or (pair_indices < 0).any() or (pair_indices >= self.n_pairs).any():
            raise ValueError("Unknown Pair ID index or mismatched device")
        embedded = self.pair_embedding(pair_indices)
        output = self.network(torch.cat([history.reshape(len(history), self.p*self.d), embedded], dim=1))
        mu, packed = output[:, :self.d], output[:, self.d:]
        raw = output.new_zeros(len(history), self.d, self.d)
        raw[:, self.lower_rows, self.lower_cols] = packed
        diagonal = torch.nn.functional.softplus(raw.diagonal(dim1=-2, dim2=-1))+self.min_scale
        scale_tril = torch.tril(raw, diagonal=-1)+torch.diag_embed(diagonal)
        return mu, scale_tril

    def sample(self, steps, x_past, pair_indices, z=None, return_parameters=False):
        """Free-running reparameterized Gaussian draws; preserve the entire recursive graph.

        True future values are never accepted as sampler inputs. No intermediate
        draw is detached; gradients pass through both mu and L at all 100 steps.
        """
        if steps < 1:
            raise ValueError("steps must be positive")
        if x_past.ndim != 3 or tuple(x_past.shape[1:]) != (self.p, self.d):
            raise ValueError("Unexpected history shape")
        expected = (len(x_past), steps, self.d)
        if z is None:
            z = torch.randn(expected, dtype=x_past.dtype, device=x_past.device)
        if tuple(z.shape) != expected or z.device != x_past.device or z.dtype != x_past.dtype:
            raise ValueError("Noise must match [batch,steps,d], device and dtype of history")
        window, draws, means, factors = x_past, [], [], []
        for t in range(steps):
            mu, scale_tril = self.distribution_parameters(window, pair_indices)
            # Joint Gaussian draw, equivalent to MultivariateNormal(...).rsample().
            # Explicit z permits reproducible, independent noise for every path/minute.
            next_value = mu+torch.bmm(scale_tril, z[:, t, :].unsqueeze(-1)).squeeze(-1)
            draws.append(next_value)
            if return_parameters:
                means.append(mu)
                factors.append(scale_tril)
            # Crucial: append the DRAW, not mu, the ensemble mean or the true future.
            window = torch.cat([window[:, 1:], next_value[:, None]], dim=1)
        result = torch.stack(draws, dim=1)
        if return_parameters:
            return result, torch.stack(means, dim=1), torch.stack(factors, dim=1)
        return result

    def forward(self, x_past, pair_indices):
        return self.sample(self.q, x_past, pair_indices)


def configure_backend(sig_root):
    global _sig_model, _sig_kernel
    _sig_model, _sig_kernel = load_sig_components(sig_root)


def make_kernel():
    return _sig_kernel.SignatureKernel(n_levels=2, static_kernel=_sig_kernel.RBFKernel(sigma=1.),
        augmentations=(_sig_kernel.AddLags(m=3), _sig_kernel.LeadLag(with_time=False)))


def joint_loss(history, truth, generated, pair_indices, kernel):
    if history.shape[1:] != (150, 4) or truth.shape != (len(history), 100, 4) or generated.shape != truth.shape:
        raise ValueError("Expected history150 + future100, four features")
    if len(history) < 2 or pair_indices.shape != (len(history),) or pair_indices.unique().numel() != 1:
        raise ValueError("MMD batch must contain >=2 dates of ONE pair")
    x, y = torch.cat([history, truth], dim=1), torch.cat([history, generated], dim=1)
    xx, yy, xy = kernel(x, x), kernel(y, y), kernel(x, y)
    n = len(x); off = ~torch.eye(n, dtype=torch.bool, device=x.device)
    # Same unbiased estimator as algorithm_sigMMD/loss.py; embeddings never enter kernel.
    return xx[off].mean() + yy[off].mean() - 2*xy.mean()


class PairDataset(Dataset):
    def __init__(self, metadata, bank, mean, std, mapping):
        self.metadata = metadata.reset_index(drop=True).copy()
        self.bank, self.mean, self.std = bank, np.asarray(mean), np.asarray(std)
        self.mapping = validate_mapping(mapping)
        self.pids = encode_pairs(self.metadata.pair_id.tolist(), mapping)
        if self.metadata.duplicated(["date", "pair_id"]).any():
            raise ValueError("Duplicate Date-Pair in dataset")
        if not np.array_equal(self.metadata.pair_index, self.pids.numpy()):
            raise ValueError("Dataset Pair ID mapping mismatch")

    def __len__(self):
        return len(self.metadata)

    def __getitem__(self, index):
        f = self.bank.pair(self.metadata.iloc[index])[0]
        z = ((f-self.mean.reshape(4))/self.std.reshape(4)).astype(np.float32)
        if z.shape != (250, 4) or not np.isfinite(z).all():
            raise ValueError("Invalid standardized path")
        return torch.from_numpy(z[:150].copy()), torch.from_numpy(z[150:].copy()), self.pids[index]


class PairBatchSampler:
    """Variable date counts; merge singleton within pair, cover every row once."""
    def __init__(self, dataset, batch_size=8):
        if batch_size < 2:
            raise ValueError("MMD batch size must be >=2")
        self.dataset, self.batch_size = dataset, batch_size
        self.groups = {int(pid): group.sort_values("date").index.to_numpy()
                       for pid, group in dataset.metadata.groupby("pair_index", sort=True)}
        if not self.groups or any(len(indices) < 2 for indices in self.groups.values()):
            raise ValueError("Each loss pair requires >=2 dates")

    def batches(self, epoch=0, seed=42, shuffle=True):
        rng = np.random.default_rng(seed+epoch)
        order = list(self.groups)
        if shuffle:
            order = rng.permutation(order).tolist()
        batches = []
        for pid in order:
            indices = self.groups[pid]
            if shuffle:
                indices = rng.permutation(indices)
            chunks = [indices[i:i+self.batch_size].tolist() for i in range(0, len(indices), self.batch_size)]
            if len(chunks[-1]) == 1:
                chunks[-2].extend(chunks.pop())
            batches.extend(chunks)
        if sorted(i for batch in batches for i in batch) != list(range(len(self.dataset))):
            raise RuntimeError("Incomplete/duplicate epoch coverage")
        return batches


def collate(dataset, indices, device):
    values = [dataset[i] for i in indices]
    return tuple(torch.stack([v[k] for v in values]).to(device) for k in range(3))


def validation_score(model, dataset, kernel, batch_size=8, seed=43):
    sampler = PairBatchSampler(dataset, batch_size)
    rng = torch.Generator(device="cpu").manual_seed(seed)
    totals, counts = {}, {}
    device = next(model.parameters()).device
    model.eval()
    with torch.no_grad():
        for ix in sampler.batches(shuffle=False):
            x, y, pid = collate(dataset, ix, device)
            noise = torch.randn(len(ix), 100, 4, generator=rng).to(device)
            loss = joint_loss(x, y, model.sample(100, x, pid, noise), pid, kernel)
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite validation loss")
            key = int(pid[0]); totals[key] = totals.get(key, 0.)+loss.item()*len(ix)
            counts[key] = counts.get(key, 0)+len(ix)
    if sum(counts.values()) != len(dataset):
        raise RuntimeError("Incomplete validation")
    per_pair = {k: totals[k]/counts[k] for k in totals}
    return float(np.mean(list(per_pair.values()))), per_pair


def build_model(config, device="cpu"):
    if config.get("schema") != SCHEMA or config.get("feature_names") != FEATURES:
        raise ValueError("Incompatible checkpoint: old fixed25 model cannot be used for rolling")
    mapping = validate_mapping(config["pair_id_to_index"])
    s = config["settings"]
    if (config["n_pairs"] != len(mapping) or s["embedding_dim"] != 8 or s["past"] != 150
            or s["future"] != 100 or s["rbf_sigma"] != 1. or s["n_levels"] != 2 or s["add_lags"] != 3
            or s["n_simulations"] != 200 or s["open_delete"] != 16):
        raise ValueError("Incompatible model/kernel settings")
    return ConditionalGaussianARFNN(n_pairs=len(mapping), embedding_dim=8,
        hidden_dims=tuple(s["hidden_dims"]), min_scale=s["conditional_min_scale"]).to(device)


def load_checkpoint(path, device="cpu", expected_config=None):
    saved = torch.load(path, map_location="cpu", weights_only=False)
    config = saved["config"]
    model = build_model(config, device)
    if expected_config is not None:
        if config.get("allowed_vecm_models") != expected_config.get("allowed_vecm_models"):
            raise ValueError("Checkpoint mismatch: allowed_vecm_models")
        for key in ["schema", "split", "settings", "pair_id_to_index", "feature_names", "bank_directory"]:
            if config[key] != expected_config[key]:
                raise ValueError(f"Checkpoint mismatch: {key}")
    for key in ["scaler_mean", "scaler_std"]:
        a = np.asarray(saved[key])
        if a.shape != (1, 1, 4) or not np.isfinite(a).all():
            raise ValueError("Invalid checkpoint scaler")
    if (np.asarray(saved["scaler_std"]) <= 0).any():
        raise ValueError("Invalid checkpoint standard deviation")
    model.load_state_dict(saved["model_state_dict"], strict=True)
    model.eval()
    return model, saved


def plot_loss(history, folder, best_epoch):
    fig, ax = plt.subplots(figsize=(10, 4))
    for name in ["train_loss", "valid_loss"]:
        ax.plot(history.epoch, history[name], label=name)
    ax.axvline(best_epoch, color="gray", linestyle="--", label=f"Best epoch {best_epoch}")
    ax.set(xlabel="Epoch", ylabel="Equal-pair Joint Sig-MMD²", title=Path(folder).name)
    ax.legend(); ax.grid(alpha=.2); fig.tight_layout()
    fig.savefig(Path(folder) / "train_valid_loss.png", dpi=140)
    plt.show(); plt.close(fig)


def train_fold(folder, device=None):
    folder = Path(folder); config = read_json(folder / "config.json")
    if config["status"] == "training_completed":
        print("Already trained; reuse:", folder)
        return folder / "best_checkpoint.pt"
    if config["status"] != "prepared":
        raise RuntimeError(f"Interrupted fold: {folder}. Set status to prepared explicitly to RESTART, or use a new run.")
    if config.get("allowed_vecm_models") != list(ALLOWED_VECM_MODELS):
        raise ValueError("Legacy dataset may include VECM 4/5. Prepare a new Model 1-3 run before training.")
    s, mapping = config["settings"], config["pair_id_to_index"]
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    torch.manual_seed(s["seed"]); np.random.seed(s["seed"]); random.seed(s["seed"])
    bank = DayBank(config["bank_directory"])
    with np.load(folder / "scaler.npz") as z:
        mean, std = z["mean"], z["std"]
    datasets = {stage: PairDataset(read_meta(folder / f"{stage}_date_pairs.csv"), bank, mean, std, mapping)
                for stage in ["train", "valid"]}
    train, valid = datasets["train"], datasets["valid"]
    sampler = PairBatchSampler(train, s["batch_size"])
    model = build_model(config, device)
    optimizer = torch.optim.Adam(model.parameters(), lr=s["learning_rate"])
    kernel = make_kernel()
    rng = torch.Generator(device="cpu").manual_seed(s["seed"]+100)
    records, best_loss, best_epoch, stale, epoch = [], float("inf"), 0, 0, 0
    config["status"] = "training"; write_json(folder / "config.json", config)
    old_threads = torch.get_num_threads()
    print(f"{folder.name}: {len(mapping)} Train pairs; {len(train)} Train / {len(valid)} Valid Date-Pairs", flush=True)
    print("One optimizer update per pair, accumulating its date batches with sample weights; equal weight across pairs.")
    try:
        torch.set_num_threads(s["cpu_threads"])
        with threadpool_limits(limits=s["cpu_threads"]):
            while s["max_epochs"] is None or epoch < s["max_epochs"]:
                epoch += 1; model.train()
                totals, counts, pair_progress = {}, {}, 0
                optimizer.zero_grad(set_to_none=True)
                for ix in sampler.batches(epoch=epoch, seed=s["seed"]):
                    x, y, pid = collate(train, ix, device); p = int(pid[0])
                    noise = torch.randn(len(ix), 100, 4, generator=rng).to(device)
                    loss = joint_loss(x, y, model.sample(100, x, pid, noise), pid, kernel)
                    if not torch.isfinite(loss):
                        raise ValueError("Nonfinite training loss")
                    # Whole recursive graph remains intact; release each batch after backward.
                    (loss*len(ix)/len(sampler.groups[p])).backward()
                    totals[p] = totals.get(p, 0.)+loss.item()*len(ix)
                    counts[p] = counts.get(p, 0)+len(ix)
                    if counts[p] == len(sampler.groups[p]):
                        gradient = model.pair_embedding.weight.grad[p]
                        if not torch.isfinite(gradient).all():
                            raise ValueError("Nonfinite embedding gradient")
                        torch.nn.utils.clip_grad_norm_(model.parameters(), s["grad_clip"], error_if_nonfinite=True)
                        optimizer.step(); optimizer.zero_grad(set_to_none=True)
                        pair_progress += 1
                        if pair_progress % 25 == 0:
                            print(f"Epoch {epoch}: {pair_progress}/{len(mapping)} pairs", flush=True)
                if counts != {p: len(ix) for p, ix in sampler.groups.items()}:
                    raise RuntimeError("Epoch coverage mismatch")
                train_loss = float(np.mean([totals[p]/counts[p] for p in totals]))
                valid_loss, per_pair = validation_score(model, valid, kernel, s["batch_size"])
                records.append(dict(epoch=epoch, train_loss=train_loss, valid_loss=valid_loss))
                pd.DataFrame(records).to_csv(folder / "loss_history.csv", index=False)
                pd.DataFrame([dict(pair_id=p, loss=per_pair.get(i, np.nan)) for p, i in mapping.items()]).to_csv(
                    folder / "latest_valid_pair_loss.csv", index=False)
                if valid_loss < best_loss-s["min_delta"]:
                    best_loss, best_epoch, stale = valid_loss, epoch, 0
                    saved = dict(config=config.copy(), model_state_dict=model.state_dict(),
                        optimizer_state_dict=optimizer.state_dict(), scaler_mean=mean, scaler_std=std,
                        best_epoch=epoch, best_valid_loss=best_loss, feature_names=FEATURES,
                        pair_id_to_index=mapping, embedding_dim=8)
                    tmp = folder / "best_checkpoint.tmp"; torch.save(saved, tmp)
                    tmp.replace(folder / "best_checkpoint.pt")
                else:
                    stale += 1
                print(f"{folder.name} Epoch {epoch}: Train={train_loss:.6g}, Valid={valid_loss:.6g}, stale={stale}/{s['patience']}", flush=True)
                if stale >= s["patience"]:
                    break
        config.update(status="training_completed", best_epoch=best_epoch, best_valid_loss=best_loss)
        write_json(folder / "config.json", config)
        plot_loss(pd.DataFrame(records), folder, best_epoch)
    except BaseException as exc:
        config.update(status="training_interrupted", error=repr(exc)); write_json(folder / "config.json", config)
        raise
    finally:
        torch.set_num_threads(old_threads)
    return folder / "best_checkpoint.pt"


def fold_directories(run):
    config = read_json(Path(run) / "rolling_config.json")
    if config["schema"] != SCHEMA:
        raise ValueError("Select a rolling run, not a fixed25 checkpoint")
    return [Path(run) / s["name"] for s in config["splits"]]


def train_rolling(run, device=None):
    manifest_path = Path(run) / "rolling_config.json"
    manifest = read_json(manifest_path)
    manifest["training_status"] = "running"; write_json(manifest_path, manifest)
    try:
        paths = [train_fold(folder, device) for folder in fold_directories(run)]
        manifest["training_status"] = "completed"
        manifest["best_checkpoints"] = [str(p) for p in paths]
        return paths
    except BaseException:
        manifest["training_status"] = "interrupted"; raise
    finally:
        write_json(manifest_path, manifest)


def prediction_seed(fold_name, date, pair_id, base=2026):
    value = f"{base}|{fold_name}|{date}|{pair_id}".encode()
    return int.from_bytes(hashlib.sha256(value).digest()[:8], "little") % (2**63-1)


def sample_date_pair(model, checkpoint, bank, row):
    device = next(model.parameters()).device
    mean, std = checkpoint["scaler_mean"], checkpoint["scaler_std"]
    features, prices = bank.pair(row)
    x = ((features[:150]-mean.reshape(4))/std.reshape(4)).astype(np.float32)
    history = torch.from_numpy(x).unsqueeze(0).repeat(200, 1, 1).to(device)
    ids = encode_pairs([row.pair_id]*200, checkpoint["config"]["pair_id_to_index"], device)
    seed = prediction_seed(checkpoint["config"]["split"]["name"], row.date, row.pair_id)
    rng = torch.Generator(device="cpu").manual_seed(seed)
    noise = torch.randn(200, 100, 4, generator=rng).to(device)
    model.eval()
    with torch.no_grad():
        draws, _, factors = model.sample(100, history, ids, noise, return_parameters=True)
        covariance = factors @ factors.transpose(-1, -2)
        sd = covariance.diagonal(dim1=-2, dim2=-1).sqrt()
        corr = covariance / (sd.unsqueeze(-1)*sd.unsqueeze(-2))
        rho = torch.stack([corr[..., a, b] for a, b in CORR_PAIRS], dim=-1).cpu().numpy().astype(float)
        cond_sd = sd.cpu().numpy().astype(float)*std
        generated = (draws.cpu().numpy()*std+mean).astype(np.float32)
    if generated.shape != (200, 100, 4) or not all(np.isfinite(a).all() for a in [generated, rho, cond_sd]):
        raise FloatingPointError("nonfinite_generated_features_or_parameters")
    if np.abs(rho).max() > 1.00001:
        raise FloatingPointError("invalid_conditional_correlation")
    price_paths(generated, prices[149])  # overflow check before saving
    flat = rho.reshape(-1, 6)
    return dict(generated_features=generated, raw_prices=prices, true_features=features[150:],
        conditional_std_mean=cond_sd.mean(axis=0), conditional_std_std=cond_sd.std(axis=0),
        correlation_mean=rho.mean(axis=0), correlation_std=rho.std(axis=0, ddof=1),
        correlation_n=np.array(len(flat)), correlation_pooled_mean=flat.mean(axis=0),
        correlation_pooled_m2=((flat-flat.mean(axis=0))**2).sum(axis=0),
        seed=np.array(seed), date=np.array(row.date), pair_id=np.array(row.pair_id))


def price_paths(generated_features, last_prices):
    with np.errstate(over="raise", invalid="raise", under="ignore"):
        paths = np.asarray(last_prices, dtype=float) * np.exp(
            np.cumsum(np.asarray(generated_features, dtype=float)[..., [0, 2]], axis=1))
    if not np.isfinite(paths).all() or (paths <= 0).any():
        raise FloatingPointError("invalid_generated_prices")
    return paths


def generate_fold(folder, device=None):
    folder = Path(folder); config = read_json(folder / "config.json")
    if config["status"] != "training_completed":
        raise ValueError(f"Train this fold first: {folder}")
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint_path = folder / "best_checkpoint.pt"
    model, checkpoint = load_checkpoint(checkpoint_path, device, config)
    checkpoint_hash = sha256(checkpoint_path)
    bank = DayBank(config["bank_directory"])
    metadata = read_meta(folder / "test_date_pairs.csv")
    metadata = filter_saved_test_rows(folder, metadata)
    output = folder / "test_generation"; output.mkdir(exist_ok=True)
    info_path = output / "generation_config.json"
    if info_path.exists():
        previous = read_json(info_path)
        if previous["checkpoint_sha256"] != checkpoint_hash:
            raise ValueError("Prediction folder belongs to a different checkpoint; choose a new run")
    info = dict(schema=SCHEMA, status="generating", n_simulations=200, past=150, future=100,
                checkpoint_sha256=checkpoint_hash, pair_id_to_index=config["pair_id_to_index"],
                split=config["split"], completed=0, eligible=len(metadata),
                storage="float32 features; prices reconstructed by cumulative log returns; exact parameter moments",
                test_allowed_vecm_models=[1, 2, 3], test_scope_hash=test_scope_hash(folder))
    write_json(info_path, info)
    rows, old_threads = [], torch.get_num_threads()
    try:
        torch.set_num_threads(config["settings"]["cpu_threads"])
        with threadpool_limits(limits=config["settings"]["cpu_threads"]):
            for date, day in metadata.groupby("date", sort=True):
                for row in day.itertuples(index=False):
                    relative = Path("paths") / str(date) / f"{row.pair_id}.npz"
                    path = output / relative; path.parent.mkdir(parents=True, exist_ok=True)
                    result = dict(date=date, pair_id=row.pair_id, file=str(relative), status="generated")
                    try:
                        if path.exists():
                            with np.load(path, allow_pickle=False) as z:
                                if (str(z["date"]) != str(date) or str(z["pair_id"]) != row.pair_id
                                        or z["generated_features"].shape != (200, 100, 4)):
                                    raise ValueError(f"Invalid resumed prediction: {path}")
                        else:
                            saved = sample_date_pair(model, checkpoint, bank, row)
                            tmp = path.with_suffix(".tmp.npz")
                            np.savez_compressed(tmp, **saved); tmp.replace(path)
                    except FloatingPointError as exc:
                        result.update(status="generation_failed", reason=str(exc), file="")
                    rows.append(result)
                pd.DataFrame(rows).to_csv(output / "prediction_index.csv", index=False)
                info["completed"] = len(rows); write_json(info_path, info)
                print(f"{folder.name}: saved {date}, {len(rows)}/{len(metadata)} Date-Pairs", flush=True)
        if metadata.empty:
            pd.DataFrame(columns=["date", "pair_id", "file", "status", "reason"]).to_csv(output / "prediction_index.csv", index=False)
        if sha256(checkpoint_path) != checkpoint_hash:
            raise RuntimeError("Checkpoint changed during generation")
        info.update(status="completed", generated=sum(r["status"] == "generated" for r in rows),
                    failed=sum(r["status"] != "generated" for r in rows))
    except BaseException as exc:
        info.update(status="interrupted", error=repr(exc)); raise
    finally:
        torch.set_num_threads(old_threads); write_json(info_path, info)
    return output


def generate_rolling(run, device=None):
    manifest_path = Path(run) / "rolling_config.json"
    manifest = read_json(manifest_path)
    manifest["generation_status"] = "running"; write_json(manifest_path, manifest)
    try:
        paths = [generate_fold(folder, device) for folder in fold_directories(run)]
        manifest["generation_status"] = "completed"
        return paths
    except BaseException:
        manifest["generation_status"] = "interrupted"; raise
    finally:
        write_json(manifest_path, manifest)


@lru_cache(maxsize=8)
def _saved_test_metadata(path, mtime_ns, size):
    return read_meta(path)


@lru_cache(maxsize=8)
def _saved_test_scope(folder, metadata_stamp, source_stamps):
    """Annotate saved cases only; never alter checkpoint, mapping or Test files."""
    folder = Path(folder)
    metadata = _saved_test_metadata(str(folder / "test_date_pairs.csv"), *metadata_stamp).copy()
    if "vecm_model" not in metadata:
        models = []
        for path, mtime, size in source_stamps:
            date = Path(path).name[:8]
            if mtime is None:
                continue  # Missing source is excluded below, never assumed Model 1-3.
            table = pd.read_csv(path, dtype={"S1": str, "S2": str})
            if not {"S1", "S2", "VECM_Model_Type"}.issubset(table):
                raise ValueError(f"Missing VECM model identity: {path}")
            part = pd.DataFrame(dict(date=date,
                pair_id=[canonical_pair(str(a).strip(), str(b).strip()) for a, b in zip(table.S1, table.S2)],
                vecm_model=pd.to_numeric(table.VECM_Model_Type, errors="coerce")))
            if part.duplicated(["date", "pair_id"]).any():
                raise ValueError(f"Duplicate formation identities: {path}")
            models.append(part)
        lookup = pd.concat(models, ignore_index=True) if models else pd.DataFrame(columns=["date", "pair_id", "vecm_model"])
        metadata = metadata.merge(lookup, on=["date", "pair_id"], how="left", validate="one_to_one")
    metadata["vecm_model"] = pd.to_numeric(metadata.vecm_model, errors="coerce")
    metadata["test_scope_reason"] = np.select(
        [metadata.vecm_model.isin(ALLOWED_VECM_MODELS), metadata.vecm_model.isin([4, 5]), metadata.vecm_model.isna()],
        ["included", "excluded_vecm_model_4_5", "missing_or_invalid_vecm_model"], default="invalid_vecm_model")
    return metadata


def saved_test_scope(folder):
    """Same-day model filter for legacy results; no training-data reclassification."""
    folder = Path(folder).resolve()
    path = folder / "test_date_pairs.csv"; stat = path.stat()
    stamp = (stat.st_mtime_ns, stat.st_size)
    metadata = _saved_test_metadata(str(path), *stamp)
    sources = []
    if "vecm_model" not in metadata:
        root = folder.parents[2]
        for date in sorted(metadata.date.unique()):
            source = root / f"formation_table/BIC_based_model_selection/{date[:4]}/{date}_150min_nonStationary_lag5_pvalue95.csv"
            st = source.stat() if source.exists() else None
            sources.append((str(source), st.st_mtime_ns if st else None, st.st_size if st else None))
    return _saved_test_scope(str(folder), stamp, tuple(sources)).copy()


def filter_saved_test_rows(folder, frame):
    scope = saved_test_scope(folder)
    keys = pd.MultiIndex.from_frame(scope.loc[scope.test_scope_reason.eq("included"), ["date", "pair_id"]])
    return frame.loc[pd.MultiIndex.from_frame(frame[["date", "pair_id"]]).isin(keys)].copy()


def test_scope_hash(folder):
    scope = saved_test_scope(folder).sort_values(["date", "pair_id"])
    text = scope[["date", "pair_id", "vecm_model", "test_scope_reason"]].to_csv(index=False)
    return hashlib.sha256(("saved-test-model123-v1|" + text).encode()).hexdigest()


def saved_test_exclusions(folder):
    original = read_meta(Path(folder) / "excluded_date_pairs.csv")
    scope = saved_test_scope(folder)
    extra = scope.loc[~scope.test_scope_reason.eq("included"), ["date", "pair_id", "test_scope_reason"]]
    extra = extra.rename(columns={"test_scope_reason": "reason"}).assign(split="test")
    return pd.concat([original, extra], ignore_index=True)


def report_saved_test_scope(run):
    rows = []
    for folder in fold_directories(run):
        scope = saved_test_scope(folder)
        excluded = scope.loc[~scope.test_scope_reason.eq("included")]
        output = folder / "test_model_scope"; output.mkdir(exist_ok=True)
        excluded.to_csv(output / "excluded_saved_test_cases.csv", index=False)
        rows.append(dict(Fold=folder.name, Saved_DatePairs=len(scope),
            Kept_Models_1_3=int(scope.test_scope_reason.eq("included").sum()),
            Excluded_Models_4_5=int(scope.vecm_model.isin([4, 5]).sum()),
            Excluded_missing_or_invalid=int((~scope.vecm_model.isin([1, 2, 3, 4, 5])).sum())))
    result = pd.DataFrame(rows)
    result.to_csv(Path(run) / "saved_test_model_scope.csv", index=False)
    return result


def completed_predictions(folder):
    folder = Path(folder)
    config = read_json(folder / "config.json")
    output = folder / "test_generation"
    info = read_json(output / "generation_config.json")
    if (info.get("schema") != SCHEMA or info.get("status") != "completed"
            or info["pair_id_to_index"] != config["pair_id_to_index"]
            or info["checkpoint_sha256"] != sha256(folder / "best_checkpoint.pt")):
        raise ValueError("Incomplete or incompatible Test predictions")
    metadata = read_meta(folder / "test_date_pairs.csv")
    index = read_meta(output / "prediction_index.csv")
    expected = filter_saved_test_rows(folder, metadata) if info.get("test_allowed_vecm_models") == [1, 2, 3] else metadata
    if index.duplicated(["date", "pair_id"]).any() or set(zip(index.date, index.pair_id)) != set(zip(expected.date, expected.pair_id)):
        raise ValueError("Every eligible Test Date-Pair must be generated or explicitly failed")
    scope = saved_test_scope(folder)
    scope = scope.loc[scope.test_scope_reason.eq("included")]
    return scope.merge(index, on=["date", "pair_id"], validate="one_to_one"), output


def prediction_payload(folder, row):
    path = Path(folder) / "test_generation" / row.file
    with np.load(path, allow_pickle=False) as z:
        saved = {k: z[k] for k in z.files}
    if str(saved["pair_id"]) != row.pair_id or str(saved["date"]) != str(row.date):
        raise ValueError("Saved path identity mismatch")
    saved["generated_prices"] = price_paths(saved["generated_features"], saved["raw_prices"][149])
    return saved


def replay_conditional_parameters(folder, date, pair_id, device="cpu"):
    """Replay the exact per-Date-Pair noise/identity; no training or path selection."""
    folder = Path(folder); metadata, _ = completed_predictions(folder)
    rows = metadata.loc[(metadata.date == str(date)) & (metadata.pair_id == pair_id) & (metadata.status == "generated")]
    if len(rows) != 1:
        raise ValueError(f"No generated known Pair ID: {date}/{pair_id}")
    row = rows.iloc[0]; config = read_json(folder / "config.json")
    model, checkpoint = load_checkpoint(folder / "best_checkpoint.pt", device, config)
    replay = sample_date_pair(model, checkpoint, DayBank(config["bank_directory"]), row)
    saved = prediction_payload(folder, row)
    np.testing.assert_allclose(replay["generated_features"], saved["generated_features"], rtol=1e-5, atol=1e-6)
    return replay


def envelope(paths, true):
    if paths.shape != (200, 100, 2) or true.shape != (100, 2):
        raise ValueError("Expected 200x100x2 prices and 100x2 truth")
    lower, upper = np.quantile(paths, [.025, .975], axis=0)
    return lower, upper, (true >= lower) & (true <= upper)


def reversion_stats(row, saved):
    weights = np.array([row.w1, row.w2])
    equilibrium = row.intercept + row.slope*np.arange(250)
    observed_spread = np.log(saved["raw_prices"]) @ weights
    start = observed_spread[149]-equilibrium[149]
    if start == 0:
        return dict(probability=np.nan, reversion_status="already_at_equilibrium", true_returned=np.nan)
    deviations = np.log(saved["generated_prices"]) @ weights - equilibrium[150:]
    returned = (deviations*start <= 0).any(axis=1)
    true_returned = bool(((observed_spread[150:]-equilibrium[150:])*start <= 0).any())
    return dict(probability=float(returned.mean()), reversion_status="ok", true_returned=true_returned)


def merge_moments(previous, n, mean, m2):
    if previous is None:
        return int(n), mean.copy(), m2.copy()
    n0, avg0, m20 = previous; delta = mean-avg0
    return int(n0+n), avg0+delta*n/(n0+n), m20+m2+delta**2*n0*n/(n0+n)


def evaluate_fold(folder):
    """Stream per-Date-Pair predictions; no 200-path rows in Excel."""
    folder = Path(folder); metadata, _ = completed_predictions(folder)
    output = folder / "evaluation"; output.mkdir(exist_ok=True)
    moments, interval_rows, metrics = {}, [], []
    # Per-minute detail is streamed to monthly CSVs, avoiding giant in-memory Excel sheets.
    written = set()
    for date, day in metadata.groupby("date", sort=True):
        minute_frames = []
        for row in day.itertuples(index=False):
            if row.status != "generated":
                continue
            saved = prediction_payload(folder, row)
            paths, truth = saved["generated_prices"], saved["raw_prices"][150:]
            lower, upper, inside = envelope(paths, truth)
            moments[row.pair_id] = merge_moments(moments.get(row.pair_id), int(saved["correlation_n"]),
                saved["correlation_pooled_mean"], saved["correlation_pooled_m2"])
            metric = dict(date=date, pair_id=row.pair_id, **reversion_stats(row, saved))
            for asset, stock in enumerate([row.stock1, row.stock2]):
                interval_rows.append(dict(date=date, pair_id=row.pair_id, stock=stock, n_simulations=200,
                    true_inside=bool(inside[:, asset].all()), inside_minutes=int(inside[:, asset].sum()),
                    coverage=float(inside[:, asset].mean()), mean_width=float((upper-lower)[:, asset].mean()),
                    bounds_file=f"minute_bounds_{date[:6]}.csv"))
                minute_frames.append(pd.DataFrame(dict(date=date, pair_id=row.pair_id, stock=stock,
                    minute=np.arange(151, 251), lower_2p5=lower[:, asset], upper_97p5=upper[:, asset],
                    true_price=truth[:, asset], true_inside=inside[:, asset])))
                simulation_mse = ((paths[:, :, asset]-truth[None, :, asset])**2).mean(axis=1)
                metric[f"stock{asset+1}_mse_mean"] = float(simulation_mse.mean())
                metric[f"stock{asset+1}_mse_std"] = float(simulation_mse.std())
                metric[f"stock{asset+1}_mae_mean_path"] = float(np.abs(paths[:, :, asset].mean(axis=0)-truth[:, asset]).mean())
                metric[f"stock{asset+1}_dispersion"] = float(paths[:, :, asset].std(axis=0).mean())
            metrics.append(metric)
        if minute_frames:
            path = output / f"minute_bounds_{date[:6]}.csv"
            pd.concat(minute_frames, ignore_index=True).to_csv(path, index=False, mode="a" if path in written else "w",
                                                             header=path not in written, encoding="utf-8")
            written.add(path)
        print(f"Evaluated {folder.name}/{date}", flush=True)
    corr = []
    for pid, (n, mean, m2) in moments.items():
        row = dict(pair_id=pid, n_parameter_observations=n)
        for i, (a, b) in enumerate(CORR_PAIRS):
            label = f"{FEATURES[a]}__{FEATURES[b]}"
            row[label+"_mean"] = mean[i]; row[label+"_std"] = np.sqrt(m2[i]/(n-1)) if n > 1 else np.nan
        corr.append(row)
    intervals = pd.DataFrame(interval_rows, columns=["date", "pair_id", "stock", "n_simulations", "true_inside", "inside_minutes", "coverage", "mean_width", "bounds_file"])
    metrics = pd.DataFrame(metrics, columns=["date", "pair_id", "probability", "reversion_status", "true_returned"] +
                           [f"stock{a}_{v}" for a in [1, 2] for v in ["mse_mean", "mse_std", "mae_mean_path", "dispersion"]])
    intervals.to_csv(output / "stock_intervals.csv", index=False)
    metrics.to_csv(output / "prediction_metrics.csv", index=False)
    pd.DataFrame(corr).to_excel(output / "conditional_correlations.xlsx", index=False)
    with pd.ExcelWriter(output / "stock_prediction_intervals.xlsx", engine="openpyxl") as writer:
        for i, start in enumerate(range(0, max(1, len(intervals)), 900000), 1):
            intervals.iloc[start:start+900000].to_excel(writer, sheet_name=f"stock_summary_{i}", index=False)
        pd.DataFrame([dict(definition="Pointwise 2.5/97.5 percentiles across 200 paths for EACH minute; not a simultaneous confidence band",
            detail="Each stock/Date-Pair has one summary row; monthly CSVs store one row per minute, not per simulation",
            correlations="Pre-draw LL^T correlation; pooled across simulation paths, minutes and dates")]).to_excel(writer, sheet_name="definitions", index=False)
    write_json(output / "evaluation_config.json", dict(status="completed", generated=len(metrics),
        generation_hash=sha256(folder / "test_generation/generation_config.json"),
        test_allowed_vecm_models=[1, 2, 3], test_scope_hash=test_scope_hash(folder)))
    return metrics, intervals


def evaluate_rolling(run):
    for folder in fold_directories(run):
        evaluate_fold(folder)


def plot_date_pair(folder, date, pair_id, show_paths=True):
    metadata, _ = completed_predictions(folder)
    rows = metadata.loc[(metadata.date == str(date)) & (metadata.pair_id == pair_id)]
    if len(rows) != 1 or rows.iloc[0].status != "generated":
        print(f"No prediction: {date}/{pair_id}; see excluded_date_pairs.csv / prediction_index.csv")
        return None
    row = rows.iloc[0]; saved = prediction_payload(folder, row)
    prices, paths = saved["raw_prices"], saved["generated_prices"]
    weights = np.array([row.w1, row.w2])
    past = [prices[:, 0], prices[:, 1], np.log(prices) @ weights]
    simulated = [paths[:, :, 0], paths[:, :, 1], np.log(paths) @ weights]
    labels = [f"Stock {row.stock1}", f"Stock {row.stock2}", "Spread (same-date weights)"]
    fig, axes = plt.subplots(3, 1, figsize=(13, 10), sharex=True)
    for ax, observed, samples, label in zip(axes, past, simulated, labels):
        ax.plot(np.arange(1, 151), observed[:150], color="black", label="History")
        if show_paths:
            ax.plot(np.arange(150, 251), np.column_stack([np.full(200, observed[149]), samples]).T,
                    color="royalblue", alpha=.035, linewidth=.6)
        lower, upper = np.quantile(samples, [.025, .975], axis=0)
        ax.fill_between(np.arange(150, 251), np.r_[observed[149], lower], np.r_[observed[149], upper],
                        color="cornflowerblue", alpha=.3, label="Pointwise 95% prediction interval")
        ax.plot(np.arange(150, 251), np.r_[observed[149], samples.mean(axis=0)], color="blue", label="200-path mean")
        ax.plot(np.arange(150, 251), observed[149:], color="darkorange", label="True future")
        ax.axvline(150, color="gray", linestyle=":"); ax.set_ylabel(label); ax.grid(alpha=.2)
    axes[2].plot(np.arange(1, 251), row.intercept+row.slope*np.arange(250), color="red", linestyle="--", label="Equilibrium")
    stats = reversion_stats(row, saved)
    axes[0].set_title(f"{Path(folder).name} | {date} | {pair_id} | P(return)={stats['probability']:.3f}")
    axes[0].legend(fontsize=8, ncol=3); axes[2].legend(fontsize=8, ncol=3)
    axes[-1].set_xlabel("Minute within 250-minute window")
    fig.tight_layout(); plt.show(); plt.close(fig)
    return stats


def plot_conditional_std(folder, date, pair_id):
    metadata, _ = completed_predictions(folder)
    row = metadata.loc[(metadata.date == str(date)) & (metadata.pair_id == pair_id) & (metadata.status == "generated")]
    if len(row) != 1:
        print(f"No conditional parameters: {date}/{pair_id}"); return
    saved = prediction_payload(folder, row.iloc[0])
    fig, axes = plt.subplots(2, 2, figsize=(12, 6), sharex=True)
    for i, ax in enumerate(axes.flat):
        mean, std = saved["conditional_std_mean"][:, i], saved["conditional_std_std"][:, i]
        ax.plot(np.arange(151, 251), mean, label="Mean pre-draw conditional SD")
        ax.fill_between(np.arange(151, 251), np.maximum(0, mean-std), mean+std, alpha=.2, label="Across-path +/- 1 SD")
        ax.set_title(FEATURES[i]); ax.grid(alpha=.2)
    axes.flat[0].legend(fontsize=8)
    fig.suptitle(f"{date} {pair_id}: sqrt(diag(LL^T)), original feature units")
    fig.tight_layout(); plt.show(); plt.close(fig)


def choose_examples(folder, count=3):
    metadata, _ = completed_predictions(folder)
    good = metadata.loc[metadata.status.eq("generated")].sort_values(["date", "pair_id"])
    if good.empty:
        return good
    first = good.loc[good.date == good.date.iloc[0]]
    return first.head(count)[["date", "pair_id"]].reset_index(drop=True)


def plot_interval_failures(folder, max_plots=10):
    table = read_meta(Path(folder) / "evaluation/stock_intervals.csv")
    table = filter_saved_test_rows(folder, table)
    metadata, _ = completed_predictions(folder)
    year = read_json(Path(folder) / "config.json")["split"]["test"][0][:4]
    dates = [min(dates) for m in range(1, 6)
             if len(dates := metadata.loc[metadata.date.str.startswith(f"{year}{m:02d}"), "date"].tolist())]
    failed = table.loc[table.date.isin(dates) & ~table.true_inside].drop_duplicates(["date", "pair_id"])
    print(f"Selected dates: {dates}; failed Date-Pairs={len(failed)}; plotting first {max_plots}")
    for row in failed.head(max_plots).itertuples():
        plot_date_pair(folder, row.date, row.pair_id)
    return failed


def load_ggwp_records(folder):
    config = read_json(Path(folder) / "config.json")
    path = Path(config["ggwp_record"])
    frame = pd.read_csv(path, dtype={"Date": str, "S1": str, "S2": str})
    frame = frame.rename(columns={"Date": "date"})
    frame["pair_id"] = [canonical_pair(a, b) for a, b in zip(frame.S1, frame.S2)]
    if not frame.date.between(*config["split"]["test"]).all() or frame.duplicated(["date", "pair_id"]).any():
        raise ValueError("GGWP records have wrong Test dates or duplicate Date-Pairs")
    if set(frame.date.str[:6]) != set(pd.period_range(config["split"]["test"][0], config["split"]["test"][1], freq="M").strftime("%Y%m")):
        raise ValueError("GGWP record missing Test months")
    frame["Backtest_Profit"] = pd.to_numeric(frame.Backtest_Profit, errors="raise")
    if not np.isfinite(frame.Backtest_Profit).all():
        raise ValueError("Nonfinite GGWP profit")
    no_trade = frame.note.isin(["Non_Open", "Below_Tax", "Above", "Discard_NegExp"])
    if (frame.loc[no_trade, "Backtest_Profit"] != 0).any():
        raise ValueError("No-trade note with nonzero profit")
    frame["traded"] = ~no_trade
    return frame


def build_profit_detail(folder):
    folder = Path(folder); config = read_json(folder / "config.json")
    evaluation = read_json(folder / "evaluation/evaluation_config.json")
    if evaluation["generation_hash"] != sha256(folder / "test_generation/generation_config.json"):
        raise ValueError("Rerun Cell 8: evaluation belongs to older generation")
    metadata, _ = completed_predictions(folder)
    metrics = read_meta(folder / "evaluation/prediction_metrics.csv")
    known = metadata[["date", "pair_id", "status"]].merge(metrics, on=["date", "pair_id"], how="left", validate="one_to_one")
    known["exclusion_reason"] = np.where(known.status.eq("generated"), known.reversion_status, known.status)
    skips = saved_test_exclusions(folder)
    skips = skips.loc[skips.split.eq("test"), ["date", "pair_id", "reason"]].rename(columns={"reason": "exclusion_reason"})
    outcomes = pd.concat([known, skips], ignore_index=True)
    if outcomes.duplicated(["date", "pair_id"]).any():
        raise ValueError("Generated/skipped Test sets overlap")
    records = load_ggwp_records(folder)
    detail = records.merge(outcomes, on=["date", "pair_id"], how="outer", validate="one_to_one", indicator=True)
    unknown = ~detail.pair_id.isin(config["pair_id_to_index"])
    detail.loc[unknown, "exclusion_reason"] = "unseen_pair_id"
    detail["exclusion_reason"] = detail.exclusion_reason.fillna("not_eligible_daily_candidate")
    detail["evaluable"] = detail.exclusion_reason.eq("ok") & np.isfinite(detail.probability)
    detail["traded"] = detail.traded.fillna(False).astype(bool)
    detail["profit_group"] = np.where(~detail.traded, "無回測／未交易", np.where(detail.Backtest_Profit > 0,
        "正獲利", np.where(detail.Backtest_Profit < 0, "負獲利", "零獲利（有交易）")))
    detail["record_present"] = detail["_merge"].ne("right_only")
    detail["fold"] = config["split"]["name"]
    detail = detail.drop(columns="_merge").sort_values(["date", "pair_id"]).reset_index(drop=True)
    output = folder / "profit_comparison"; output.mkdir(exist_ok=True)
    detail.to_csv(output / "date_pair_profit.csv", index=False, encoding="utf-8-sig")
    excluded = detail.loc[~detail.evaluable]
    excluded.to_csv(output / "excluded_test_cases.csv", index=False, encoding="utf-8-sig")
    traded = detail.loc[detail.traded]
    summary = pd.DataFrame([
        dict(scope="all_ggwp_trades", trades=len(traded), profit=float(traded.Backtest_Profit.sum())),
        dict(scope="evaluable_trades", trades=int(traded.evaluable.sum()), profit=float(traded.loc[traded.evaluable, "Backtest_Profit"].sum())),
        dict(scope="excluded_trades", trades=int((~traded.evaluable).sum()), profit=float(traded.loc[~traded.evaluable, "Backtest_Profit"].sum()))])
    if not np.isclose(summary.profit.iloc[0], summary.profit.iloc[1:].sum()):
        raise RuntimeError("GGWP covered/excluded profit does not reconcile")
    reason_table = excluded.groupby("exclusion_reason").agg(date_pairs=("pair_id", "size"),
        trades=("traded", "sum"), profit=("Backtest_Profit", "sum")).reset_index()
    with pd.ExcelWriter(output / "coverage_and_exclusions.xlsx", engine="openpyxl") as writer:
        summary.to_excel(writer, sheet_name="coverage", index=False)
        reason_table.to_excel(writer, sheet_name="exclusion_reasons", index=False)
        excluded.to_excel(writer, sheet_name="excluded_DatePairs", index=False)
    return detail, summary, reason_table


def build_all_profit_details(run):
    details, coverage, reasons = [], [], []
    for folder in fold_directories(run):
        detail, summary, reason = build_profit_detail(folder)
        details.append(detail); coverage.append(summary.assign(fold=folder.name)); reasons.append(reason.assign(fold=folder.name))
    detail = pd.concat(details, ignore_index=True)
    if detail.duplicated(["date", "pair_id"]).any():
        raise ValueError("Rolling Test years overlap")
    detail.to_csv(Path(run) / "rolling_profit_detail.csv", index=False, encoding="utf-8-sig")
    return detail, pd.concat(coverage, ignore_index=True), pd.concat(reasons, ignore_index=True)


def threshold_report(detail, threshold=.75):
    if not 0 <= threshold <= 1:
        raise ValueError("Threshold must lie in [0,1]")
    from IPython.display import display
    evaluable = detail.loc[detail.evaluable].copy()
    evaluable["probability_group"] = np.where(evaluable.probability >= threshold, "高機率", "低機率")
    columns = ["正獲利", "負獲利", "無回測／未交易", "零獲利（有交易）"]
    table = pd.crosstab(evaluable.probability_group, evaluable.profit_group).reindex(index=["高機率", "低機率"], columns=columns, fill_value=0)
    table["合計"] = table.sum(axis=1)
    print(f"機率 ≥ {threshold:.0%} 為高；只有可評估 Date-Pair 納入。未知 Pair ID 與其他排除案例另表列出。")
    display(table)
    low = evaluable.loc[(evaluable.probability < threshold) & evaluable.profit_group.eq("負獲利")]
    low3008 = low.loc[low.pair_id.str.split("-").apply(lambda stocks: "3008" in stocks)]
    shown = ["fold", "date", "pair_id", "probability", "Backtest_Profit"]
    print(f"低機率 × 負獲利共 {len(low)} 筆，其中包含 3008 的有 {len(low3008)} 筆（顯示最虧前10筆）：")
    display(low3008.nsmallest(10, "Backtest_Profit")[shown])
    print("高機率 × 負獲利，虧損最多前10筆：")
    display(evaluable.loc[(evaluable.probability >= threshold) & evaluable.profit_group.eq("負獲利")].nsmallest(10, "Backtest_Profit")[shown])
    return table


def cumulative_thresholds(detail):
    dates = pd.Index(sorted(detail.date.unique()), name="date")
    eligible = detail.loc[detail.evaluable & detail.traded]
    daily = pd.DataFrame({"unfiltered_evaluable": eligible.groupby("date").Backtest_Profit.sum().reindex(dates, fill_value=0.)})
    columns = {}
    for percent in range(101):
        kept = eligible.loc[eligible.probability >= percent/100]
        columns[f"threshold_{percent:03d}pct"] = kept.groupby("date").Backtest_Profit.sum().reindex(dates, fill_value=0.)
    daily = pd.concat([daily, pd.DataFrame(columns)], axis=1)
    return daily, daily.cumsum()


def plot_profit_sweep(detail, output, label):
    from matplotlib.colors import Normalize
    from matplotlib.cm import ScalarMappable
    output = Path(output); output.mkdir(parents=True, exist_ok=True)
    daily, cumulative = cumulative_thresholds(detail)
    if cumulative.empty:
        print(f"No dates to plot: {label}"); return
    dates = pd.to_datetime(cumulative.index, format="%Y%m%d")
    dates = dates.insert(0, dates[0]-pd.Timedelta(days=1))
    fig, ax = plt.subplots(figsize=(15, 7)); cmap = plt.get_cmap("turbo"); norm = Normalize(0, 100)
    for p in range(101):
        ax.plot(dates, np.r_[0., cumulative[f"threshold_{p:03d}pct"]], color=cmap(norm(p)), linewidth=1., alpha=.8)
    ax.plot(dates, np.r_[0., cumulative.unfiltered_evaluable], color="black", linestyle="--", linewidth=2., label="Unfiltered GGWP (same evaluable trades)")
    fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), ax=ax).set_label("Keep probability >= threshold (%)")
    ax.set(title=label, xlabel="Date", ylabel="Cumulative P&L (record units)")
    ax.grid(alpha=.2); ax.axhline(0, color="gray", linewidth=.7); ax.legend()
    fig.tight_layout(); fig.savefig(output / "cumulative_thresholds.png", dpi=140); plt.show(); plt.close(fig)
    with pd.ExcelWriter(output / "threshold_profit.xlsx", engine="openpyxl") as writer:
        daily.to_excel(writer, sheet_name="daily_profit")
        cumulative.to_excel(writer, sheet_name="cumulative_profit")
        cumulative.iloc[-1].rename("final_profit").to_frame().to_excel(writer, sheet_name="final_profit")
    daily.to_csv(output / "daily_profit.csv"); cumulative.to_csv(output / "cumulative_profit.csv")
    print("未篩選與各門檻使用相同可評估交易範圍；排除交易另列。此圖是既有 Test 損益的事後比較。")
    return cumulative


def plot_rolling_profit(detail, run):
    results = {}
    for fold, frame in detail.groupby("fold", sort=True):
        results[fold] = plot_profit_sweep(frame, Path(run) / fold / "profit_comparison", fold)
    results["combined"] = plot_profit_sweep(detail, Path(run) / "combined_profit", "Rolling Test 2014-2016 | all evaluable cointegrated pairs")
    return results


def plot_largest_losses(folder, n=10):
    records = load_ggwp_records(folder)
    rows = records.loc[records.traded & (records.Backtest_Profit < 0)].nsmallest(n, "Backtest_Profit")
    print(rows[["date", "pair_id", "Backtest_Profit"]].to_string(index=False))
    for row in rows.itertuples():
        plot_date_pair(folder, row.date, row.pair_id)
    return rows


def plot_pair_extremes(folder, pair_id="3008-5880"):
    records = load_ggwp_records(folder)
    pair = records.loc[records.pair_id.eq(pair_id) & records.traded]
    if pair.empty:
        print(f"No traded GGWP records for {pair_id}"); return
    for label, row in [("Highest profit", pair.loc[pair.Backtest_Profit.idxmax()]),
                       ("Lowest profit", pair.loc[pair.Backtest_Profit.idxmin()])]:
        print(label, row.date, pair_id, row.Backtest_Profit)
        plot_date_pair(folder, row.date, pair_id)


def plot_year_spread(folder, pair_id="2891-3008", highlight_date="20151019"):
    config = read_json(Path(folder) / "config.json")
    candidates = read_meta(Path(config["bank_directory"]) / "candidates.csv")
    rows = candidates.loc[candidates.pair_id.eq(pair_id) & candidates.date.between(*config["split"]["test"])].sort_values("date")
    rows = filter_saved_test_rows(folder, rows)
    if rows.empty:
        print(f"No valid daily weights/prices for {pair_id} in this Test year"); return
    bank = DayBank(config["bank_directory"])
    fig, ax = plt.subplots(figsize=(15, 5))
    for row in rows.itertuples():
        prices = bank.pair(row)[1]
        times = pd.to_datetime(row.date) + pd.to_timedelta(np.arange(250)+9*60+16, unit="m")
        mark = row.date == highlight_date
        ax.plot(times, np.log(prices) @ np.array([row.w1, row.w2]), color="crimson" if mark else "steelblue",
                alpha=1 if mark else .5, linewidth=1.5 if mark else .7, label=highlight_date if mark else None)
    ax.set(title=f"{pair_id} | {config['split']['test']} | same-date weights (may differ across days)", xlabel="Date", ylabel="Spread")
    if highlight_date in set(rows.date):
        ax.axvspan(pd.to_datetime(highlight_date), pd.to_datetime(highlight_date)+pd.Timedelta(days=1), color="red", alpha=.15)
        ax.legend()
    ax.grid(alpha=.2); fig.tight_layout(); plt.show(); plt.close(fig)
