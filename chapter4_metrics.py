"""Chapter 4 report from saved rolling results. Never trains or generates paths.

Reference: NYCU_thesis_template (2).pdf, printed pp.75-112, equations 4.13-4.111.
All output labels are English. Trade metrics use OPEN trades; distribution metrics
use all successfully evaluated Date-Pairs, regardless of GGWP trade decisions.
"""
from pathlib import Path
import hashlib
import json
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import rolling_sigmmd as rs
from ggwp_threshold_summary import OPEN_NOTES, load_records, removal_statistics


def divide(a, b):
    return float(a / b) if b else np.nan


def trade_metrics(frame, calendar):
    """Equations 4.66-4.81: initial CP=0, positive amount drawdown."""
    if not frame.note.isin(OPEN_NOTES).all():
        raise ValueError("Chapter 4 trade metrics require opened trades only")
    p = frame.Backtest_Profit
    n, wins, losses = len(frame), int(p.gt(0).sum()), int(p.lt(0).sum())
    pos, neg = float(p[p > 0].sum()), float(p[p < 0].sum())
    daily = frame.groupby('date')[['Backtest_Profit', 'Capital']].sum().reindex(calendar, fill_value=0.)
    curve = daily.Backtest_Profit.cumsum().to_numpy()
    peak = np.maximum.accumulate(np.r_[0., curve])[1:]
    returns = np.divide(daily.Backtest_Profit, daily.Capital, out=np.zeros(len(daily)), where=daily.Capital.to_numpy() != 0)
    sd = np.std(returns)
    downside = np.sqrt(np.mean(np.minimum(returns, 0.) ** 2))
    stats = {'Total Open': n, 'Winning Trades': wins, 'Losing Trades': losses,
             'Zero-P&L Trades': n - wins - losses, 'Win Rate': divide(wins, n),
             'Normal Close Rate': divide(frame.note.eq('Normal_Close').sum(), n),
             'Positive P&L': pos, 'Negative P&L': neg, 'Total Profit': pos + neg,
             'Average Profit per Open': divide(pos + neg, n), 'Profit Factor': divide(pos, -neg),
             'Maximum Drawdown': float(np.max(peak - curve)) if len(curve) else 0.,
             'Sharp ratio(daily)': divide(np.mean(returns) * np.sqrt(252), sd),
             'Sortino ratio(daily)': divide(np.mean(returns) * np.sqrt(252), downside)}
    return stats, pd.Series(curve, index=calendar, name='Cumulative Profit')


def exclusion_metrics(base, removed):
    values = removal_statistics(base, removed)
    result = {}
    for prefix in ['Baseline', 'Removed', 'Retained']:
        for src, dst in [('Open count', 'Total Open'), ('Win count', 'Winning Trades'),
                         ('Loss count', 'Losing Trades'), ('Zero-P&L open count', 'Zero-P&L Trades'),
                         ('Positive P&L', 'Positive P&L'), ('Negative P&L', 'Negative P&L'), ('Net P&L', 'Total Profit')]:
            result[f'{prefix} {dst}'] = values[f'{prefix} {src}']
    for symbol, metric in [('TER', 'Open count'), ('WER', 'Win count'), ('LER', 'Loss count'),
                           ('PAR', 'Positive P&L'), ('LAR', 'Negative P&L')]:
        result[symbol] = values[f'{metric} removed ratio']
    return result


def probability_metrics(metrics, bins=10):
    """Equations 4.39-4.43. Fixed [0,.1), ... [.9,1] bins include p=1."""
    valid = metrics.reversion_status.eq('ok') & metrics.probability.between(0, 1)
    data = metrics.loc[valid].copy()
    labels = data.true_returned.astype(str).str.lower().map({'true': 1., 'false': 0., '1': 1., '0': 0., '1.0': 1., '0.0': 0.})
    if labels.isna().any():
        raise ValueError('An evaluable probability has a missing/invalid true reversion event')
    p, y = data.probability.to_numpy(), labels.to_numpy()
    index = np.minimum((p * bins).astype(int), bins - 1)
    rows = []
    for b in range(bins):
        mask = index == b
        rows.append({'Bin': b + 1, 'Lower': b / bins, 'Upper': (b + 1) / bins,
                     'Upper inclusive': b == bins - 1, 'Date-Pairs': int(mask.sum()),
                     'Mean predicted probability': p[mask].mean() if mask.any() else np.nan,
                     'Observed reversion rate': y[mask].mean() if mask.any() else np.nan})
    return {'Evaluable Date-Pairs': len(data), 'Unscorable Date-Pairs': len(metrics) - len(data),
            'Brier Score': float(np.mean((p - y) ** 2)) if len(data) else np.nan,
            'Mean predicted probability': p.mean() if len(data) else np.nan,
            'Observed reversion rate': y.mean() if len(data) else np.nan}, pd.DataFrame(rows)


def load_fold(folder):
    folder = Path(folder)
    config = rs.read_json(folder / 'config.json')
    metadata, _ = rs.completed_predictions(folder)
    evaluation = rs.read_json(folder / 'evaluation/evaluation_config.json')
    if evaluation.get('status') != 'completed' or evaluation['generation_hash'] != rs.sha256(folder / 'test_generation/generation_config.json'):
        raise ValueError(f'Stale or incomplete evaluation: {folder}; run Cell 8 first')
    metrics = rs.read_meta(folder / 'evaluation/prediction_metrics.csv')
    metrics = rs.filter_saved_test_rows(folder, metrics)
    generated = metadata.loc[metadata.status.eq('generated')]
    keys = lambda f: set(zip(f.date, f.pair_id))
    if metrics.duplicated(['date', 'pair_id']).any() or keys(metrics) != keys(generated):
        raise ValueError(f'Prediction metrics do not cover saved generated cases: {folder}')
    records = load_records(config['ggwp_record'])
    if not records.date.between(*config['split']['test']).all():
        raise ValueError('Wrong GGWP Test period')
    merged = records.merge(metrics[['date', 'pair_id', 'probability', 'reversion_status']], on=['date', 'pair_id'], how='left', validate='one_to_one')
    merged['evaluable'] = merged.reversion_status.eq('ok') & merged.probability.between(0, 1)
    merged['exclusion_reason'] = merged.reversion_status.fillna('missing_prediction_or_invalid_data')
    skips = rs.saved_test_exclusions(folder)
    lookup = skips[skips.split.eq('test')].set_index(['date', 'pair_id']).reason.to_dict()
    for i in merged.index[~merged.evaluable]:
        pair = merged.at[i, 'pair_id']; key = (merged.at[i, 'date'], pair)
        merged.at[i, 'exclusion_reason'] = ('unseen_pair_id' if pair not in config['pair_id_to_index'] else lookup.get(key, merged.at[i, 'exclusion_reason']))
    if ((merged.Backtest_Profit != 0) & ~merged.note.isin(OPEN_NOTES)).any():
        raise ValueError('Nonzero P&L in an unopened GGWP record')
    year = config['split']['test'][0][:4]
    return dict(folder=folder, config=config, metadata=metadata, generated=generated, metrics=metrics,
                records=merged, skips=skips, year=year, calendar=sorted(records.date.unique()))


def trading_tables(folds, threshold):
    frames = {f['year']: (f['records'], f['calendar']) for f in folds}
    all_records = pd.concat([f['records'] for f in folds], ignore_index=True)
    if all_records.duplicated(['date', 'pair_id']).any():
        raise ValueError('Overlapping Test years')
    frames['2014-2016'] = (all_records, sorted(all_records.date.unique()))
    performance, stages, sweep, groups, top, top_summary, full_top, reasons, curves = [], [], [], [], [], [], [], [], []
    threshold_curves = {}
    for year, (records, calendar) in frames.items():
        opened = records.loc[records.note.isin(OPEN_NOTES)]
        eligible = opened.loc[opened.evaluable]
        excluded = opened.loc[~opened.evaluable]
        kept = eligible.loc[eligible.probability >= threshold]
        removed = eligible.loc[eligible.probability < threshold]
        assert len(opened) == len(excluded) + len(removed) + len(kept)
        for stage, base, drop in [('Stage 1', opened, excluded), ('Stage 2', eligible, removed),
                                  ('Combined exclusions', opened, pd.concat([excluded, removed]))]:
            stages.append(dict(Year=year, Stage=stage, Threshold=threshold, **exclusion_metrics(base, drop)))
        baseline_stats, _ = trade_metrics(eligible, calendar)
        for label, frame in [('Full GGWP', opened), ('Evaluable GGWP', eligible), ('GGWP + Joint Sig-MMD', kept)]:
            stats, curve = trade_metrics(frame, calendar)
            performance.append(dict(Year=year, Method=label, Threshold=threshold if label.endswith('Sig-MMD') else np.nan, **stats))
            curves.append(pd.DataFrame({'Year': year, 'Date': calendar, 'Method': label, 'Cumulative Profit': curve.values}))
        daily_sweep = {'Date': calendar}
        for pct in range(101):
            cutoff = pct / 100
            subset = eligible.loc[eligible.probability >= cutoff]
            drop = eligible.loc[eligible.probability < cutoff]
            stats, curve = trade_metrics(subset, calendar)
            ratio = exclusion_metrics(eligible, drop)
            sweep.append(dict(Year=year, Threshold=cutoff, **stats, **ratio,
                              TRR=divide(len(subset), len(eligible)), WTR=1-ratio['WER'], LTR=ratio['LER'],
                              **{'Delta Profit': stats['Total Profit'] - baseline_stats['Total Profit']}))
            daily_sweep[f'p>={pct:03d}%'] = curve.values
        # Keep every date and all 101 cumulative curves in an exported CSV.
        threshold_curves[year] = pd.DataFrame(daily_sweep)
        for name, mask in [('G1', (eligible.probability >= threshold) & (eligible.Backtest_Profit > 0)),
                           ('G2', (eligible.probability >= threshold) & (eligible.Backtest_Profit < 0)),
                           ('G3', (eligible.probability < threshold) & (eligible.Backtest_Profit > 0)),
                           ('G4', (eligible.probability < threshold) & (eligible.Backtest_Profit < 0)),
                           ('Zero-P&L retained', (eligible.probability >= threshold) & (eligible.Backtest_Profit == 0)),
                           ('Zero-P&L excluded', (eligible.probability < threshold) & (eligible.Backtest_Profit == 0))]:
            group = eligible.loc[mask]
            groups.append(dict(Year=year, Group=name, Threshold=threshold, Trades=len(group), **{'Total Profit': group.Backtest_Profit.sum()}))
        for reason, part in excluded.groupby('exclusion_reason'):
            reasons.append(dict(Year=year, Reason=reason, **exclusion_metrics(opened, part)))
        if year == '2014-2016':
            continue
        worst = eligible.loc[eligible.Backtest_Profit < 0].sort_values(['Backtest_Profit', 'date', 'pair_id']).head(10).copy()
        worst['Year'] = year; worst['Rank'] = np.arange(1, len(worst)+1)
        worst['Removed by threshold'] = worst.probability < threshold
        top.append(worst)
        loss_abs = -worst.Backtest_Profit.sum()
        top_summary.append(dict(Year=year, Threshold=threshold, **{'Top loss count': len(worst),
            'Removed count': int(worst['Removed by threshold'].sum()),
            'Retained count': int((~worst['Removed by threshold']).sum()),
            'LER10': divide(worst['Removed by threshold'].sum(), len(worst)),
            'LAR10': divide(-worst.loc[worst['Removed by threshold'], 'Backtest_Profit'].sum(), loss_abs)}))
        all_worst = opened.loc[opened.Backtest_Profit < 0].sort_values(['Backtest_Profit', 'date', 'pair_id']).head(10).copy()
        all_worst['Year'] = year
        all_worst['Decision'] = np.where(~all_worst.evaluable, 'Stage 1 exclusion', np.where(all_worst.probability < threshold, 'Stage 2 exclusion', 'Retained'))
        full_top.append(all_worst)
    tables = {'Trading_performance': pd.DataFrame(performance), 'Two_stage_ratios': pd.DataFrame(stages),
              'Thresholds_0_100': pd.DataFrame(sweep), 'Four_groups': pd.DataFrame(groups),
              'Top10_summary': pd.DataFrame(top_summary), 'Top10_evaluable': pd.concat(top, ignore_index=True),
              'Top10_full_GGWP': pd.concat(full_top, ignore_index=True), 'Stage1_reasons': pd.DataFrame(reasons),
              'Selected_cumulative': pd.concat(curves, ignore_index=True)}
    return tables, threshold_curves


def saved_evaluation_tables(folds, bins):
    coverage, training, settings, scalers, scores, calibration, intervals, corr, histories = [], [], [], [], [], [], [], [], []
    for f in folds:
        folder, config, year = f['folder'], f['config'], f['year']
        skipped_test = f['skips'].loc[f['skips'].split.eq('test')]
        candidate = len(f['metadata']) + len(skipped_test)
        train = rs.read_meta(folder / 'train_date_pairs.csv'); valid = rs.read_meta(folder / 'valid_date_pairs.csv')
        coverage.append(dict(Year=year, **{'Train pairs': config['n_pairs'], 'Train Date-Pairs': len(train),
            'Valid Date-Pairs': len(valid), 'Candidate Test Date-Pairs': candidate,
            'Eligible Test Date-Pairs': len(f['metadata']), 'Generated Date-Pairs': len(f['generated']),
            'Failed generations': len(f['metadata']) - len(f['generated']),
            'Unknown Test Date-Pairs': int(skipped_test.reason.eq('unseen_pair_id').sum()),
            'Test pair coverage': divide(len(f['metadata']), candidate)}))
        history = pd.read_csv(folder / 'loss_history.csv')
        best = history.loc[history.epoch.eq(config['best_epoch'])]
        if len(best) != 1 or not np.isclose(best.valid_loss.iloc[0], config['best_valid_loss']):
            raise ValueError('Best checkpoint metadata disagrees with loss history')
        training.append(dict(Year=year, **{'Best Epoch': config['best_epoch'], 'Stopping Epoch': int(history.epoch.max()),
            'Best Train loss': float(best.train_loss.iloc[0]), 'Best Valid loss': config['best_valid_loss'],
            'Training seconds': np.nan, 'Training time status': 'Not logged in saved training artifacts'}))
        histories.append(history.assign(Year=year))
        for key, value in config['settings'].items():
            settings.append(dict(Year=year, Parameter=key, Value=json.dumps(value)))
        scalers.append(pd.read_csv(folder / 'scaler.csv').assign(Year=year))
        score, bins_frame = probability_metrics(f['metrics'], bins)
        scores.append(dict(Year=year, **score)); calibration.append(bins_frame.assign(Year=year))
        stock = rs.read_meta(folder / 'evaluation/stock_intervals.csv')
        stock['stock'] = stock.stock.astype(str)
        stock = stock.merge(f['generated'][['date', 'pair_id', 'stock1', 'stock2']], on=['date', 'pair_id'], validate='many_to_one')
        if len(stock) != 2 * len(f['generated']) or stock.duplicated(['date', 'pair_id', 'stock']).any():
            raise ValueError('Stock interval records incomplete or duplicated')
        stock['Variable'] = np.where(stock.stock == stock.stock1.astype(str), 'Stock 1', 'Stock 2')
        if (~((stock.stock == stock.stock1.astype(str)) | (stock.stock == stock.stock2.astype(str)))).any():
            raise ValueError('Stock interval identity mismatch')
        for variable, part in stock.groupby('Variable'):
            if not np.isfinite(part[['coverage', 'mean_width']]).all().all() or not part.coverage.between(0, 1).all():
                raise ValueError('Invalid interval summaries')
            intervals.append(dict(Year=year, Variable=variable, **{'Date-Pairs': len(part),
                'PICP': part.coverage.mean(), 'MPIW': part.mean_width.mean(), 'Status': 'Complete saved evaluation'}))
        evaluation = rs.read_json(folder / 'evaluation/evaluation_config.json')
        if evaluation.get('test_scope_hash') != rs.test_scope_hash(folder):
            # Old pooled correlations cannot be filtered by pair alone: the same
            # pair can be Model 1-3 on one date and Model 4/5 on another date.
            corr.append(dict(Year=year, Features='All six correlations', Observations=0,
                Mean=np.nan, Std=np.nan, Status='Pending Model 1-3 saved-path scan or evaluation'))
            continue
        pair_corr = pd.read_excel(folder / 'evaluation/conditional_correlations.xlsx')
        for a, b in rs.CORR_PAIRS:
            label = f'{rs.FEATURES[a]}__{rs.FEATURES[b]}'
            n = pair_corr.n_parameter_observations.to_numpy(dtype=float)
            avg = pair_corr[label + '_mean'].to_numpy(); sd = pair_corr[label + '_std'].to_numpy()
            mean = np.sum(n * avg) / n.sum()
            m2 = np.sum((n-1) * sd**2 + n * (avg - mean)**2)
            corr.append(dict(Year=year, Features=label, Observations=int(n.sum()), Mean=mean, Std=np.sqrt(m2/(n.sum()-1))))
    all_metrics = pd.concat([f['metrics'] for f in folds], ignore_index=True)
    score, bins_frame = probability_metrics(all_metrics, bins)
    scores.append(dict(Year='2014-2016', **score)); calibration.append(bins_frame.assign(Year='2014-2016'))
    return {'Data_coverage': pd.DataFrame(coverage), 'Training_results': pd.DataFrame(training),
            'Model_settings': pd.DataFrame(settings), 'Train_scalers': pd.concat(scalers, ignore_index=True),
            'Loss_history': pd.concat(histories, ignore_index=True), 'Reversion_scores': pd.DataFrame(scores),
            'Calibration': pd.concat(calibration, ignore_index=True), 'Prediction_intervals': pd.DataFrame(intervals),
            'Conditional_correlations': pd.DataFrame(corr)}


def path_statistics(row, saved):
    """Read saved paths only. Pointwise spread quantiles cannot be inferred from stock bands."""
    paths, truth = saved['generated_prices'], saved['raw_prices']
    if paths.shape != (200, 100, 2) or truth.shape != (250, 2):
        raise ValueError('Expected 200 paths x 100 minutes and 250 observed prices')
    spread = np.log(paths) @ np.array([row.w1, row.w2])
    observed = np.log(truth[150:]) @ np.array([row.w1, row.w2])
    lower, upper = np.quantile(spread, [.025, .975], axis=0)
    stats = dict(date=str(row.date), pair_id=row.pair_id, PICP=float(((observed >= lower) & (observed <= upper)).mean()),
                 MPIW=float((upper-lower).mean()))
    # Each case has 200 samples per minute. SD cache uses ddof=0; correlation uses ddof=1.
    mean = np.column_stack([saved['conditional_std_mean'], saved['correlation_mean']]).astype(float)
    var = np.column_stack([saved['conditional_std_std']**2, saved['correlation_std']**2 * (199/200)]).astype(float)
    if mean.shape != (100, 10) or not np.isfinite(mean).all() or not np.isfinite(var).all():
        raise ValueError('Invalid saved conditional parameter moments')
    with np.errstate(over='ignore', invalid='ignore'):
        medrv = np.exp(saved['generated_features'][:, :, [1, 3]].astype(float))
        true_medrv = np.exp(saved['true_features'][:, [1, 3]].astype(float))
    medrv_valid = np.isfinite(medrv).all(axis=(0, 1)) & np.isfinite(true_medrv).all(axis=0)
    medrv_values = np.full((100, 4), np.nan)
    for asset in range(2):
        if medrv_valid[asset]:
            medrv_values[:, asset] = medrv[:, :, asset].mean(axis=0)
            medrv_values[:, asset+2] = true_medrv[:, asset]
    return stats, mean, var + mean**2, medrv_values


def scan_saved_paths(fold, output):
    """Resumable monthly aggregates, fingerprinted to the generation/checkpoint/index.
    Missing/corrupt paths raise; never silently discard or resample them.
    """
    folder, year = fold['folder'], fold['year']
    cache = Path(output) / 'path_cache' / folder.name
    cache.mkdir(parents=True, exist_ok=True)
    fingerprint = hashlib.sha256(('chapter4-path-model123-v1|' + rs.test_scope_hash(folder) + rs.sha256(folder / 'test_generation/generation_config.json') +
                                 rs.sha256(folder / 'test_generation/prediction_index.csv') +
                                 rs.sha256(folder / 'test_date_pairs.csv')).encode()).hexdigest()
    completed = []
    for month, data in fold['generated'].groupby(fold['generated'].date.str[:6], sort=True):
        npz_path, csv_path, info_path = (cache / f'{month}{suffix}' for suffix in ['.npz', '.csv', '.json'])
        if info_path.exists() and npz_path.exists() and csv_path.exists():
            info = rs.read_json(info_path)
            if (info.get('fingerprint') == fingerprint and info.get('cases') == len(data)
                    and info.get('npz_hash') == rs.sha256(npz_path) and info.get('csv_hash') == rs.sha256(csv_path)):
                print(f'Chapter 4 cached {year}/{month}: {len(data)} Date-Pairs', flush=True)
                completed.append((npz_path, csv_path)); continue
        sums = np.zeros((100, 10)); seconds = np.zeros_like(sums)
        medrv_sum = np.zeros((100, 4)); medrv_n = np.zeros((100, 4), dtype=np.int64)
        rows, last = [], time.monotonic()
        for i, row in enumerate(data.itertuples(index=False), 1):
            saved = rs.prediction_payload(folder, row)
            stats, mean, second, medrv = path_statistics(row, saved)
            rows.append(stats); sums += mean; seconds += second
            finite = np.isfinite(medrv); medrv_sum += np.where(finite, medrv, 0.); medrv_n += finite
            if time.monotonic() - last >= 20:
                print(f'Chapter 4 scanning {year}/{month}: {i}/{len(data)} saved paths', flush=True)
                last = time.monotonic()
        tmp_csv = csv_path.with_suffix('.tmp.csv'); pd.DataFrame(rows).to_csv(tmp_csv, index=False); tmp_csv.replace(csv_path)
        tmp_npz = npz_path.with_suffix('.tmp.npz')
        np.savez_compressed(tmp_npz, n=len(data), sums=sums, seconds=seconds, medrv_sum=medrv_sum, medrv_n=medrv_n)
        tmp_npz.replace(npz_path)
        rs.write_json(info_path, dict(fingerprint=fingerprint, cases=len(data), npz_hash=rs.sha256(npz_path), csv_hash=rs.sha256(csv_path)))
        completed.append((npz_path, csv_path))
        print(f'Chapter 4 saved {year}/{month}: {len(data)} Date-Pairs', flush=True)
    n = 0; sums = np.zeros((100, 10)); seconds = np.zeros_like(sums)
    medrv_sum = np.zeros((100, 4)); medrv_n = np.zeros((100, 4), dtype=np.int64); spreads = []
    for npz_path, csv_path in completed:
        with np.load(npz_path) as z:
            n += int(z['n']); sums += z['sums']; seconds += z['seconds']
            medrv_sum += z['medrv_sum']; medrv_n += z['medrv_n']
        spreads.append(pd.read_csv(csv_path, dtype={'date': str, 'pair_id': str}))
    if n != len(fold['generated']) or n == 0:
        raise ValueError('Path scan did not cover all generated Date-Pairs')
    spread = pd.concat(spreads, ignore_index=True)
    spread.to_csv(Path(output) / f'spread_intervals_{year}.csv', index=False)
    mean, second = sums/n, seconds/n
    std = np.sqrt(np.maximum(0., second - mean**2) * (n*200/(n*200-1)))
    labels = list(rs.FEATURES) + [f'{rs.FEATURES[a]}__{rs.FEATURES[b]}' for a, b in rs.CORR_PAIRS]
    horizon = []
    for j, label in enumerate(labels):
        for h in range(100):
            horizon.append(dict(Year=year, Kind='Conditional SD' if j < 4 else 'Conditional correlation',
                                Feature=label, Minute=151+h, Mean=mean[h,j], Std=std[h,j], Observations=n*200))
    pooled_mean = mean.mean(axis=0)
    pooled_std = np.sqrt(np.maximum(0., second.mean(axis=0)-pooled_mean**2) * (n*200*100/(n*200*100-1)))
    parameters = pd.DataFrame([dict(Year=year, Feature=labels[j], Mean=pooled_mean[j], Std=pooled_std[j],
                                    Observations=n*200*100, Kind='Conditional SD' if j < 4 else 'Conditional correlation') for j in range(10)])
    medrv = pd.DataFrame([dict(Year=year, Variable=label, Minute=151+h,
        Mean=divide(medrv_sum[h,j], medrv_n[h,j]), **{'Valid Date-Pairs': int(medrv_n[h,j]),
        'Nonfinite Date-Pairs': n-int(medrv_n[h,j])})
        for j, label in enumerate(['Generated Stock 1 MedRV', 'Generated Stock 2 MedRV', 'True Stock 1 MedRV', 'True Stock 2 MedRV']) for h in range(100)])
    interval = dict(Year=year, Variable='Spread', **{'Date-Pairs': n, 'PICP': spread.PICP.mean(),
                    'MPIW': spread.MPIW.mean(), 'Status': 'Complete saved-path scan'})
    return interval, parameters, pd.DataFrame(horizon), medrv


def reference_tables(folds, run, threshold, bins, path_scan):
    return {
        'Dataset_settings': pd.DataFrame([
            ('Market', 'Taiwan stocks'), ('Input years', '2013-2016'), ('Test years', '2014-2016'),
            ('Raw observations per day', '271 (thesis specification)'), ('Dropped opening observations', '16'),
            ('Dropped closing observations', '5'), ('History / Future', '150 / 100 minutes'),
            ('Features', ', '.join(rs.FEATURES)), ('Rolling MedRV window', '10'), ('MedRV floor', '1e-8'),
            ('Generated paths per Date-Pair', '200'), ('Pointwise interval', '2.5%-97.5% across paths at EACH minute'),
            ('Test model scope', 'Same-day VECM Models 1, 2, 3 only; excluded Models 4/5'),
            ('Training provenance', 'Original checkpoints reused; historical training may include Models 4/5'),
        ], columns=['Item', 'Value']),
        'Rolling_periods': pd.DataFrame([dict(Year=f['year'], Fold=f['folder'].name,
            Train=' - '.join(f['config']['split']['train']), Valid=' - '.join(f['config']['split']['valid']),
            Test=' - '.join(f['config']['split']['test'])) for f in folds]),
        'Sources': pd.DataFrame([dict(Year=f['year'], GGWP=f['config']['ggwp_record'],
            Checkpoint=str(f['folder'] / 'best_checkpoint.pt'),
            Probabilities=str(f['folder'] / 'evaluation/prediction_metrics.csv'),
            Saved_paths=str(f['folder'] / 'test_generation')) for f in folds]),
        'Chapter4_index': pd.DataFrame([
            ('4.1 / Table 5', 'Dataset_settings'), ('4.2 / Tables 6-9', 'Rolling_periods; Data_coverage; Model_settings; Training_results; Train_scalers; Loss_history'),
            ('4.3.1 / Eqs 4.18-4.19', 'case_plots/: 200 paths, mean, truth, daily-weight spread'),
            ('4.3.2 / Table 10', 'Prediction_intervals: PICP, MPIW for both stocks and spread'),
            ('4.3.3 / Table 11', 'Conditional_correlations; Conditional_parameters; Parameter_horizon; MedRV_horizon'),
            ('4.3.4 / Eqs 4.39-4.43', 'Reversion_scores; Calibration'),
            ('4.4 / Tables 12-13', 'Two_stage_ratios: Stage 1; Stage1_reasons'),
            ('4.4 / Tables 14-17', 'Trading_performance; Selected_cumulative'),
            ('4.5 / Tables 18-20', 'Thresholds_0_100; Two_stage_ratios; cumulative_thresholds_YEAR.csv'),
            ('4.5 / Tables 21-24', 'Four_groups; Thresholds_0_100: WTR, LTR'),
            ('4.5 / Table 25', 'Top10_summary; Top10_evaluable; Top10_full_GGWP; Case_parameters; case_plots/'),
        ], columns=['Thesis section', 'Report location']),
        'Definitions': pd.DataFrame([
            ('Reference', 'NYCU_thesis_template (2).pdf, Chapter 4, printed pp.75-112'),
            ('Run', str(run)), ('Threshold', str(threshold)), ('Calibration bins', f'{bins} equal-width bins; left inclusive, last bin includes 1'),
            ('Trade denominator', 'Actual opened trades ONLY: Normal_Close, Stop_Loss, Exit. No-trade records excluded from ALL trading ratios.'),
            ('Stage 1', 'Full opened GGWP -> evaluable opened GGWP; denominator is full opened GGWP.'),
            ('Stage 2', 'Evaluable opened GGWP -> probability >= threshold; denominator excludes all Stage 1 exclusions.'),
            ('Combined exclusions', 'Calculate directly from total removed/full baseline. Do not add Stage 1 and Stage 2 ratios.'),
            ('TER / WER / LER', 'Removed open / baseline open; removed wins / baseline wins; removed losses / baseline losses.'),
            ('PAR / LAR', 'Removed positive amount / baseline positive amount; absolute removed losses / absolute baseline losses.'),
            ('TRR / WTR / LTR', 'Open retained / evaluable open; wins retained / evaluable wins; losses removed / evaluable losses.'),
            ('Profit Factor', 'Positive P&L / absolute negative P&L. Zero denominator is undefined/blank, including no-loss samples.'),
            ('Drawdown', 'Positive maximum peak-to-trough amount including initial cumulative P&L=0 (Eq 4.81). Deliberately differs from legacy negative MDD; no MDD_percent.'),
            ('Daily risk metrics', 'Optional Sharpe/Sortino use daily retained P&L / retained Capital, all original GGWP dates, sqrt(252); zero denominators blank.'),
            ('Merged years', 'Recompute pooled counts/amounts; daily cumulative profit continues across years; do not average yearly ratios or drawdowns.'),
            ('Probability evaluation', 'All generated Date-Pairs with valid probability and matching true reversion label; not restricted to opened GGWP trades. True reversion is NOT positive trading P&L.'),
            ('Prediction intervals', 'PICP counts covered minutes / (100 * Date-Pairs). MPIW averages pointwise widths; raw price/spread units differ. Not a simultaneous 100-minute confidence band.'),
            ('Conditional parameters', 'Pre-draw LL^T correlations and original-scale conditional SD; not empirical correlations or total multi-step price uncertainty. Pool moments with observation counts.'),
            ('MedRV', 'exp(generated logMedRV), in variance units, NOT square-root volatility. Overflow cases are explicitly counted; no clipping.'),
            ('Missing training time', 'Training duration was not saved; left blank with a status. No inference from file timestamps.'),
            ('Path statistics requested', str(path_scan)),
            ('Cache', 'Monthly derived-statistics cache checks source generation/index/metadata and cache hashes. Missing paths raise; no regeneration.'),
            ('Threshold interpretation', 'Descriptive Test sweep; no automatic best-threshold selection or claim of prospective performance.'),
            ('Amount units', 'Original GGWP Backtest_Profit units; no currency conversion or capital reallocation.'),
        ], columns=['Item', 'Definition'])}


def write_report(tables, output):
    from openpyxl.styles import Alignment, Font, PatternFill
    output = Path(output); output.mkdir(parents=True, exist_ok=True)
    path = output / 'Chapter4_metrics.xlsx'; tmp = path.with_suffix('.tmp.xlsx')
    ratios = {'TER', 'WER', 'LER', 'PAR', 'LAR', 'TRR', 'WTR', 'LTR', 'LER10', 'LAR10', 'Threshold',
              'Win Rate', 'Normal Close Rate', 'PICP', 'Test pair coverage', 'Mean predicted probability', 'Observed reversion rate'}
    with pd.ExcelWriter(tmp, engine='openpyxl') as writer:
        for title, frame in tables.items():
            if len(frame) >= 1048576:
                raise ValueError(f'Table too large for Excel: {title}; use the detailed CSV')
            frame.to_csv(output / f'{title}.csv', index=False, encoding='utf-8-sig')
            frame.to_excel(writer, sheet_name=title, index=False)
            ws = writer.sheets[title]; ws.freeze_panes = 'C2'; ws.auto_filter.ref = ws.dimensions
            ws.row_dimensions[1].height = 42
            for cell in ws[1]:
                ws.column_dimensions[cell.column_letter].width = 24
                cell.fill = PatternFill('solid', fgColor='203864'); cell.font = Font(bold=True, color='FFFFFF')
                cell.alignment = Alignment(wrap_text=True)
            for row in ws.iter_rows(min_row=2):
                for cell in row:
                    if isinstance(cell.value, (int, float)):
                        cell.number_format = '0.00%' if ws.cell(1, cell.column).value in ratios else '#,##0.0000;[Red]-#,##0.0000'
            if title in ['Definitions', 'Chapter4_index']:
                ws.column_dimensions['B'].width = 110
    tmp.replace(path)
    return path


def plot_report(tables, threshold_curves, output, show=True):
    output = Path(output); output.mkdir(parents=True, exist_ok=True)
    def finish(fig, name):
        fig.tight_layout(); fig.savefig(output / f'{name}.png', dpi=130)
        if show: plt.show()
        plt.close(fig)
    fig, axes = plt.subplots(1, 3, figsize=(16, 4))
    for ax, (year, group) in zip(axes, tables['Loss_history'].groupby('Year')):
        ax.plot(group.epoch, group.train_loss, label='Train'); ax.plot(group.epoch, group.valid_loss, label='Valid')
        ax.set(title=year, xlabel='Epoch', ylabel='Joint Sig-MMD loss'); ax.legend(); ax.grid(alpha=.2)
    finish(fig, 'training_loss')
    fig, axes = plt.subplots(1, 2, figsize=(13, 4))
    for year, group in tables['Calibration'].groupby('Year', sort=False):
        axes[0].plot(group['Mean predicted probability'], group['Observed reversion rate'], marker='o', label=year)
        axes[1].plot(group.Bin, group['Date-Pairs'], label=year)
    axes[0].plot([0, 1], [0, 1], 'k--', label='Perfect calibration')
    axes[0].set(xlabel='Mean predicted probability', ylabel='Observed reversion rate', title='Reversion calibration')
    axes[1].set(xlabel='Probability bin', ylabel='Date-Pairs', title='Bin counts')
    for ax in axes: ax.legend(); ax.grid(alpha=.2)
    finish(fig, 'calibration')
    fig, axes = plt.subplots(2, 2, figsize=(15, 9))
    for ax, (year, group) in zip(axes.flat, tables['Selected_cumulative'].groupby('Year', sort=False)):
        for method, data in group.groupby('Method', sort=False):
            ax.plot(pd.to_datetime(data.Date), data['Cumulative Profit'], label=method)
        ax.set(title=year, ylabel='Cumulative P&L'); ax.legend(fontsize=8); ax.grid(alpha=.2)
    finish(fig, 'cumulative_selected')
    fig, axes = plt.subplots(2, 2, figsize=(15, 9))
    for ax, (year, frame) in zip(axes.flat, threshold_curves.items()):
        for pct in range(101):
            ax.plot(pd.to_datetime(frame.Date), frame[f'p>={pct:03d}%'], color=plt.cm.viridis(pct/100), alpha=.55, linewidth=.6)
        full = tables['Selected_cumulative'].query('Year == @year and Method == "Full GGWP"')
        ax.plot(pd.to_datetime(full.Date), full['Cumulative Profit'], color='black', label='Full GGWP', linewidth=1.5)
        ax.set(title=year, ylabel='Cumulative P&L'); ax.legend(); ax.grid(alpha=.2)
    fig.colorbar(plt.cm.ScalarMappable(norm=plt.Normalize(0, 100), cmap='viridis'), ax=axes.ravel().tolist(), label='Threshold (%)', fraction=.02)
    # tight_layout does not support the shared colorbar.
    fig.savefig(output / 'cumulative_all_thresholds.png', dpi=130)
    if show: plt.show()
    plt.close(fig)
    fig, axes = plt.subplots(2, 3, figsize=(16, 8))
    for ax, metric in zip(axes.flat, ['Total Profit', 'Win Rate', 'Maximum Drawdown', 'TRR', 'LAR', 'PAR']):
        for year, group in tables['Thresholds_0_100'].groupby('Year', sort=False):
            ax.plot(group.Threshold, group[metric], label=year)
        ax.set(xlabel='Threshold', ylabel=metric); ax.grid(alpha=.2); ax.legend(fontsize=8)
    finish(fig, 'threshold_sensitivity')
    fig, axes = plt.subplots(1, 2, figsize=(13, 4))
    for variable, part in tables['Prediction_intervals'].groupby('Variable'):
        axes[0].plot(part.Year, part.PICP, marker='o', label=variable)
        axes[1].plot(part.Year, part.MPIW, marker='o', label=variable)
    axes[0].axhline(.95, color='gray', linestyle='--')
    axes[0].set(title='Pointwise PICP', ylim=(0, 1)); axes[1].set(title='MPIW (different units/scales)')
    for ax in axes: ax.legend(); ax.grid(alpha=.2)
    finish(fig, 'prediction_intervals')
    if not tables.get('Parameter_horizon', pd.DataFrame()).empty:
        for year, frame in tables['Parameter_horizon'].groupby('Year'):
            fig, axes = plt.subplots(2, 3, figsize=(16, 8))
            for ax, feature in zip(axes.flat[:4], rs.FEATURES):
                values = frame[(frame.Kind == 'Conditional SD') & (frame.Feature == feature)]
                ax.plot(values.Minute, values.Mean); ax.set(title=feature, xlabel='Minute', ylabel='Mean pre-draw SD'); ax.grid(alpha=.2)
            for feature, values in frame[frame.Kind == 'Conditional correlation'].groupby('Feature'):
                axes.flat[4].plot(values.Minute, values.Mean, label=feature)
            axes.flat[4].set(title='Mean pre-draw correlations', xlabel='Minute'); axes.flat[4].legend(fontsize=6)
            for label, values in tables['MedRV_horizon'].query('Year == @year').groupby('Variable'):
                axes.flat[5].plot(values.Minute, values.Mean, label=label)
            axes.flat[5].set(title='Mean MedRV (variance)', xlabel='Minute'); axes.flat[5].legend(fontsize=6)
            finish(fig, f'conditional_parameters_{year}')


def case_analysis(folds, top_cases, output, count=10):
    """Save case plots for the top evaluable losses; report all 30 case parameters."""
    output = Path(output); output.mkdir(parents=True, exist_ok=True); summaries = []
    for f in folds:
        meta = f['generated'].set_index(['date', 'pair_id'])
        for case in top_cases.loc[top_cases.Year.eq(f['year'])].itertuples(index=False):
            row = meta.loc[(case.date, case.pair_id)].copy()
            row['date'], row['pair_id'] = case.date, case.pair_id
            saved = rs.prediction_payload(f['folder'], row)
            item = dict(Year=f['year'], date=case.date, pair_id=case.pair_id, Rank=case.Rank,
                        probability=case.probability, Backtest_Profit=case.Backtest_Profit)
            stats, means, seconds, _ = path_statistics(row, saved)
            item.update(Spread_PICP=stats['PICP'], Spread_MPIW=stats['MPIW'])
            for j, feature in enumerate(list(rs.FEATURES)+[f'{rs.FEATURES[a]}__{rs.FEATURES[b]}' for a,b in rs.CORR_PAIRS]):
                item[feature + '_mean'] = means[:, j].mean()
                item[feature + '_std'] = np.sqrt(max(0., seconds[:, j].mean() - means[:, j].mean()**2) * (20000/19999))
            summaries.append(item)
            if case.Rank > count: continue
            prices, paths = saved['raw_prices'], saved['generated_prices']; weights = np.array([row.w1, row.w2])
            fig, axes = plt.subplots(4, 2, figsize=(17, 17))
            for ax, true, samples, label in zip(axes.flat[:3],
                    [prices[:,0], prices[:,1], np.log(prices)@weights],
                    [paths[:,:,0], paths[:,:,1], np.log(paths)@weights],
                    [f'Stock {row.stock1}', f'Stock {row.stock2}', 'Spread (same-date weights)']):
                ax.plot(np.arange(1,151), true[:150], color='black', label='History')
                ax.plot(np.arange(150,251), np.column_stack([np.full(200,true[149]),samples]).T, color='royalblue', alpha=.025, linewidth=.5)
                lo, hi = np.quantile(samples,[.025,.975],axis=0)
                ax.fill_between(np.arange(151,251),lo,hi,alpha=.25,color='cornflowerblue',label='Pointwise 95% PI')
                ax.plot(np.arange(151,251),samples.mean(axis=0),color='blue',label='200-path mean')
                ax.plot(np.arange(151,251),true[150:],color='darkorange',label='True future')
                ax.set_title(label); ax.legend(fontsize=7); ax.grid(alpha=.2)
            axes.flat[2].plot(np.arange(1,251),row.intercept+row.slope*np.arange(250),'r--',label='Equilibrium'); axes.flat[2].legend(fontsize=7)
            for j,(a,b) in enumerate(rs.CORR_PAIRS):
                axes.flat[3].plot(np.arange(151,251), saved['correlation_mean'][:,j], label=f'{a+1}-{b+1}')
            axes.flat[3].set_title('Pre-draw conditional correlations'); axes.flat[3].legend()
            for j,ax in enumerate(axes.flat[4:]):
                avg, sd = saved['conditional_std_mean'][:,j], saved['conditional_std_std'][:,j]
                ax.plot(np.arange(151,251), avg); ax.fill_between(np.arange(151,251),np.maximum(0,avg-sd),avg+sd,alpha=.2)
                ax.set_title(f'{rs.FEATURES[j]}: pre-draw SD mean +/- SD'); ax.grid(alpha=.2)
            fig.suptitle(f'{case.date} | {case.pair_id} | P(return)={case.probability:.3f} | P&L={case.Backtest_Profit:.4f}')
            fig.tight_layout(); fig.savefig(output/f'{case.date}_{case.pair_id}.png',dpi=110); plt.close(fig)
        print(f"Chapter 4 case analysis complete: {f['year']}",flush=True)
    return pd.DataFrame(summaries)


def run_report(run, threshold=.75, bins=10, scan_paths=True, case_plots=10, show=True, output=None):
    """Build all Chapter 4 tables. scan_paths=False explicitly produces a partial report."""
    if not np.isfinite(threshold) or not 0 <= threshold <= 1: raise ValueError('Threshold must be in [0,1]')
    if not isinstance(bins, int) or bins < 1: raise ValueError('bins must be a positive integer')
    if not isinstance(case_plots, int) or not 0 <= case_plots <= 10: raise ValueError('case_plots must be 0..10')
    run = Path(run); output = Path(output) if output else run / 'chapter4_report'
    output.mkdir(parents=True, exist_ok=True)
    status_path = output/'report_status.json'
    rs.write_json(status_path, dict(status='running', threshold=threshold, scan_paths=scan_paths))
    try:
        folds = []
        for folder in rs.fold_directories(run):
            print(f'Chapter 4 loading verified saved results: {folder.name}',flush=True)
            folds.append(load_fold(folder))
        tables, threshold_curves = trading_tables(folds, threshold)
        tables.update(saved_evaluation_tables(folds,bins)); tables.update(reference_tables(folds,run,threshold,bins,scan_paths))
        for year, data in threshold_curves.items(): data.to_csv(output/f'cumulative_thresholds_{year}.csv',index=False)
        tables['Status'] = pd.DataFrame([dict(Component='Spread PI / conditional SD horizon / MedRV',Status='Pending saved-path scan')])
        write_report(tables, output)  # Save the completed, inexpensive portion before the full scan.
        print('Chapter 4 trading, calibration and saved interval tables exported.',flush=True)
        path_intervals, parameters, horizons, medrv = [], [], [], []
        if scan_paths:
            for f in folds:
                interval, parameter, horizon, volatility = scan_saved_paths(f,output)
                path_intervals.append(interval); parameters.append(parameter); horizons.append(horizon); medrv.append(volatility)
        else:
            path_intervals = [dict(Year=f['year'],Variable='Spread',**{'Date-Pairs':np.nan,'PICP':np.nan,'MPIW':np.nan,'Status':'Not computed: enable CH4_SCAN_SAVED_PATHS'}) for f in folds]
        tables['Prediction_intervals'] = pd.concat([tables['Prediction_intervals'],pd.DataFrame(path_intervals)],ignore_index=True)
        tables['Conditional_parameters'] = pd.concat(parameters,ignore_index=True) if parameters else pd.DataFrame(columns=['Year','Feature','Mean','Std','Observations','Kind'])
        if parameters:
            tables['Conditional_correlations'] = tables['Conditional_parameters'].loc[
                tables['Conditional_parameters'].Kind.eq('Conditional correlation')].drop(columns='Kind').rename(columns={'Feature':'Features'}).assign(Status='Model 1-3 saved-path scan')
        tables['Parameter_horizon'] = pd.concat(horizons,ignore_index=True) if horizons else pd.DataFrame(columns=['Year','Kind','Feature','Minute','Mean','Std','Observations'])
        tables['MedRV_horizon'] = pd.concat(medrv,ignore_index=True) if medrv else pd.DataFrame(columns=['Year','Variable','Minute','Mean','Valid Date-Pairs','Nonfinite Date-Pairs'])
        tables['Case_parameters'] = case_analysis(folds,tables['Top10_evaluable'],output/'case_plots',case_plots)
        tables['Status'] = pd.DataFrame([
            dict(Component='Trade metrics / probability calibration / stock PI',Status='Complete'),
            dict(Component='Spread PI / conditional SD horizon / MedRV',Status='Complete' if scan_paths else 'Not computed: enable CH4_SCAN_SAVED_PATHS'),
            dict(Component='Top 10 cases per year',Status=f'Parameters complete; {case_plots} plots per year requested'),
            dict(Component='Total training time',Status='Unavailable: not logged during original training'),
        ])
        workbook = write_report(tables,output)
        plot_report(tables,threshold_curves,output/'plots',show=show)
        rs.write_json(status_path,dict(status='completed' if scan_paths else 'partial_path_scan_not_run',threshold=threshold,
            scan_paths=scan_paths,workbook=str(workbook),run=str(run),training_time='not_logged'))
        return tables,workbook
    except BaseException as exc:
        rs.write_json(status_path,dict(status='interrupted_or_failed',error=repr(exc),threshold=threshold,scan_paths=scan_paths))
        raise
