"""Cell 18: one PICP/MPIW value per Test pair, using saved pointwise intervals."""
from pathlib import Path
import hashlib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import rolling_sigmmd as rs


def aggregate_pairs(daily):
    """All cases have 100 forecast minutes: daily mean equals pooled minute mean.
    Boxplots then weight each distinct pair equally, regardless of its date count.
    """
    keys = ['Rolling', 'Test year', 'pair_id', 'Variable']
    if daily.duplicated(keys + ['date']).any():
        raise ValueError('Duplicate Date-Pair-variable interval rows')
    if (not np.isfinite(daily[['PICP', 'MPIW']]).all().all()
            or not daily.PICP.between(0, 1).all() or (daily.MPIW < 0).any()):
        raise ValueError('Invalid interval coverage or width; no silent exclusions')
    result = daily.groupby(keys, sort=True).agg(
        Stock=('Stock', 'first'), Dates=('date', 'nunique'),
        First_date=('date', 'min'), Last_date=('date', 'max'),
        PICP=('PICP', 'mean'), MPIW=('MPIW', 'mean')).reset_index()
    result['Forecast minutes'] = result.Dates * 100
    result['Paths per Date-Pair'] = 200
    return result


def load_saved_intervals(run):
    run = Path(run); all_daily, coverage = [], []
    for number, folder in enumerate(rs.fold_directories(run), 1):
        label = f'Rolling {number}'
        config = rs.read_json(folder / 'config.json'); year = config['split']['test'][0][:4]
        metadata, _ = rs.completed_predictions(folder)
        generated = metadata.loc[metadata.status.eq('generated')].copy()
        evaluation = rs.read_json(folder / 'evaluation/evaluation_config.json')
        if (evaluation.get('status') != 'completed'
                or evaluation['generation_hash'] != rs.sha256(folder / 'test_generation/generation_config.json')):
            raise ValueError(f'{folder.name}: stale evaluation; run Cell 8 first')
        stocks = pd.read_csv(folder / 'evaluation/stock_intervals.csv',
                             dtype={'date': str, 'pair_id': str, 'stock': str})
        stocks = rs.filter_saved_test_rows(folder, stocks)
        if stocks.duplicated(['date', 'pair_id', 'stock']).any() or len(stocks) != 2 * len(generated):
            raise ValueError('Expected exactly two stock interval rows per generated Date-Pair')
        stocks = stocks.merge(generated[['date', 'pair_id', 'stock1', 'stock2']],
                              on=['date', 'pair_id'], how='left', validate='many_to_one')
        role1, role2 = stocks.stock.eq(stocks.stock1), stocks.stock.eq(stocks.stock2)
        if not (role1 ^ role2).all() or not stocks.n_simulations.eq(200).all():
            raise ValueError('Stock identity, metadata or simulation count mismatch')
        if not np.allclose(stocks.coverage, stocks.inside_minutes / 100, atol=1e-12, rtol=0):
            raise ValueError('Coverage does not match 100-minute interval counts')
        stocks['Variable'] = np.where(role1, 'Stock 1', 'Stock 2')
        stocks = stocks.rename(columns={'stock': 'Stock', 'coverage': 'PICP', 'mean_width': 'MPIW'})

        # The Chapter 4 monthly spread cache is checked against the current sources.
        # No model calls, path generation or full-path rescan occurs in this cell.
        fingerprint = hashlib.sha256(('chapter4-path-v1|' + rs.sha256(folder / 'test_generation/generation_config.json')
            + rs.sha256(folder / 'test_generation/prediction_index.csv')
            + rs.sha256(folder / 'test_date_pairs.csv')).encode()).hexdigest()
        scoped_fingerprint = hashlib.sha256(('chapter4-path-model123-v1|' + rs.test_scope_hash(folder)
            + rs.sha256(folder / 'test_generation/generation_config.json')
            + rs.sha256(folder / 'test_generation/prediction_index.csv')
            + rs.sha256(folder / 'test_date_pairs.csv')).encode()).hexdigest()
        cache = run / 'chapter4_report/path_cache' / folder.name
        months = []
        for month, cases in generated.groupby(generated.date.str[:6]):
            info_path, csv_path = cache / f'{month}.json', cache / f'{month}.csv'
            if not info_path.exists() or not csv_path.exists():
                raise FileNotFoundError(f'{year}/{month}: run Cell 17 with CH4_SCAN_SAVED_PATHS=True first')
            info = rs.read_json(info_path)
            if (info.get('fingerprint') not in [fingerprint, scoped_fingerprint]
                    or info.get('csv_hash') != rs.sha256(csv_path)):
                raise ValueError(f'{year}/{month}: stale spread cache; rerun Cell 17 with the path scan enabled')
            part = rs.read_meta(csv_path)
            if len(part) != info.get('cases') or part.duplicated(['date', 'pair_id']).any():
                raise ValueError('Invalid monthly spread cache size/identities')
            # Legacy caches store per-Date-Pair values, so filtering these rows
            # is exact and does not require regenerating or rereading 200 paths.
            part = rs.filter_saved_test_rows(folder, part)
            if (part.duplicated(['date', 'pair_id']).any() or len(part) != len(cases)
                    or set(zip(part.date, part.pair_id)) != set(zip(cases.date, cases.pair_id))):
                raise ValueError('Spread cache does not cover the generated Test Date-Pairs')
            months.append(part)
        spread = pd.concat(months, ignore_index=True)
        spread['Variable'], spread['Stock'] = 'Spread', 'Both (same-date weights)'
        cols = ['date', 'pair_id', 'Variable', 'Stock', 'PICP', 'MPIW']
        daily = pd.concat([stocks[cols], spread[cols]], ignore_index=True)
        daily['Rolling'], daily['Test year'] = label, year
        all_daily.append(daily)
        coverage.append({'Rolling': label, 'Test year': year, 'Eligible Test Date-Pairs': len(metadata),
                         'Generated Date-Pairs': len(generated), 'Failed generation Date-Pairs': len(metadata)-len(generated),
                         'Test pairs in boxplots': generated.pair_id.nunique(),
                         'Unknown Pair IDs': 'Excluded upstream; see unseen_pair_ids.csv'})
        print(f'{label} / Test {year}: {len(generated):,} Date-Pairs, {generated.pair_id.nunique():,} pairs; interval sources verified.', flush=True)
    return pd.concat(all_daily, ignore_index=True), pd.DataFrame(coverage)


def summarize_pairs(pairs):
    rows = []
    for (rolling, year, variable), group in pairs.groupby(['Rolling', 'Test year', 'Variable'], sort=True):
        for metric in ['PICP', 'MPIW']:
            x = group[metric]
            rows.append({'Rolling': rolling, 'Test year': year, 'Variable': variable, 'Metric': metric,
                         'Pairs': len(group), 'Date-Pairs': int(group.Dates.sum()),
                         'Pairs with one date': int(group.Dates.eq(1).sum()),
                         'Mean': x.mean(), 'Std': x.std(ddof=1), 'Min': x.min(),
                         'Q1': x.quantile(.25), 'Median': x.median(), 'Q3': x.quantile(.75), 'Max': x.max()})
    return pd.DataFrame(rows)


def plot_pairs(pairs, output, show=True, width_log=True, show_fliers=True):
    fig, axes = plt.subplots(3, 2, figsize=(15, 13))
    palette = ['#4472C4', '#ED7D31', '#70AD47']
    order = pairs[['Rolling', 'Test year']].drop_duplicates().sort_values('Rolling').values.tolist()
    for row, variable in enumerate(['Stock 1', 'Stock 2', 'Spread']):
        subset = pairs.loc[pairs.Variable.eq(variable)]
        for col, metric in enumerate(['PICP', 'MPIW']):
            ax = axes[row, col]
            values = [subset.loc[subset.Rolling.eq(label), metric].to_numpy() for label, _ in order]
            labels = [f'{label}\nTest {year}\nn={len(x):,} pairs' for (label, year), x in zip(order, values)]
            boxes = ax.boxplot(values, labels=labels, widths=.55, patch_artist=True, whis=1.5,
                showmeans=True, showfliers=show_fliers,
                meanprops=dict(marker='D', markerfacecolor='black', markeredgecolor='black', markersize=4),
                medianprops=dict(color='black', linewidth=1.5),
                flierprops=dict(marker='.', markersize=2, alpha=.18, markeredgecolor='gray'))
            for box, color in zip(boxes['boxes'], palette): box.set_facecolor(color); box.set_alpha(.65)
            ax.set_title(f'{variable}: {metric} per pair')
            ax.grid(axis='y', alpha=.25)
            if metric == 'PICP':
                ax.set_ylim(-.02, 1.02); ax.yaxis.set_major_formatter(PercentFormatter(1.))
                ax.axhline(.95, color='red', linestyle='--', linewidth=1, label='Nominal 95%')
                ax.set_ylabel('Covered future minutes / all future minutes'); ax.legend(loc='upper right', fontsize=8)
            else:
                if width_log:
                    if any((x <= 0).any() for x in values):
                        plt.close(fig)
                        raise ValueError('Zero interval width cannot use a log axis; set PAIR_PI_WIDTH_LOG=False. No pairs were dropped.')
                    ax.set_yscale('log')
                ax.set_ylabel(('Log axis: ' if width_log else '') + ('price units' if variable != 'Spread' else 'weighted log-price spread units'))
    fig.suptitle('Test prediction intervals by pair | 200 paths | pointwise 95%\nEach pair contributes one value; aggregate its available Test dates first', fontsize=13)
    fig.text(.5, .006, 'Box: Q1-Q3; line: median; diamond: mean; whiskers: 1.5 IQR. Stock identities differ across pairs; raw widths depend on price scale.', ha='center', fontsize=9)
    fig.tight_layout(rect=(0, .025, 1, .95))
    output = Path(output); output.mkdir(parents=True, exist_ok=True)
    png = output / 'Pair_PICP_MPIW_boxplots.png'
    fig.savefig(png, dpi=160); fig.savefig(png.with_suffix('.pdf'))
    if show: plt.show()
    plt.close(fig)
    return png


def run_pair_report(run, show=True, width_log=True, show_fliers=True):
    run = Path(run); output = run / 'pair_interval_boxplots'; output.mkdir(exist_ok=True)
    daily, coverage = load_saved_intervals(run)
    pairs = aggregate_pairs(daily); summary = summarize_pairs(pairs)
    notes = pd.DataFrame([
        ('Scope', 'All successfully generated Test Date-Pairs for each rolling model. No GGWP profit or reversion-probability filter.'),
        ('Pair PICP', 'Sum of covered future minutes across available dates / (100 * dates). Pointwise [2.5%,97.5%] quantiles across 200 paths.'),
        ('Pair MPIW', 'Mean of upper-lower across 100 future minutes and all available Test dates for that pair.'),
        ('Boxplot unit', 'One pair = one observation, equal pair weights. Pairs with one date are retained and counted separately.'),
        ('Difference from Cell 17', 'Cell 17 annual PICP weights Date-Pairs equally. Here the boxplot/Mean summarizes pair-level values equally; means may differ.'),
        ('Stock order', 'Stock 1 / Stock 2 use the fixed canonical stock ordering of each pair.'),
        ('Spread', 'Uses saved same-date cointegration weights; each date contributes its own spread intervals.'),
        ('Width scale', 'Raw MPIW, not normalized. Stock price levels and spread weights affect width. Log axis changes display only.'),
        ('Interval type', 'Pointwise prediction interval, not a simultaneous 100-minute confidence band.'),
        ('Plot definitions', 'Q1-Q3 box, median line, mean diamond, 1.5 IQR whiskers. Fliers can be hidden visually without excluding them from statistics.'),
        ('Saved run', str(run)),
    ], columns=['Item', 'Definition'])
    excel = output / 'Pair_prediction_intervals.xlsx'; tmp = excel.with_suffix('.tmp.xlsx')
    with pd.ExcelWriter(tmp, engine='openpyxl') as writer:
        for title, frame in [('Pair_metrics', pairs), ('Distribution_summary', summary), ('Test_coverage', coverage), ('Definitions', notes)]:
            frame.to_excel(writer, sheet_name=title, index=False)
            ws = writer.sheets[title]; ws.freeze_panes='E2'; ws.auto_filter.ref=ws.dimensions
            for cell in ws[1]: ws.column_dimensions[cell.column_letter].width=23
            if title=='Pair_metrics':
                column = list(frame.columns).index('PICP')+1
                for row in range(2, len(frame)+2): ws.cell(row,column).number_format='0.00%'
    tmp.replace(excel)
    pairs.to_csv(output / 'Pair_metrics.csv', index=False, encoding='utf-8-sig')
    summary.to_csv(output / 'Distribution_summary.csv', index=False, encoding='utf-8-sig')
    png = plot_pairs(pairs, output, show=show, width_log=width_log, show_fliers=show_fliers)
    return pairs, summary, coverage, excel, png
