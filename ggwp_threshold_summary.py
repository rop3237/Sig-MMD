"""Cell 15: original summaries plus Sig-MMD-filtered Rolling Test 2015 summaries."""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd
import rolling_sigmmd as rs
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.comments import Comment

METRICS = ["Total open count", "Win per open", "Lose per open", "Win per record",
    "Lose per record", "Tie per record", "Non Open per record", "Discard per record",
    "Below Tax per record", "Above Top per record", "Normal Close per open", "Stop Loss per open",
    "Force Close per open", "Earn amount", "Loss amount", "Total P&L", "Profit per open",
    "True earn amount per win count", "True Lose amount per lose count", "Sharp ratio(daily)",
    "Sortino ratio(daily)", "MDD", "MDD_percent"]
OPEN_NOTES = {"Normal_Close", "Stop_Loss", "Exit"}
ALL_NOTES = OPEN_NOTES | {"Non_Open", "Discard_NegExp", "Below_Tax", "Above"}


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_records(path):
    frame = pd.read_csv(path, dtype={"Date": str, "S1": str, "S2": str})
    frame["date"] = frame.Date
    frame["pair_id"] = ["-".join(sorted([a, b])) for a, b in zip(frame.S1, frame.S2)]
    for key in ["Backtest_Profit", "Capital"]:
        frame[key] = pd.to_numeric(frame[key], errors="raise")
        if not np.isfinite(frame[key]).all():
            raise ValueError(f"Nonfinite {key}: {path}")
    if frame.duplicated(["date", "pair_id"]).any() or not set(frame.note).issubset(ALL_NOTES):
        raise ValueError("Duplicate Date-Pair or unknown GGWP note")
    return frame


def summarize_records(records, calendar):
    """Recompute GGWP metrics on retained rows; keep all original Test trading dates."""
    n = len(records); profit = records.Backtest_Profit
    opened = int(records.note.isin(OPEN_NOTES).sum())
    wins, losses = profit > 0, profit < 0
    ratio = lambda numerator, denominator: float(numerator/denominator) if denominator else np.nan
    daily = records.groupby("date")[["Backtest_Profit", "Capital"]].sum().reindex(calendar, fill_value=0.)
    daily = daily.rename(columns={"Backtest_Profit": "profit", "Capital": "capital"})
    daily.index.name = "Date"
    if ((daily.capital == 0) & (daily.profit != 0)).any():
        raise ValueError("Nonzero daily profit with zero capital")
    daily["return"] = np.divide(daily.profit, daily.capital, out=np.zeros(len(daily)), where=daily.capital.to_numpy() != 0)
    daily["cumulative_profit"] = daily.profit.cumsum()
    returns, curve = daily["return"].to_numpy(), daily.cumulative_profit.to_numpy()
    volatility = returns.std(ddof=0)
    downside = np.sqrt(np.square(returns[returns < 0]).sum()/len(returns))
    # Original GGWP convention: no initial-capital addition or synthetic time-zero row.
    mdd = float(np.minimum(0., curve-np.maximum.accumulate(curve)).min())
    mdd_percent, mdd_status = 0., "legacy_cumulative_profit_denominator"
    for i in range(1, len(curve)):
        reference = curve[:i]
        if np.any((reference == 0) & (curve[i] < 0)):
            mdd_percent, mdd_status = np.nan, "undefined_zero_denominator_with_loss"
            break
        valid = reference != 0
        if valid.any():
            mdd_percent = max(mdd_percent, float(((reference[valid]-curve[i])/reference[valid]).max()))
    result = {
        "Total open count": opened, "Win per open": ratio(wins.sum(), opened), "Lose per open": ratio(losses.sum(), opened),
        "Win per record": ratio(wins.sum(), n), "Lose per record": ratio(losses.sum(), n), "Tie per record": ratio((profit == 0).sum(), n),
        "Non Open per record": ratio(records.note.eq("Non_Open").sum(), n),
        "Discard per record": ratio(records.note.eq("Discard_NegExp").sum(), n),
        "Below Tax per record": ratio(records.note.eq("Below_Tax").sum(), n),
        "Above Top per record": ratio(records.note.eq("Above").sum(), n),
        "Normal Close per open": ratio(records.note.eq("Normal_Close").sum(), opened),
        "Stop Loss per open": ratio(records.note.eq("Stop_Loss").sum(), opened),
        "Force Close per open": ratio(records.note.eq("Exit").sum(), opened),
        "Earn amount": float(profit[wins].sum()), "Loss amount": float(profit[losses].sum()), "Total P&L": float(profit.sum()),
        "Profit per open": ratio(profit.sum(), opened),
        "True earn amount per win count": float(profit[wins].mean()),
        "True Lose amount per lose count": float(profit[losses].mean()),
        "Sharp ratio(daily)": float(returns.mean()/volatility*np.sqrt(252)) if volatility else np.nan,
        "Sortino ratio(daily)": float(returns.mean()/downside*np.sqrt(252)) if downside else 0.,
        "MDD": mdd, "MDD_percent": mdd_percent,
        "Record count": n, "Trading days": len(calendar), "Active days": int((daily.capital != 0).sum()),
        "MDD_percent status": mdd_status,
    }
    return result, daily


def select_completed_run(root, run=None):
    candidates = [Path(run)] if run is not None else sorted((Path(root)/"formation_sig").glob("rolling_*"), reverse=True)
    for folder in candidates:
        if (folder/"fold_2_train2014_test2015/evaluation/evaluation_config.json").is_file():
            return folder
    raise FileNotFoundError("Complete Rolling Test 2015 generation and Cell 8 evaluation first; or set SUMMARY_ROLLING_RUN explicitly")


def prepare_comparison(root, run=None):
    root = Path(root); run = select_completed_run(root, run)
    rolling = read_json(run/"rolling_config.json")
    ggwp = read_json(rolling["ggwp_summary"])
    directories = [root/"Record/2026-09-01 1314.15/Test_sl_sigma=0.999_Loss=GaussCopGumLoss"]
    labels = ["Original: Train 2013-2014 / Test 2015"]
    for i, fold in enumerate(ggwp["folds"], 1):
        if fold["status"] != "completed":
            raise ValueError("Incomplete GGWP rolling fold")
        paths = list(Path(fold["record_directory"]).glob("*/backtest_performance_summery.csv"))
        if len(paths) != 1:
            raise ValueError("Ambiguous GGWP summary source")
        directories.append(paths[0].parent)
        year = fold["split"]["test_start"]//10000
        labels.append(f"Rolling {i}: Train {year-1} / Test {year}")
    originals, provenance = [], []
    for label, folder in zip(labels, directories):
        summary = pd.read_csv(folder/"backtest_performance_summery.csv")
        if summary.Summery.duplicated().any() or set(summary.Summery) != set(METRICS):
            raise ValueError("Unexpected source summary metrics")
        values = dict(zip(summary.Summery, summary.Value))
        split = read_json(folder/"split_info.json")["split_dict"]
        period = lambda stage: f"{split[stage+'_start']}-{split[stage+'_end']}"
        originals.append(dict(Category=label, Train=period("train"), Valid=period("validate"), Test=period("test"),
                              Scope="Full GGWP records (original summary)", Threshold=np.nan, **values))
        provenance.append(dict(Category=label, summary=str(folder/"backtest_performance_summery.csv"), record=str(folder/"record.csv")))
    if len(originals) != 4:
        raise ValueError("Expected four original summaries")
    sig_folder = run/"fold_2_train2014_test2015"
    config = read_json(sig_folder/"config.json")
    if (config["split"]["test"] != ["20150101", "20151231"] or config["split"]["train"] != ["20140101", "20141031"]
            or Path(config["ggwp_record"]).resolve() != (directories[2]/"record.csv").resolve()):
        raise ValueError("Sig-MMD and GGWP rolling Test 2015 do not match")
    info_path = sig_folder/"test_generation/generation_config.json"
    info = read_json(info_path); evaluation = read_json(sig_folder/"evaluation/evaluation_config.json")
    if info["status"] != "completed" or evaluation["status"] != "completed" or evaluation["generation_hash"] != hashlib.sha256(info_path.read_bytes()).hexdigest():
        raise ValueError("Incomplete/stale probability evaluation; rerun Cell 8")
    metrics_path = sig_folder/"evaluation/prediction_metrics.csv"
    metrics = pd.read_csv(metrics_path, dtype={"date":str,"pair_id":str})
    metrics = rs.filter_saved_test_rows(sig_folder, metrics)
    if metrics.duplicated(["date", "pair_id"]).any() or not metrics.date.str.startswith("2015").all():
        raise ValueError("Duplicate/wrong-year probabilities")
    known = set(config["pair_id_to_index"])
    if not set(metrics.pair_id).issubset(known):
        raise ValueError("Prediction metrics contain unknown pair IDs")
    records = load_records(directories[2]/"record.csv")
    if not records.date.str.startswith("2015").all():
        raise ValueError("GGWP record is not Test 2015")
    calendar = sorted(records.date.unique())
    recomputed, full_daily = summarize_records(records, calendar)
    for metric in METRICS:
        if not np.isclose(recomputed[metric], originals[2][metric], rtol=1e-8, atol=1e-8, equal_nan=True):
            raise ValueError(f"Full GGWP summary reproduction failed: {metric}")
    original_daily = pd.read_csv(directories[2]/"eachday_record.csv")
    original_daily["Date"] = original_daily.Date.astype(int).astype(str)
    original_daily = original_daily.set_index("Date").reindex(calendar)
    np.testing.assert_allclose(full_daily[["profit", "capital", "return", "cumulative_profit"]],
        original_daily[["profit", "capital", "return", "cumulative_profit"]], rtol=1e-8, atol=1e-8)
    joined = records.merge(metrics[["date", "pair_id", "probability", "reversion_status"]], on=["date", "pair_id"], how="left", validate="one_to_one")
    valid = joined.reversion_status.eq("ok") & joined.probability.notna()
    if not joined.loc[valid, "probability"].between(0, 1).all():
        raise ValueError("Probability outside [0,1]")
    joined["exclusion_reason"] = joined.reversion_status.fillna("missing_prediction_or_invalid_data")
    skipped = rs.saved_test_exclusions(sig_folder)
    skipped = skipped.loc[skipped.split == "test"]
    skip_lookup = skipped.set_index(["date", "pair_id"]).reason.to_dict()
    for i in joined.index[~valid]:
        key = (joined.at[i, "date"], joined.at[i, "pair_id"])
        joined.at[i, "exclusion_reason"] = "unseen_pair_id" if key[1] not in known else skip_lookup.get(key, joined.at[i, "exclusion_reason"])
    eligible, excluded = joined.loc[valid].copy(), joined.loc[~valid].copy()
    baseline, _ = summarize_records(eligible, calendar)
    scope = "Evaluable Rolling 2 Test 2015 GGWP records"
    base_fields = {k: originals[2][k] for k in ["Train", "Valid", "Test"]}
    baseline_row = dict(Category="Rolling 2: Test 2015 / Evaluable baseline", Scope=scope, Threshold=np.nan, **base_fields, **baseline)
    context = dict(root=root, run=run, originals=originals, baseline=baseline_row, records=records,
                   eligible=eligible, excluded=excluded, calendar=calendar, fields=base_fields, scope=scope,
                   provenance=provenance, metrics_path=str(metrics_path))
    sweep = [filtered_summary(context, p/100)[0] for p in range(101)]
    context["sweep"] = pd.DataFrame(sweep)
    return context


def filtered_summary(context, threshold):
    threshold = float(threshold)
    if not np.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("Threshold must be in [0,1]")
    eligible = context["eligible"]
    kept = eligible.loc[eligible.probability >= threshold]
    stats, daily = summarize_records(kept, context["calendar"])
    row = dict(Category=f"Rolling 2: Test 2015 / Probability >= {threshold:.1%}",
        Scope=context["scope"], Threshold=threshold, **context["fields"], **stats,
        **{"Threshold percent": threshold*100,
           "Eligible records before threshold": len(eligible),
           "Records removed by threshold": len(eligible)-len(kept),
           "Excluded unscorable records": len(context["excluded"]),
           "P&L change vs evaluable baseline": stats["Total P&L"]-context["baseline"]["Total P&L"]})
    return row, daily


def export_comparison(context, threshold=.75, path=None):
    path = Path(path) if path else context["root"]/"Record/comparison/GGWP_original_vs_rolling_4groups.xlsx"
    path.parent.mkdir(parents=True, exist_ok=True)
    selected, daily = filtered_summary(context, threshold)
    columns = ["Category", "Train", "Valid", "Test", "Scope", "Threshold"] + METRICS
    comparison = pd.DataFrame(context["originals"]+[context["baseline"], selected]).reindex(columns=columns)
    coverage = []
    for label, frame in [("All GGWP records", context["records"]), ("Evaluable records", context["eligible"]), ("Excluded unscorable records", context["excluded"])]:
        coverage.append(dict(Scope=label, Records=len(frame), **{"Total open count":int(frame.note.isin(OPEN_NOTES).sum()), "Total P&L":float(frame.Backtest_Profit.sum())}))
    notes = pd.DataFrame([
        ("Selected threshold", str(threshold)),
        ("Source", "Original four rows are copied from summary CSVs. Additional rows are recomputed from retained Rolling 2 Test 2015 GGWP records."),
        ("Threshold", "Sig-MMD reversion probability >= threshold, inclusive; not GGWP Revert_Prob. At 100%, p=1 records remain."),
        ("Record denominators", "Per-record ratios use retained records, including retained original no-trade cases. Removed rows are not relabeled as Non_Open."),
        ("Trading days", "All original 2015 trading dates remain. No retained trades means daily profit/capital/return=0."),
        ("Daily returns", "Sum retained Backtest_Profit / sum retained Capital; zero when capital=0. Sharpe/Sortino use sqrt(252), matching GGWP."),
        ("Baseline", "Use the Evaluable baseline for matched-scope comparisons. Full original GGWP summaries include unscorable records; their counts/profits are in Coverage and Excluded."),
        ("MDD", "Original cumulative-P&L convention, without initial equity. MDD_percent uses prior cumulative P&L as denominator, not account-equity drawdown; it can be distorted."),
        ("Undefined metrics", "No open trades: per-open ratios blank. Zero daily-return std: Sharpe blank. No downside returns: Sortino=0 as in GGWP. Zero MDD reference followed by a loss: MDD_percent blank and status recorded."),
        ("Interpretation", "Post-hoc filtering of existing trades; no retraining, capital reallocation or new execution backtest. Test threshold sweep is descriptive."),
        ("Sig-MMD run", str(context["run"])), ("Probability source", context["metrics_path"]),
    ], columns=["Item", "Notes"])
    # Write completely before replacing the previous workbook (including Excel-lock failures).
    tmp = path.with_name(path.stem+".tmp.xlsx")
    sheets = [("Comparison", comparison), ("Test2015_thresholds", context["sweep"]),
              ("Coverage", pd.DataFrame(coverage)), ("Selected_daily", daily.reset_index()),
              ("Excluded", context["excluded"][["date", "pair_id", "note", "Backtest_Profit", "exclusion_reason"]]),
              ("Sources", pd.DataFrame(context["provenance"])), ("Notes", notes)]
    percentages = {k for k in METRICS if " per open" in k or " per record" in k} - {"Profit per open"}
    with pd.ExcelWriter(tmp, engine="openpyxl") as writer:
        for title, frame in sheets:
            frame.to_excel(writer, sheet_name=title, index=False)
            ws = writer.sheets[title]; ws.freeze_panes = "G2" if title in ["Comparison", "Test2015_thresholds"] else "B2"
            ws.auto_filter.ref = ws.dimensions; ws.row_dimensions[1].height = 44
            for cell in ws[1]:
                cell.fill = PatternFill("solid", fgColor="203864"); cell.font = Font(bold=True, color="FFFFFF")
                cell.alignment = Alignment(wrap_text=True)
                ws.column_dimensions[cell.column_letter].width = 23
            ws.column_dimensions["A"].width = 50
            for cells in ws.iter_rows(min_row=2):
                for cell in cells:
                    header = ws.cell(1, cell.column).value
                    if isinstance(cell.value, (int, float)):
                        cell.number_format = "0.00%" if header in percentages | {"Threshold"} else "#,##0.0000;[Red]-#,##0.0000"
                        if header in {"Total open count", "Record count", "Records", "Trading days", "Active days", "Threshold percent"}:
                            cell.number_format = "#,##0"
                    if header == "MDD_percent":
                        cell.fill = PatternFill("solid", fgColor="FFF2CC")
                        cell.comment = Comment("Legacy cumulative-P&L ratio, not account-equity drawdown. See Notes.", "Comparison")
            if title == "Notes": ws.column_dimensions["B"].width = 110
    tmp.replace(path)
    comparison.to_csv(path.with_suffix(".csv"), index=False, encoding="utf-8-sig")
    context["sweep"].to_csv(path.with_name(path.stem+"_test2015_thresholds.csv"), index=False, encoding="utf-8-sig")
    return comparison, path


def removal_statistics(baseline, removed):
    """Sign-specific removal shares; losses stay negative, ratios use magnitudes."""
    def totals(frame):
        profit = frame.Backtest_Profit
        opened = frame.note.isin(OPEN_NOTES)
        if ((profit != 0) & ~opened).any():
            raise ValueError("Nonzero P&L in a no-trade record")
        return {
            "Record count": len(frame),
            "Open count": int(opened.sum()),
            "Win count": int((profit > 0).sum()),
            "Loss count": int((profit < 0).sum()),
            "Zero-P&L open count": int((opened & profit.eq(0)).sum()),
            "No-trade count": int((~opened).sum()),
            "Positive P&L": float(profit[profit > 0].sum()),
            "Negative P&L": float(profit[profit < 0].sum()),
        }
    before, dropped = totals(baseline), totals(removed)
    result = {}
    for metric, denominator in before.items():
        numerator = dropped[metric]
        result[f"Baseline {metric}"] = denominator
        result[f"Removed {metric}"] = numerator
        result[f"Retained {metric}"] = denominator - numerator
        result[f"{metric} removed ratio"] = abs(numerator) / abs(denominator) if denominator else np.nan
    for prefix in ["Baseline", "Removed", "Retained"]:
        result[f"{prefix} Net P&L"] = result[f"{prefix} Positive P&L"] + result[f"{prefix} Negative P&L"]
    return result


def build_removal_report(context, threshold=.75):
    """Stage 1: full GGWP -> evaluable. Stage 2: evaluable -> p >= cutoff."""
    threshold = float(threshold)
    if not np.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("Threshold must be in [0,1]")
    records, eligible, excluded = (context[k] for k in ["records", "eligible", "excluded"])
    keys = lambda frame: set(map(tuple, frame[["date", "pair_id"]].to_numpy()))
    full_keys, eligible_keys, excluded_keys = map(keys, [records, eligible, excluded])
    if (len(full_keys) != len(records) or len(eligible_keys) != len(eligible)
            or len(excluded_keys) != len(excluded) or eligible_keys & excluded_keys
            or eligible_keys | excluded_keys != full_keys):
        raise ValueError("Evaluable/excluded rows must partition all unique GGWP Date-Pairs")
    if not eligible.probability.between(0, 1).all():
        raise ValueError("Evaluable probabilities must be finite and in [0,1]")
    # Verify values as well as keys so neither stage can silently use stale records.
    reference = records.set_index(["date", "pair_id"])
    for frame in [eligible, excluded]:
        indexed = frame.set_index(["date", "pair_id"])
        original = reference.loc[indexed.index]
        if not np.array_equal(original.note.to_numpy(), indexed.note.to_numpy()):
            raise ValueError("GGWP notes differ between reporting scopes")
        np.testing.assert_allclose(original.Backtest_Profit, indexed.Backtest_Profit, rtol=0, atol=0)
    stage1 = dict(Stage="1: Unscorable exclusion", Threshold=np.nan,
                  Denominator="All Rolling 2 Test 2015 GGWP records",
                  **removal_statistics(records, excluded))

    def stage2(cutoff):
        removed = eligible.loc[eligible.probability < cutoff]
        return dict(Stage="2: Probability threshold", Threshold=cutoff,
                    Denominator="Evaluable records ONLY (Stage 1 excluded)",
                    **removal_statistics(eligible, removed))

    selected = pd.DataFrame([stage1, stage2(threshold)])
    sweep = pd.DataFrame([stage2(i / 100) for i in range(101)])
    reasons = pd.DataFrame([
        dict(Reason=reason, Denominator="All Rolling 2 Test 2015 GGWP records",
             **removal_statistics(records, frame))
        for reason, frame in excluded.groupby("exclusion_reason", dropna=False)
    ])
    return selected, sweep, reasons


def export_removal_report(context, threshold=.75, path=None):
    selected, sweep, reasons = build_removal_report(context, threshold)
    path = Path(path) if path else context["root"] / "Record/comparison/GGWP_Test2015_removal_ratios.xlsx"
    path.parent.mkdir(parents=True, exist_ok=True)
    notes = pd.DataFrame([
        ("Scope", "Rolling 2: Train 2014 / Test 2015; same probability source as Cell 15."),
        ("Stage 1", "Removed = original GGWP records without an evaluable Sig-MMD reversion probability. Denominator = all original GGWP records."),
        ("Stage 2", "Removed = evaluable records with probability < threshold. Denominator = evaluable records only; Stage 1 exclusions are never counted again."),
        ("Amount ratios", "Positive P&L removed / baseline positive P&L. Negative P&L ratio = abs(removed losses) / abs(baseline losses). Amount units are unchanged from GGWP Backtest_Profit; no currency conversion."),
        ("Count ratios", "Win/loss count ratios use baseline winning/losing trades respectively. Open count uses Normal_Close, Stop_Loss, Exit. No-trade and zero-P&L open cases are separate."),
        ("Threshold", "Keep probability >= threshold, including equality. 0% removes no evaluable records; 100% still keeps p=1."),
        ("Undefined ratios", "A zero denominator is blank (NaN), not 0%. Net P&L is reported without a ratio because wins and losses can cancel."),
        ("Interpretation", "Removed losses and forfeited profits from existing GGWP records; no retraining or new execution backtest."),
        ("Sig-MMD run", str(context["run"])),
        ("Probability source", context["metrics_path"]),
    ], columns=["Item", "Notes"])
    tmp = path.with_name(path.stem + ".tmp.xlsx")
    with pd.ExcelWriter(tmp, engine="openpyxl") as writer:
        for title, frame in [("Two_stage_selected", selected), ("Thresholds_0_100", sweep),
                             ("Stage1_reasons", reasons), ("Notes", notes)]:
            frame.to_excel(writer, sheet_name=title, index=False)
            ws = writer.sheets[title]
            ws.freeze_panes = "D2"
            ws.auto_filter.ref = ws.dimensions
            for cell in ws[1]:
                cell.fill = PatternFill("solid", fgColor="203864")
                cell.font = Font(bold=True, color="FFFFFF")
                cell.alignment = Alignment(wrap_text=True)
                ws.column_dimensions[cell.column_letter].width = 24
            ws.row_dimensions[1].height = 55
            for cells in ws.iter_rows(min_row=2):
                for cell in cells:
                    header = str(ws.cell(1, cell.column).value)
                    if isinstance(cell.value, (int, float)):
                        cell.number_format = ("0.00%" if header.endswith("ratio") or header == "Threshold"
                                              else "#,##0" if "count" in header else "#,##0.0000;[Red]-#,##0.0000")
            if title == "Notes":
                ws.column_dimensions["B"].width = 110
    tmp.replace(path)
    return selected, sweep, reasons, path
