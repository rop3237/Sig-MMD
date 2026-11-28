import pandas as pd
import numpy as np
import preprocess
from backtest import Backtest
import model
import os
import json
from datetime import datetime
from pathlib import Path
import utils
from hyperparameters import args, split_info, PathRoot, preprocess_data_path, timer_precision
import torch
torch.autograd.set_detect_anomaly(True)


def check_backtest_files(root, split_dict):
    """Check date coverage before building a cache or starting a backtest."""
    root = Path(root)
    start, end = str(split_dict["test_start"]), str(split_dict["test_end"])
    total = 0
    for year in range(int(start[:4]), int(end[:4]) + 1):
        locations = {
            "minprice": (root / f"stock_data/min_data/{year}/minprice", "*_min_stock.csv"),
            "averageprice": (root / f"stock_data/min_data/{year}/averageprice", "*_averagePrice_min.csv"),
            "formation": (root / f"formation_table/BIC_based_model_selection/{year}",
                          "*_150min_nonStationary_lag5_pvalue95.csv"),
        }
        dates = {name: {p.name[:8] for p in folder.glob(pattern)
                        if p.name[:8].isdigit() and start <= p.name[:8] <= end}
                 for name, (folder, pattern) in locations.items()}
        if not dates["minprice"]:
            raise FileNotFoundError(f"No Test minute prices for {year}: {locations['minprice'][0]}")
        required_months = {f"{year}{month:02d}" for month in range(1, 13)
                           if start[:6] <= f"{year}{month:02d}" <= end[:6]}
        missing_months = required_months - {date[:6] for date in dates["minprice"]}
        if missing_months:
            raise FileNotFoundError(f"Test minute prices have no files for months: {sorted(missing_months)}")
        for name in ("averageprice", "formation"):
            missing = dates["minprice"] - dates[name]
            if missing:
                raise FileNotFoundError(f"Missing {name} files for {year}: {sorted(missing)}")
        unmatched = dates["formation"] - dates["minprice"]
        if unmatched:
            raise FileNotFoundError(f"Formation dates without minute prices: {sorted(unmatched)}")
        print(f"Test input files {year}: {len(dates['minprice'])} matched dates")
        total += len(dates["minprice"])
    return total


def rolling_splits():
    """Annual rolling windows: 10 train months, 2 valid months, 12 test months."""
    folds = []
    for year in range(2013, 2016):
        periods = {
            "train_start": year * 10000 + 101,
            "train_end": year * 10000 + 1031,
            "validate_start": year * 10000 + 1101,
            "validate_end": year * 10000 + 1231,
            "test_start": (year + 1) * 10000 + 101,
            "test_end": (year + 1) * 10000 + 1231,
        }
        folds.append(split_info._replace(split_dict=periods, start_year=year,
                     start_month=1, end_year=year + 1, end_month=12))
    return folds


def load_preprocessed_data(period, cache_path):
    cache_path = Path(cache_path)
    print(f"Preprocessed data: {cache_path}")
    if not cache_path.exists():
        preprocess.create_preprocess_data(start_year=period.start_year,
                                          start_month=period.start_month,
                                          end_year=period.end_year,
                                          end_month=period.end_month,
                                          output_path=cache_path)
    frame = pd.read_pickle(cache_path)
    utils.check_nan(frame)
    return frame


def check_split_coverage(frame, periods, training=True):
    """Reject empty/incomplete-month caches before allocating model inputs."""
    counts = {}
    dates = pd.to_numeric(frame["Date"], errors="raise").astype("int64")
    names = ("train", "validate", "test") if training else ("test",)
    for name in names:
        start, end = periods[f"{name}_start"], periods[f"{name}_end"]
        selected = dates.loc[dates.between(start, end)]
        months = set((selected // 100).tolist())
        required = {int(month.strftime("%Y%m")) for month in
                    pd.period_range(str(start), str(end), freq="M")}
        if selected.empty or required - months:
            raise ValueError(f"Incomplete {name} cache for {start}-{end}: "
                             f"missing months {sorted(required - months)}")
        counts[name] = len(selected)
    return counts


def run_rolling(args, check_only=False):
    if args.do_constant_output or args.do_constant_threshold:
        raise ValueError("Rolling training requires the learned model, not constant-output mode")
    folds = rolling_splits()
    for fold in folds:
        p = fold.split_dict
        print(f"Train {p['train_start']}-{p['train_end']} | "
              f"Valid {p['validate_start']}-{p['validate_end']} | "
              f"Test {p['test_start']}-{p['test_end']}")
        check_backtest_files(PathRoot, p)
    # The shared cache contains per-Date-Pair features; it is sliced by date below.
    # A later year's rows are never supplied to an earlier fold's training.
    period = folds[0]._replace(end_year=folds[-1].end_year, end_month=12)
    cache = Path(PathRoot) / "preprocess_data/preprocess_data_2013_01_to_2016_12.pickle"
    if check_only and not cache.is_file():
        raise FileNotFoundError(f"Cache missing: {cache}. Run without --check-only to build it.")
    frame = load_preprocessed_data(period, cache)
    for fold in folds:
        counts = check_split_coverage(frame, fold.split_dict)
        print(f"Test year {fold.end_year}: Date-Pair counts {counts}")
    if check_only:
        print("Rolling preflight passed; no model training or backtest executed.")
        return []

    run_id = "rolling_" + datetime.now().strftime("%Y-%m-%d_%H-%M-%S_%f")
    output = Path(PathRoot) / "Record" / run_id
    output.mkdir(parents=True, exist_ok=False)
    manifest = dict(schedule="10 train months / 2 valid months / 1 test year",
                    cache=str(cache), initialization="fresh model and optimizer per fold",
                    folds=[dict(split=f.split_dict, status="pending") for f in folds])

    def save_manifest():
        (output / "rolling_summary.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    save_manifest()
    results = []
    for i, fold in enumerate(folds):
        tag = f"fold_{i + 1}_train{fold.start_year}_test{fold.end_year}"
        fold_args = args._replace(mode="train", model_path=None,
                                 save_root=str(Path(args.save_root) / run_id / tag) + os.sep)
        entry = manifest["folds"][i]
        entry.update(status="running", checkpoint_root=fold_args.save_root,
                     record_directory=str(output / tag))
        save_manifest()
        try:
            result = main(fold_args, fold, mode="train", main_time=f"{run_id}/{tag}",
                          preprocess_frame=frame)
        except Exception as exc:
            entry.update(status="failed", error=str(exc))
            save_manifest()
            raise
        entry.update(status="completed", **result)
        results.append(result)
        save_manifest()
    print(f"All 3 rolling folds completed: {output / 'rolling_summary.json'}")
    return results


def main(args, split_info, mode="train", model_path=None, main_time=None,
         preprocess_frame=None):
    if mode not in ("train", "test"):
        raise ValueError("mode must be 'train' or 'test'")
    model_path = model_path if model_path is not None else args.model_path
    if model_path:
        checkpoint = Path(model_path)
        if not checkpoint.is_absolute():
            checkpoint = Path(PathRoot) / checkpoint
        if not checkpoint.is_file():
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")
        model_path = str(checkpoint.resolve())
    elif mode == "test" and not (args.do_constant_output or args.do_constant_threshold):
        raise ValueError("Test mode requires a checkpoint; refusing to backtest random model weights")
    # Record the effective mode/checkpoint, including command-line overrides.
    args = args._replace(mode=mode, model_path=model_path)
    if main_time is None:
        main_time = utils.get_time()
    # Store period split infomation
    split_dict = split_info.split_dict

    experiment_file = f"{main_time}/"
    check_backtest_files(PathRoot, split_dict)
    print(f"Mode: {mode}; Test: {split_dict['test_start']} - {split_dict['test_end']}")
    print(f"Checkpoint: {model_path}")
    preprocess_data = (preprocess_frame if preprocess_frame is not None else
                       load_preprocessed_data(split_info, preprocess_data_path))
    check_split_coverage(preprocess_data, split_dict, training=mode == "train")

    # split data into train, validation, and test set
    train, val, test = preprocess.Split_data(preprocess_data,
                                             by_time=True,
                                             split_dates=split_dict)
    expected_years = set(range(split_dict["test_start"] // 10000, split_dict["test_end"] // 10000 + 1))
    actual_years = set(test["Date"].astype(int) // 10000)
    if test.empty or actual_years != expected_years:
        raise ValueError(f"Incomplete Test cache: expected years {sorted(expected_years)}, "
                         f"found {sorted(actual_years)}. Check/rebuild {preprocess_data_path}")
    print("Test Date-Pair counts by year:")
    print(test.groupby(test["Date"].astype(int) // 10000).size().to_string())

    # turn preprocess dataframe into input numpy array
    if mode == "train":
        train_data = np.stack([np.stack(train['Norm_Spread'].values),
                               np.stack(train['S1_Return'].values),
                               np.stack(train['S2_Return'].values)], axis=1)
        train_labels = train[['Revert', 'Norm_Rtop', 'Norm_Top', 'Norm_Close', 'Norm_Tax']].values
        val_data = np.stack([np.stack(val['Norm_Spread'].values),
                             np.stack(val['S1_Return'].values),
                             np.stack(val['S2_Return'].values)], axis=1)
        val_labels = val[['Revert', 'Norm_Rtop', 'Norm_Top', 'Norm_Close', 'Norm_Tax']].values
        print("Train data shape:", train_data.shape)
        print("Valid data shape:", val_data.shape)
    else:
        print("Test-only run: use saved model weights; no training or validation updates.")

    test_data = np.stack([np.stack(test['Norm_Spread'].values),
                         np.stack(test['S1_Return'].values),
                         np.stack(test['S2_Return'].values)], axis=1)
    test_labels = test[['Revert', 'Norm_Rtop', 'Norm_Top', 'Norm_Close', 'Norm_Tax']].values

    print("Test  data shape:", test_data.shape)

    if args.do_constant_output:
        # constant parameters
        backtest_env = Backtest(None,
                                test,
                                open_prob_threshold=args.open_prob_threshold,
                                mode=args.Loss,
                                experiment_file=experiment_file,
                                must_open=args.must_open,
                                do_copula_model=args.do_copula_model,
                                sl_offset=args.sl_offset,
                                sl_sigma=args.sl_sigma,
                                do_dynamic_sl=args.do_dynamic_sl,
                                data_name=f"Test_sl_sigma={args.sl_sigma}_Loss={args.Loss}",
                                do_discard_expect_prof_threshold=args.do_discard_expect_prof_threshold,
                                expect_prof_threshold=args.expect_prof_threshold,
                                use_adj_expect_prof=args.use_adj_expect_prof,
                                args=args,
                                split_info = split_info
                                )
        global_paras = args.global_paras['rtop'] + args.global_paras['top'] + args.global_paras['close']

        existed_pred_paras = np.tile(global_paras, (len(test), 1))
        existed_revert_prob = np.tile([0.0,1.0], (len(test), 1))
        global_cor_mat = args.global_paras['cormat']
        existed_cor_mat = np.tile(global_cor_mat, (len(test), 1))
        records_df, pred_paras, open_prob, cor_mat = backtest_env.trade(existed_pred_paras,
                                                                        existed_revert_prob,
                                                                        existed_cor_mat)
        backtest_env.summary()
    elif args.do_constant_threshold:
        # constant parameters
        backtest_env = Backtest(None,
                                test,
                                open_prob_threshold=args.open_prob_threshold,
                                mode=args.Loss,
                                experiment_file=experiment_file,
                                must_open=args.must_open,
                                do_copula_model=args.do_copula_model,
                                sl_offset=args.sl_offset,
                                sl_sigma=args.sl_sigma,
                                do_dynamic_sl=args.do_dynamic_sl,
                                data_name=f"Test_sl_sigma={args.sl_sigma}_Loss={args.Loss}",
                                do_discard_expect_prof_threshold=args.do_discard_expect_prof_threshold,
                                expect_prof_threshold=args.expect_prof_threshold,
                                use_adj_expect_prof=args.use_adj_expect_prof,
                                args=args,
                                split_info=split_info
                                )
        constant_open = args.constant_open
        constant_SL = args.constant_SL
        records_df = backtest_env.constant_threshold_trade(constant_open,constant_SL, timer_precision=timer_precision)
        backtest_env.summary(do_summary_output=False,
                      do_summary_record=True,
                      do_summary_daily_record=True,
                      do_plot_output_distributions=False,
                      do_plot_daily_tradings=True)
    else:
        # init model
        PT_model = model.GGPTS(args).to(args.device)

        utils.print_model_info(PT_model)

        if model_path:
            print(f"Pretrained model loaded: {model_path}")
            PT_model.load_model(model_path)

        if mode == "train":
            PT_model.train_model(train_data=train_data,
                                 train_labels=train_labels,
                                 val_data=val_data,
                                 val_labels=val_labels,
                                 do_test=False)
            PT_model.plot_train_history(f"Loss={args.Loss}", experiment_file=experiment_file)
            if not PT_model.best_model_name:
                raise RuntimeError("Training produced no best validation checkpoint")
            print(f"Load best validation model {PT_model.best_model_name}")
            PT_model.load_model(PT_model.best_model_name)
            # Record the actual checkpoint used to produce this fold's trades.
            model_path = PT_model.best_model_name
            args = args._replace(model_path=model_path)
        elif mode == "test":
            pass
        else:
            raise ValueError("Wrong mode! Please input either 'train' or 'test' !")

        test_loss = PT_model.evaluate(test_data, test_labels)
        print(f"Test set loss : {test_loss.item():5f}")

        # backtest
        backtest_env = Backtest(PT_model,
                         test,
                         open_prob_threshold=args.open_prob_threshold,
                         mode=args.Loss,
                         experiment_file=experiment_file,
                         must_open=args.must_open,
                         do_copula_model=args.do_copula_model,
                         sl_offset=args.sl_offset,
                         sl_sigma=args.sl_sigma,
                         do_dynamic_sl=args.do_dynamic_sl,
                         data_name=f"Test_sl_sigma={args.sl_sigma}_Loss={args.Loss}",
                         do_discard_expect_prof_threshold=args.do_discard_expect_prof_threshold,
                         expect_prof_threshold=args.expect_prof_threshold,
                         use_adj_expect_prof=args.use_adj_expect_prof,
                         args=args,
                         split_info = split_info)
        records_df, pred_paras, open_prob, cor_mat = backtest_env.trade(timer_precision=timer_precision)
        backtest_env.summary()

    return dict(best_checkpoint=model_path, split=split_dict,
                train_rows=len(train), valid_rows=len(val), test_rows=len(test))


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode",
        type=str,
        default="rolling",
        choices=["rolling", "train", "test"],
        help="Default: three independent annual rolling training/backtest runs"
    )
    parser.add_argument(
        "--model_path",
        type=str,
        default=None
    )
    parser.add_argument("--check-only", action="store_true",
                        help="Check rolling input files and cached split coverage without training")
    cli_args = parser.parse_args()
    if cli_args.mode == "rolling":
        if cli_args.model_path is not None:
            parser.error("Rolling runs train from scratch; --model_path is not supported")
        run_rolling(args, check_only=cli_args.check_only)
    else:
        if cli_args.check_only:
            parser.error("--check-only is supported with --mode rolling only")
        checkpoint = cli_args.model_path
        if cli_args.mode == "test" and checkpoint is None:
            checkpoint = args.model_path
        single_args = args._replace(model_path=checkpoint, mode=cli_args.mode)
        main(single_args, split_info, mode=cli_args.mode, main_time=utils.get_time())
