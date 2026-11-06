import pandas as pd
import numpy as np
import preprocess
from backtest import Backtest
import model
import os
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


def main(args, split_info, mode="train", model_path=None, main_time=None):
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
    start_year = split_info.start_year
    start_month = split_info.start_month
    end_year = split_info.end_year
    end_month = split_info.end_month

    experiment_file = f"{main_time}/"
    check_backtest_files(PathRoot, split_dict)
    print(f"Mode: {mode}; Test: {split_dict['test_start']} - {split_dict['test_end']}")
    print(f"Checkpoint: {model_path}")
    print(f"Preprocessed data: {preprocess_data_path}")

    # create preprocess data(.pickle) and read pickle
    # the reason why use pickle rather than csv is that csv turn list into string and it is annoying
    if not os.path.exists(preprocess_data_path):
        preprocess.create_preprocess_data(start_year=start_year,
                                          start_month=start_month,
                                          end_year=end_year,
                                          end_month=end_month)
    preprocess_data = pd.read_pickle(preprocess_data_path)
    utils.check_nan(preprocess_data)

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
                                 do_test=True,
                                 test_data=test_data,
                                 test_labels=test_labels)
            PT_model.plot_train_history(f"Loss={args.Loss}", experiment_file=experiment_file)
            print(f"Load best validation model {PT_model.best_model_name}")
            PT_model.load_model(PT_model.best_model_name)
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


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode",
        type=str,
        default=args.mode,
        choices=["train", "test"]
    )
    parser.add_argument(
        "--model_path",
        type=str,
        default=args.model_path
    )
    cli_args = parser.parse_args()

    main_time = utils.get_time()
    main(args, split_info,
        mode=cli_args.mode,
        model_path=cli_args.model_path,
        main_time=main_time
        )
