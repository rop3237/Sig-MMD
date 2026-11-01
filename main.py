import pandas as pd
import numpy as np
import preprocess
from backtest import Backtest
import model
import os
import utils
from hyperparameters import args, split_info, PathRoot, preprocess_data_path, timer_precision
import torch
torch.autograd.set_detect_anomaly(True)


def main(args, split_info, mode="train", model_path=None, main_time=None):
    # Store period split infomation
    split_dict = split_info.split_dict
    start_year = split_info.start_year
    start_month = split_info.start_month
    end_year = split_info.end_year
    end_month = split_info.end_month

    experiment_file = f"{main_time}/"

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

    # turn preprocess dataframe into input numpy array
    train_data = np.stack([np.stack(train['Norm_Spread'].values),
                           np.stack(train['S1_Return'].values),
                           np.stack(train['S2_Return'].values)], axis=1)
    train_labels = train[['Revert', 'Norm_Rtop', 'Norm_Top', 'Norm_Close', 'Norm_Tax']].values

    val_data = np.stack([np.stack(val['Norm_Spread'].values),
                         np.stack(val['S1_Return'].values),
                         np.stack(val['S2_Return'].values)], axis=1)
    val_labels = val[['Revert', 'Norm_Rtop', 'Norm_Top', 'Norm_Close', 'Norm_Tax']].values

    test_data = np.stack([np.stack(test['Norm_Spread'].values),
                         np.stack(test['S1_Return'].values),
                         np.stack(test['S2_Return'].values)], axis=1)
    test_labels = test[['Revert', 'Norm_Rtop', 'Norm_Top', 'Norm_Close', 'Norm_Tax']].values

    print("Train data shape:", train_data.shape)
    print("Valid data shape:", val_data.shape)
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
        default=None
    )
    cli_args = parser.parse_args()

    main_time = utils.get_time()
    main(args, split_info,
        mode=args.mode,
        model_path=(PathRoot + args.model_path if args.model_path is not None else None),
        main_time=main_time
        )
