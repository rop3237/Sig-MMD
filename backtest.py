import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import os
from prev_backtest import matrix_trading
import utils
import datetime
import time
from datetime import datetime
from matplotlib.dates import DateFormatter, DayLocator
from hyperparameters import PathRoot, current_time
from scipy.optimize import minimize
import json

import warnings

#warnings.filterwarnings("error")
warnings.filterwarnings("error", category=RuntimeWarning)
warnings.filterwarnings("ignore", message=".*not compiled with flash attention.*", category=UserWarning)

formation_table_cache = dict()
stock_minute_data_cache = dict()


# given dir_name(data of specific stock of specific year), num(specific day)
# return minuted-price table and the date
def my_get_stock_minute_data(dir_name, date):
    in_sample_data = pd.DataFrame()
    if "minprice" in dir_name:
        postname = "_min_stock.csv"
    else:
        postname = "_averagePrice_min.csv"

    # print(dir_name  +  date + postname)
    df = pd.read_csv(dir_name + date + postname, encoding='utf-8')

    # drop last 5 or 4 min for the reason in senpai's QA, and leave last price for close price
    if len(df) == 271:
        df = df.drop([266, 267, 268, 269, 270])
    elif len(df) == 270:
        df = df.drop([266, 267, 268, 269])
    test = []
    h = 9
    m = 1
    while len(test) != len(df):
        # close price
        if len(test) == len(df) - 1:
            test.append(datetime.strptime(date, '%Y%m%d').replace(hour=13, minute=30))
        # else
        else:
            test.append(datetime.strptime(date, '%Y%m%d').replace(hour=h, minute=m))
        if m == 59:
            m = 0
            h = h + 1
        else:
            m = m + 1

    df['datetime'] = test
    df['date'] = [date] * len(df)
    in_sample_data = pd.concat([in_sample_data, df], ignore_index=True, sort=True)
    return in_sample_data, date


# given specific date, specific year formation table folder_name, is_trend_stationary, stock1[:4627], stock2[:4627]
def my_get_formation_table(stock_date, data_folder, trend_stationary=False, stock1=None, stock2=None):
    # get formation table csv data
    # noinspection PyBroadException
    try:

        formation_path = os.path.join(
            data_folder,
            f"{stock_date}_150min_nonStationary_lag5_pvalue95.csv"
        )
        
        # no formation table at that day ex: 20180108, 20180109
        if not os.path.isfile(formation_path):
            print(f"{formation_path} does not exist!")
            return pd.DataFrame()

        # read formation table
        global formation_table_cache

        if stock_date in formation_table_cache:
            table = formation_table_cache[stock_date]
        else:
            table = pd.read_csv(formation_path)
            print(formation_path)

            table.rename(
                columns={
                    'S1': 'stock1',
                    'S2': 'stock2',
                    'Johansen_std': 'Estd',
                    'Johansen_intercept': 'Emu',
                    'VECM_Model_Type': 'model'
                },
                inplace=True
            )

            if trend_stationary:
                table = table[table['model'] > 3]
            else:
                table = table[table['model'] <= 3]

            table.dropna(inplace=True)
            table.reset_index(drop=True, inplace=True)

            table['stock1'] = table['stock1'].astype(int)
            table['stock2'] = table['stock2'].astype(int)

            formation_table_cache[stock_date] = table

    except Exception as e:
        print("Formation table error:", e)
        table = pd.DataFrame()

    if stock1 is not None and stock2 is not None:

        if len(
            table[
                (table.stock1 == int(stock1)) &
                (table.stock2 == int(stock2))
            ]
        ) == 0:
            table = table[
                (table.stock1 == int(stock2)) &
                (table.stock2 == int(stock1))
            ]
        else:
            table = table[
                (table.stock1 == int(stock1)) &
                (table.stock2 == int(stock2))
            ]

        if len(table) == 0:
            raise ValueError(
                f"empty stock1:{stock1}, stock2:{stock2}; "
                f"date:{stock_date}"
            )

        table.reset_index(drop=True, inplace=True)

    elif stock1 is None and stock2 is None:
        pass
    else:
        raise ValueError("stock1 and stock2 must given")

    return table


def real_env_reward(s1, s2, date, actions, tick=False, open_delete=16, close_delete=0):
    date = str(date)
    year = date[:4]
    data_folder = PathRoot + f"formation_table\\BIC_based_model_selection\\{year}\\"
    if s1 > s2:
        s1, s2 = s2, s1

    table = my_get_formation_table(stock_date=date, data_folder=data_folder, trend_stationary=False, stock1=s1,
                                   stock2=s2)

    year_data_folder = PathRoot + f"stock_data\\min_data\\{year}"

    global stock_minute_data_cache

    if date in stock_minute_data_cache:
        day1, day1_date, day1_tick, day1_tick_date = stock_minute_data_cache[date]
    else:
        # day1 == avg price of every minute data
        # day1_tick = last price of every minute data
        day1, day1_date = my_get_stock_minute_data(f'{year_data_folder}\\averageprice\\', date)

        # table of minuted-price in numth day and its date
        day1_tick, day1_tick_date = my_get_stock_minute_data(f'{year_data_folder}\\minprice\\', date)

        stock_minute_data_cache[date] = (day1, day1_date, day1_tick, day1_tick_date)

    if not tick:
        trigger_data = day1_tick.iloc[165: 266, :]
        trigger_data.index = np.arange(0, len(trigger_data), 1)
    else:
        sec_5 = np.arange(9000 + 60 * 16, day1_tick.shape[0] - 1, 5)
        trigger_data = day1_tick.iloc[sec_5, :]
        trigger_data = trigger_data.reset_index(drop=True)
    # t = trading simulator, in matrix_trading.py

    t = matrix_trading.Trading(tick=False,
                               table=table,
                               formation_period=150,
                               trading_period=100,
                               open_delete=0,
                               close_delete=0,
                               avg_min_data=day1,
                               trigger_data=trigger_data,
                               all_trigger_data=day1_tick,
                               open_times=actions[0],
                               close_times=0,
                               stop_loss_times=actions[1],
                               maxi=5,
                               tax_cost=0.0015,
                               cost_gate=0.0015,
                               capital=50000000,
                               cost_gate_type=0,
                               dump=False,
                               folder_name='folder_name',
                               method=None,
                               reward_type=None,
                               output_stock_price=False,
                               trend_stationary=False)

    # df = trading profit of all pairs on current date by current action
    # daily_performance_df = df
    # the tax is only calculated when selling the stock, not buying the stock
    df = t.pairs_trading_back_test(stock_date=date, open40=True, folder_name='folder_name', use_adf=False,
                                   use_fore_lag5=False, new_std=True)

    return df


class Backtest():
    def __init__(self, model=None,
                 Data=None,
                 open_prob_threshold=0.65,
                 mode="GaussCopGumLoss",
                 experiment_file=None,
                 must_open=False,
                 do_copula_model=True,
                 sl_offset=None,
                 sl_sigma=0.999,
                 do_dynamic_sl=True,
                 data_name="Test",
                 do_discard_expect_prof_threshold=False,
                 expect_prof_threshold=None,
                 use_adj_expect_prof=True,
                 args=None,
                 split_info=None
                 ):
        self.model = model
        self.mode = mode

        if self.model:
            self.do_copula_model = model.do_copula_model
        else:
            self.do_copula_model = do_copula_model

        if not experiment_file:
            self.experiment_file = current_time
        else:
            self.experiment_file = experiment_file
        self.do_dynamic_sl = do_dynamic_sl
        if self.do_dynamic_sl:
            assert sl_sigma is not None
            self.sl_sigma = sl_sigma
        else:
            assert sl_offset is not None
            self.sl_offset = sl_offset

        if must_open:
            self.open_prob_threshold = 0.0
        else:
            self.open_prob_threshold = open_prob_threshold

        self.do_discard_expect_prof_threshold = do_discard_expect_prof_threshold
        self.expect_prof_threshold = expect_prof_threshold
        self.use_adj_expect_prof = use_adj_expect_prof

        self.data = Data.copy()
        self.data_size = len(self.data)
        print("Backtest data size :  ", self.data_size)

        self.notes_set = ["Non_Open",
                          "Discard_NegExp",
                          "Below_Tax",
                          "Normal_Close",
                          "Stop_Loss",
                          "Exit",
                          "Above"
                          ]

        self.today_profit = 0.0
        self.day_profit_history = []
        self.day_cumulative_profit = []
        self.today_capital = 0.0
        self.day_capital_history = []
        self.day_return_history = []

        self.records_list = []
        self.records_df = None
        self.data_name = data_name
        self.current_date = None

        self.backtest_dir = f"Record/{self.experiment_file}/{self.data_name}/"
        if not os.path.exists(PathRoot + self.backtest_dir):
            os.makedirs(PathRoot + self.backtest_dir)
        if args is not None:
            args_dict = args._asdict()
            with open(PathRoot + self.backtest_dir + 'hyperparameters.json', 'w') as json_file:
                json.dump(args_dict, json_file, indent=4)
        if split_info is not None:
            split_info_dict = split_info._asdict()
            with open(PathRoot + self.backtest_dir + 'split_info.json', 'w') as json_file:
                json.dump(split_info_dict, json_file, indent=4)

    def summarize_daily_performence(self, date):
        if len(self.day_cumulative_profit) == 0:
            self.day_cumulative_profit = [[int(self.current_date),
                                           self.today_profit]]
        else:
            self.day_cumulative_profit.append([int(self.current_date),
                                               self.day_cumulative_profit[-1][1] + self.today_profit])
        self.day_profit_history.append([int(self.current_date), self.today_profit])
        self.day_capital_history.append([int(self.current_date), self.today_capital])
        self.day_return_history.append(
            [int(self.current_date), self.today_profit / self.today_capital if self.today_capital != 0 else 0])

        # reset daily data
        self.today_profit = 0.0
        self.today_capital = 0.0
        self.current_date = date

    def get_Thresholds_ExpProf(self, mode, use_adj_expect_prof, predict_rtop, predict_sigma_rtop,
                               predict_top, predict_sigma_top,
                               predict_close, predict_sigma_close,
                               r12, r13, r23,
                               c):

        if mode == "GaussCopGumLoss":
            assert self.do_copula_model
            To, expected_return = utils.find_opt_open_threshold(1, r12, r13,
                                                                r12, 1, r23,
                                                                r13, r23, 1,
                                                                predict_rtop, predict_sigma_rtop,
                                                                predict_top, predict_sigma_top,
                                                                predict_close, predict_sigma_close,
                                                                c,
                                                                mode="Gumbel", adj=use_adj_expect_prof,
                                                                opt_grain=100,
                                                                integral_grain=10,
                                                                early_stop=5)
            if self.do_dynamic_sl:
                Tsl = utils.Gumbel_distribution_q(predict_rtop, predict_sigma_rtop, q=self.sl_sigma)
            else:
                Tsl = self.sl_offset + To
        elif mode == "GaussCopNormLoss":
            assert self.do_copula_model
            To, expected_return = utils.find_opt_open_threshold(1, r12, r13,
                                                                r12, 1, r23,
                                                                r13, r23, 1,
                                                                predict_rtop, predict_sigma_rtop,
                                                                predict_top, predict_sigma_top,
                                                                predict_close, predict_sigma_close,
                                                                c,
                                                                mode="Normal", adj=use_adj_expect_prof,
                                                                opt_grain=100,
                                                                integral_grain=10,
                                                                early_stop=5)
            if self.do_dynamic_sl:
                Tsl = utils.Normal_distribution_q(predict_rtop, predict_sigma_rtop, q=self.sl_sigma)
            else:
                Tsl = self.sl_offset + To
        elif mode == "GumIndLoss":
            assert not self.do_copula_model

            opt_result = minimize(utils.neg_expect_profit_Gumbel, x0=0, bounds=[[0,predict_rtop]],
                                  args=(predict_rtop, predict_sigma_rtop, predict_top,
                                        predict_sigma_top, predict_close, c, use_adj_expect_prof))
            To = opt_result.x[0]
            expected_return = -opt_result.fun

            if self.do_dynamic_sl:
                Tsl = utils.Gumbel_distribution_q(predict_rtop, predict_sigma_rtop, q=self.sl_sigma)
            else:
                Tsl = self.sl_offset + To
        elif mode == "NormIndLoss":
            assert not self.do_copula_model
            opt_result = minimize(utils.neg_expect_profit_Normal, x0=0, bounds=[[0,predict_rtop]],
                                  args=(predict_rtop, predict_sigma_rtop, predict_top,
                                        predict_sigma_top, predict_close, c, use_adj_expect_prof))
            To = opt_result.x[0]
            expected_return = -opt_result.fun

            if self.do_dynamic_sl:
                Tsl = utils.Normal_distribution_q(predict_rtop, predict_sigma_rtop, q=self.sl_sigma)
            else:
                Tsl = self.sl_offset + To
        else:
            raise ValueError("Only GaussCopNormLos, GaussCopNormLos, GumIndLoss, or NormIndLoss")

        return To, Tsl, expected_return

    def trade(self,
              existed_paras=None,
              existed_revert_prob=None,
              existed_cor_mat=None,
              timer_precision=100):

        # pred_paras = predict parameters ; revert_prob = open probability ; cor_mat = R12, R13, R23
        if existed_paras is not None and existed_revert_prob is not None:
            paras, revert_prob = existed_paras, existed_revert_prob
            if existed_cor_mat is not None and self.do_copula_model:
                cor_mat = existed_cor_mat
            else:
                # independent assumption
                cor_mat = np.zeros((self.data_size, 3))  # data_size x (r12, r13, r23)
        elif self.model:
            x = np.stack([np.stack(self.data['Norm_Spread'].values),
                          np.stack(self.data['S1_Return'].values),
                          np.stack(self.data['S2_Return'].values)], axis=1)
            if self.do_copula_model:
                revert_prob, paras, cor_mat = self.model.select_action(x)
            else:
                revert_prob, paras = self.model.select_action(x)
                cor_mat = np.zeros((len(x), 3))
        else:
            raise ValueError("If no model given, please give predetermined parameters")

        start = time.time()
        self.current_date = self.data.iloc[0]["Date"]
        for i in range(self.data_size):
            utils.timer(i, self.data_size, start, timer_precision)

            w1, w2, capital = 0, 0, 0
            stock1_num, stock2_num = 0, 0
            close_timing = -999
            open_timing = -999
            To = 0
            To_final = 0
            Tsl = 0
            expected_return = 0
            note = None

            d = self.data.iloc[i]
            s1, s2 = d["S1"], d["S2"]
            date = d["Date"]
            pair_revert = d["Revert"]
            c = d["Norm_Tax"]
            revert_probability = revert_prob[i, 1]

            predict_rtop = paras[i, 0]
            predict_sigma_rtop = paras[i, 1]
            predict_top = paras[i, 2]
            predict_sigma_top = paras[i, 3]
            predict_close = paras[i, 4]
            predict_sigma_close = paras[i, 5]
            r12 = cor_mat[i, 0]
            r13 = cor_mat[i, 1]
            r23 = cor_mat[i, 2]

            if date != self.current_date:
                self.summarize_daily_performence(date)

            # revert probability is less than threshold
            if revert_probability < self.open_prob_threshold:
                To_final = -1
                note = self.notes_set[0]  # "Model predict Non Open scenario"

            # open probability > threshold
            if To_final != -1:
                To, Tsl, expected_return = self.get_Thresholds_ExpProf(self.mode, self.use_adj_expect_prof,
                                                                       predict_rtop, predict_sigma_rtop,
                                                                       predict_top, predict_sigma_top,
                                                                       predict_close, predict_sigma_close,
                                                                       r12, r13, r23, c)
                if To < c:
                    To_final = -1
                    note = self.notes_set[2]  # "Below Tax scenario"
                elif self.do_discard_expect_prof_threshold and expected_return < self.expect_prof_threshold:
                    To_final = -1
                    note = self.notes_set[1]  # "Discard Negative Expected Profit scenario"
                else:
                    To_final = To

            # open probability > threshold,
            # open threshold > tax cost,
            # and didn't be discarded
            if To_final != -1:

                # True backtest
                actions = [To_final, Tsl]
                trade = real_env_reward(s1, s2, date, actions, tick=False).iloc[0][6]

                backtest_profit = trade["reward"]
                close_timing = trade["close_timing"]
                open_timing = trade["open_timing"]
                capital = trade["capital"]
                stock1_num, stock2_num = trade['stock1_num'], trade['stock2_num']
                w1, w2 = trade["w1"], trade["w2"]

                self.today_capital += capital
                self.today_profit += backtest_profit

                if trade["record"] == 666:
                    note = self.notes_set[3]  # "Normal Close scenario"
                elif trade["record"] == -2:
                    note = self.notes_set[4]  # "Stop Loss scenario",
                elif trade["record"] == -4:
                    note = self.notes_set[5]  # "Force Exit scenario",
                elif trade["record"] == 0:
                    note = self.notes_set[6]  # "Above top scenario",
                else:
                    raise ValueError("Note error")
            else:
                backtest_profit = 0

            current_record = pd.DataFrame({
                "Date": date,
                "S1": s1,
                "S2": s2,
                "rtop": predict_rtop,
                "rtop_sigma": predict_sigma_rtop,
                "top": predict_top,
                "top_sigma": predict_sigma_top,
                "close": predict_close,
                "close_sigma": predict_sigma_close,
                "r12": r12,
                "r13": r13,
                "r23": r23,
                "Open_Threshold": To,
                "Stop_Loss_Threshold": Tsl,
                "Stop_Loss_offset": Tsl - To,
                "Final_Open_Threshold": To_final,
                "Revert_Prob": revert_probability,
                "Expected_Return": expected_return,
                "Backtest_Profit": backtest_profit,
                "stock1_num": stock1_num,
                "stock2_num": stock2_num,
                "W1": w1,
                "W2": w2,
                "Capital": capital,
                "Close_timing": close_timing,
                "Open_timing": open_timing,
                "Revert": d["Revert"],
                "Norm_Rtop": d["Norm_Rtop"],
                "Norm_Top": d["Norm_Top"],
                "Norm_Close": d["Norm_Close"],
                "Norm_Tax": d["Norm_Tax"],
                "note": note,
            }, index=[i])
            self.records_list.append(current_record)

        # last day record
        self.summarize_daily_performence(self.current_date)

        '''-------------------------------------------Store results-------------------------------------------'''

        self.records_df = pd.concat(self.records_list, axis=0)
        self.records_df.to_csv(PathRoot + self.backtest_dir + f"record.csv")
        print("records.csv saved")

        return self.records_df, paras, revert_prob, cor_mat

    def constant_threshold_trade(self, constant_open=None, constant_SL=None, timer_precision=100):

        # pred_paras = predict parameters ; revert_prob = open probability ; cor_mat = R12, R13, R23
        if constant_open is None or constant_SL is None:
            raise ValueError("Please give constant_open and constant_SL in constant threhold trade")

        start = time.time()
        self.current_date = self.data.iloc[0]["Date"]
        for i in range(self.data_size):
            utils.timer(i, self.data_size, start, precision=100)

            To_final = constant_open
            Tsl = constant_SL

            d = self.data.iloc[i]
            s1, s2 = d["S1"], d["S2"]
            date = d["Date"]
            pair_revert = d["Revert"]

            if date != self.current_date:
                self.summarize_daily_performence(date)

            # True backtest
            actions = [constant_open, constant_SL]
            trade = real_env_reward(s1, s2, date, actions, tick=False).iloc[0][6]

            backtest_profit = trade["reward"]
            close_timing = trade["close_timing"]
            open_timing = trade["open_timing"]
            capital = trade["capital"]
            stock1_num, stock2_num = trade['stock1_num'], trade['stock2_num']
            w1, w2 = trade["w1"], trade["w2"]

            self.today_capital += capital
            self.today_profit += backtest_profit

            if trade["record"] == 666:
                note = self.notes_set[3]  # "Normal Close scenario"
            elif trade["record"] == -2:
                note = self.notes_set[4]  # "Stop Loss scenario",
            elif trade["record"] == -4:
                note = self.notes_set[5]  # "Force Exit scenario",
            elif trade["record"] == 0:
                note = self.notes_set[6]  # "Above top scenario",
            else:
                raise ValueError("Note error")

            current_record = pd.DataFrame({
                "Date": date,
                "S1": s1,
                "S2": s2,
                "Stop_Loss_Threshold": Tsl,
                "Final_Open_Threshold": To_final,
                "Backtest_Profit": backtest_profit,
                "stock1_num": stock1_num,
                "stock2_num": stock2_num,
                "W1": w1,
                "W2": w2,
                "Capital": capital,
                "Close_timing": close_timing,
                "Open_timing": open_timing,
                "Revert_Prob": 1,
                "Revert": d["Revert"],
                "Norm_Rtop": d["Norm_Rtop"],
                "Norm_Top": d["Norm_Top"],
                "Norm_Close": d["Norm_Close"],
                "Norm_Tax": d["Norm_Tax"],
                "note": note,
            }, index=[i])
            self.records_list.append(current_record)

        # last day record
        self.summarize_daily_performence(self.current_date)

        '''-------------------------------------------Store results-------------------------------------------'''

        self.records_df = pd.concat(self.records_list, axis=0)
        self.records_df.to_csv(PathRoot + self.backtest_dir + f"record.csv")
        print("records.csv saved")

        return self.records_df, constant_open, constant_SL

    def summary_output(self):

        records_size = len(self.records_df)

        TP = 0
        TN = 0
        FP = 0
        FN = 0
        # count confusion matrix of predicting reverting
        for i in range(records_size):
            revert_probability = self.records_df.iloc[i].Revert_Prob
            Norm_Rtop = self.records_df.iloc[i].Norm_Rtop
            revert = (Norm_Rtop != -1)
            if revert_probability < self.open_prob_threshold:
                if not revert:
                    TN += 1
                else:
                    FN += 1
            else:
                if revert:
                    TP += 1
                else:
                    FP += 1

        model_output_summery = dict()
        model_output_summery["TP"] = TP / records_size
        model_output_summery["TN"] = TN / records_size
        model_output_summery["FP"] = FP / records_size
        model_output_summery["FN"] = FN / records_size
        model_output_summery["accuracy"] = (TP + TN) / records_size
        if (TN + FP) > 0:
            model_output_summery["recall"] = TN / (TN + FP)

        model_output_summery["Mean Top"] = np.mean(self.records_df["top"])
        model_output_summery["Max Top"] = np.max(self.records_df["top"])
        model_output_summery["Min Top"] = np.min(self.records_df["top"])
        model_output_summery["STD Top"] = np.std(self.records_df["top"])

        model_output_summery["Mean Top Sigma"] = np.mean(self.records_df["top_sigma"])
        model_output_summery["Max Top Sigma"] = np.max(self.records_df["top_sigma"])
        model_output_summery["Min Top Sigma"] = np.min(self.records_df["top_sigma"])
        model_output_summery["STD Top Sigma"] = np.std(self.records_df["top_sigma"])

        model_output_summery["Mean RTop"] = np.mean(self.records_df["rtop"])
        model_output_summery["Max RTop"] = np.max(self.records_df["rtop"])
        model_output_summery["Min RTop"] = np.min(self.records_df["rtop"])
        model_output_summery["STD RTop"] = np.std(self.records_df["rtop"])

        model_output_summery["Mean RTop Sigma"] = np.mean(self.records_df["rtop_sigma"])
        model_output_summery["Max RTop Sigma"] = np.max(self.records_df["rtop_sigma"])
        model_output_summery["Min RTop Sigma"] = np.min(self.records_df["rtop_sigma"])
        model_output_summery["STD RTop Sigma"] = np.std(self.records_df["rtop_sigma"])

        model_output_summery["Mean Close"] = np.mean(self.records_df["close"])
        model_output_summery["Max Close"] = np.max(self.records_df["close"])
        model_output_summery["Min Close"] = np.min(self.records_df["close"])
        model_output_summery["STD Close"] = np.std(self.records_df["close"])

        model_output_summery["Mean Open Threshold"] = np.mean(self.records_df["Open_Threshold"])
        model_output_summery["Max Open Threshold"] = np.max(self.records_df["Open_Threshold"])
        model_output_summery["Min Open Threshold"] = np.min(self.records_df["Open_Threshold"])
        model_output_summery["STD Open Threshold"] = np.std(self.records_df["Open_Threshold"])

        opened_records = self.records_df[self.records_df["Final_Open_Threshold"] > 0]
        model_output_summery["Mean Opened Threshold"] = np.mean(opened_records["Final_Open_Threshold"])
        model_output_summery["Max Opened Threshold"] = np.max(opened_records["Final_Open_Threshold"])
        model_output_summery["Min Opened Threshold"] = np.min(opened_records["Final_Open_Threshold"])
        model_output_summery["STD Opened Threshold"] = np.std(opened_records["Final_Open_Threshold"])

        model_output_summery["Mean Stop Loss"] = np.mean(self.records_df["Stop_Loss_Threshold"])
        model_output_summery["Max Stop Loss"] = np.max(self.records_df["Stop_Loss_Threshold"])
        model_output_summery["Min Stop Loss"] = np.min(self.records_df["Stop_Loss_Threshold"])
        model_output_summery["STD Stop Loss"] = np.std(self.records_df["Stop_Loss_Threshold"])

        '''-------------------------------------------Store results-------------------------------------------'''

        pd.DataFrame(list(model_output_summery.items()), columns=["Summery", "Value"]).to_csv(
            PathRoot + self.backtest_dir + f"model_output_summery.csv")
        print("model_output_summery.csv saved")

    def summary_record(self):

        records_size = len(self.records_df)

        # true environment summery
        backtest_performance_summery = dict()

        non_open_case = self.records_df[self.records_df["note"] == self.notes_set[0]]
        discard_case = self.records_df[self.records_df["note"] == self.notes_set[1]]
        below_tax_case = self.records_df[self.records_df["note"] == self.notes_set[2]]
        normal_close_case = self.records_df[self.records_df["note"] == self.notes_set[3]]
        stop_loss_case = self.records_df[self.records_df["note"] == self.notes_set[4]]
        force_close_case = self.records_df[self.records_df["note"] == self.notes_set[5]]
        above_top_case = self.records_df[self.records_df["note"] == self.notes_set[6]]

        backtest_win_case = self.records_df[self.records_df["Backtest_Profit"] > 0]
        backtest_lose_case = self.records_df[self.records_df["Backtest_Profit"] < 0]
        backtest_tie_case = self.records_df[self.records_df["Backtest_Profit"] == 0]

        Backtest_Profit = self.records_df["Backtest_Profit"]

        open_count = len(normal_close_case) + len(stop_loss_case) + len(force_close_case)
        backtest_performance_summery["Total open count"] = open_count
        # Win rate + Tie rate + Lose rate should equal to 1
        if open_count > 0:
            backtest_performance_summery["Win per open"] = len(backtest_win_case) / open_count
            backtest_performance_summery["Lose per open"] = len(backtest_lose_case) / open_count
        backtest_performance_summery["Win per record"] = len(backtest_win_case) / records_size
        backtest_performance_summery["Lose per record"] = len(backtest_lose_case) / records_size
        backtest_performance_summery["Tie per record"] = len(backtest_tie_case) / records_size

        backtest_performance_summery["Non Open per record"] = len(non_open_case) / records_size
        backtest_performance_summery["Discard per record"] = len(discard_case) / records_size
        backtest_performance_summery["Below Tax per record"] = len(below_tax_case) / records_size
        backtest_performance_summery["Above Top per record"] = len(above_top_case) / records_size

        backtest_performance_summery["Normal Close per open"] = len(normal_close_case) / open_count
        backtest_performance_summery["Stop Loss per open"] = len(stop_loss_case) / open_count
        backtest_performance_summery["Force Close per open"] = len(force_close_case) / open_count

        backtest_performance_summery["Earn amount"] = backtest_win_case["Backtest_Profit"].sum()
        backtest_performance_summery["Loss amount"] = backtest_lose_case["Backtest_Profit"].sum()
        backtest_performance_summery["Total P&L"] = Backtest_Profit.sum()

        if open_count > 0:
            backtest_performance_summery["Profit per open"] = Backtest_Profit.sum() / open_count
        if len(backtest_win_case) > 0:
            backtest_performance_summery["True earn amount per win count"] = backtest_win_case["Backtest_Profit"].mean()
        if len(backtest_lose_case) > 0:
            backtest_performance_summery["True Lose amount per lose count"] = backtest_lose_case[
                "Backtest_Profit"].mean()

        if len(self.day_return_history) > 0:
            SHR = utils.calculate_Sharpe_Ratio(np.array(self.day_return_history)[:, 1])
            SOR = utils.calculate_Sortino_Ratio(np.array(self.day_return_history)[:, 1])
            backtest_performance_summery["Sharp ratio(daily)"] = SHR
            backtest_performance_summery["Sortino ratio(daily)"] = SOR

        if len(self.day_cumulative_profit) > 0:
            MDD = utils.calculate_MDD(np.array(self.day_cumulative_profit)[:, 1], percent=False)
            MDD_percent = utils.calculate_MDD(np.array(self.day_cumulative_profit)[:, 1], percent=True)
            backtest_performance_summery["MDD"] = MDD
            backtest_performance_summery["MDD_percent"] = MDD_percent

        '''-------------------------------------------Store results-------------------------------------------'''

        pd.DataFrame(list(backtest_performance_summery.items()), columns=["Summery", "Value"]).to_csv(
            PathRoot + self.backtest_dir + f"backtest_performance_summery.csv")
        print("backtest_performance_summery.csv saved")

    def summary_daily_record(self):

        eachday_record = pd.DataFrame({
            "Date": np.array(self.day_profit_history)[:, 0],
            "profit": np.array(self.day_profit_history)[:, 1],
            "cumulative_profit": np.array(self.day_cumulative_profit)[:, 1],
            "capital": np.array(self.day_capital_history)[:, 1],
            "return": np.array(self.day_return_history)[:, 1],
        }, index=np.array(self.day_profit_history)[:, 0])

        '''-------------------------------------------Store results-------------------------------------------'''

        eachday_record.to_csv(PathRoot + self.backtest_dir + f"eachday_record.csv")
        print("eachday_record.csv saved")

    def plot_single_output_distribution(self, title, name, data, vertical=0):
        plt.title(title)
        plt.hist(data, bins=1000, edgecolor='black')
        plt.axvline(vertical, c='r')
        plt.savefig(name)
        plt.close()

    def plot_output_distributions(self):
        dir = self.backtest_dir + "output_distributions/"
        if not os.path.exists(PathRoot + dir):
            os.makedirs(PathRoot + dir)

        revert_pairs = self.records_df[self.records_df["Norm_Rtop"] != -1]
        revert_open_pairs = revert_pairs[revert_pairs["Final_Open_Threshold"] != -1]
        final_action = revert_open_pairs["Final_Open_Threshold"].values
        self.plot_single_output_distribution("Final Open Threshold Distribution (reverted pairs and opened pairs only)",
                                             PathRoot + dir + f"Final_Open_Threshold.png",
                                             final_action,
                                             vertical=np.mean(final_action))

        rtop = revert_open_pairs["rtop"].values
        self.plot_single_output_distribution("Predicted Rtop Distribution (reverted pairs and opened pairs only)",
                                             PathRoot + dir + f"Rtop.png",
                                             rtop,
                                             vertical=np.mean(rtop))

        top = revert_open_pairs["top"].values
        self.plot_single_output_distribution("Predicted Top Distribution (reverted pairs and opened pairs only)",
                                             PathRoot + dir + f"Top.png",
                                             top,
                                             vertical=np.mean(top))

        close = revert_open_pairs["close"].values
        self.plot_single_output_distribution("Predicted Close Distribution (reverted pairs and opened pairs only)",
                                             PathRoot + dir + f"Close.png",
                                             close,
                                             vertical=np.mean(close))

    def summary(self, do_summary_output=True,
                do_summary_record=True,
                do_summary_daily_record=True,
                do_plot_output_distributions=True,
                do_plot_daily_tradings=True):
        records_size = len(self.records_df)
        print("records_size is equal to data_size: ", records_size == self.data_size)

        if do_summary_output:
            self.summary_output()
        if do_summary_record:
            self.summary_record()
        if do_summary_daily_record:
            self.summary_daily_record()
        if do_plot_output_distributions:
            self.plot_output_distributions()
        if do_plot_daily_tradings:
            self.plot_daily_tradings()

    def read_record(self, record_path):
        # TODO: check the logic here to make it able to summarize performance
        # "Date": np.array(self.day_profit_history)[:, 0],
        #             "profit": np.array(self.day_profit_history)[:, 1],
        #             "cumulative_profit": np.array(self.day_cumulative_profit)[:, 1],
        #             "capital": np.array(self.day_capital_history)[:, 1],
        #             "return": np.array(self.day_return_history)[:, 1],
        # need solved
        if ".csv" not in record_path:
            raise ValueError(".csv file only")
        if os.path.exists(record_path):
            self.records_df = pd.read_csv(record_path, index_col=0)
            print("Record.csv length:", len(self.records_df))
        else:
            raise ValueError(record_path, "not exist")

    def plot_single_daily_trading(self, title, name, data, dates):
        plt.title(title)
        dates_list = [datetime.strptime(str(int(date))[2:], "%y%m%d") for date in dates]
        plt.plot(dates_list, data)
        date_format = DateFormatter("%y%m%d")
        plt.gca().xaxis.set_major_formatter(date_format)
        plt.gca().xaxis.set_major_locator(
            DayLocator(interval=(len(dates) // 10 if len(dates) // 10 > 1 else 1)))
        plt.gcf().autofmt_xdate()
        plt.savefig(name)
        plt.close()

    def plot_daily_tradings(self):
        dir = self.backtest_dir + "daily_tradings/"
        if not os.path.exists(PathRoot + dir):
            os.makedirs(PathRoot + dir)

        self.plot_single_daily_trading("Each Day Profit",
                                       PathRoot + dir + f"EachDay_profit.png",
                                       np.array(self.day_profit_history)[:, 1],
                                       np.array(self.day_profit_history)[:, 0])

        self.plot_single_daily_trading("Cumulative Each Day Profit",
                                       PathRoot + dir + f"Cumulative_profit.png",
                                       np.array(self.day_cumulative_profit)[:, 1],
                                       np.array(self.day_cumulative_profit)[:, 0])

        self.plot_single_daily_trading("Each Day Capital",
                                       PathRoot + dir + f"Each_day_capital.png",
                                       np.array(self.day_capital_history)[:, 1],
                                       np.array(self.day_capital_history)[:, 0])

        self.plot_single_daily_trading("Each Day Return",
                                       PathRoot + dir + f"Each_day_return.png",
                                       np.array(self.day_return_history)[:, 1],
                                       np.array(self.day_return_history)[:, 0])

