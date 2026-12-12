# GGWP

**GGWP** stands for "Good Game Well Play"

...just kidding, it's **"Gaussian-copula/Gumbel distribution With Pairs trading strategy"**

## Prepare Your Data

### Input data includes minute stock price(.csv) and formation table(.csv)

Sample data are in **stock_data** and **formation_table**, one should prepare minute stock price(.csv) and formation table(.csv) and follow the path of sample files.

## Prepare Your Setting

You should modify **hyperparameters.py**  to fit your settings. (**PathRoot** is the first parameter you should modify first. It should be set as the path to GGWP folder)

## How to Create Environment?

1. Open Anaconda prompt
2. cd to GGWP folder
3. Enter the command: conda env create --file=environment.yml
4. Select the interpreter in the bottom right corner of VSCode
5. Choose "GGWP_ENV"

## How to Run?

Just run main.py in VSCode, or any IDE you like.

## Output

### Output data includes NN models(.pth) and transaction data/performance(.csv)

Sample output are in **train_ckpt** and **Record**

# Hyperparameters

## Testcase: 選擇你需要的資料時段

一個 `testcase` 包含以下內容:

- **start_year**, **start_month**: 資料時段的起始年份與月份
- **end_year**, **end_month**: 資料時段的結束年份與月份
- **split_dict**: 資料集的分割設定
  - `train_start`: 訓練集的開始日期，格式為 YYYYMMDD
  - `train_end`: 訓練集的結束日期，格式為 YYYYMMDD
  - `validate_start`: 驗證集的開始日期，格式為 YYYYMMDD
  - `validate_end`: 驗證集的結束日期，格式為 YYYYMMDD
  - `test_start`: 測試集的開始日期，格式為 YYYYMMDD
  - `test_end`: 測試集的結束日期，格式為 YYYYMMDD

## 路徑設定
- **PathRoot**: 資料夾路徑，`main.py` 需要放置於此路徑
- **preprocess_data_path**: 預處理資料的存放路徑
- **current_time**: 使用 `utils.get_time()` 來紀錄當前時間（無需修改）
- **save_root**: 儲存模型的資料夾路徑

## 市場參數
- **Tax**: 交易稅率，用於計算交易稅的扣除以及判斷是否開倉
- **open_delete**: 開盤刪除的時間長度
- **close_delete**: 收盤刪除的時間長度
- **formation_period**: formation period的時間長度
- **trading_period**: trading period的時間長度

## 執行模式
- **model_path**: 設定為 `None` 代表隨機初始化模型，或者可以設定為已有的模型路徑以載入模型(.pth)
- **mode**: 模式選擇，`"train"` 代表訓練與回測，`"test"` 代表僅進行回測

## 訓練參數
- **batch_size**: 一次更新處理的資料筆數
- **lr**: 學習率 (learning rate)
- **norm_clip**: 更新範圍的限制，數字越小限制越大
- **optim**: 選擇優化器，預設為 `Adam`
- **num_epochs**: 最大訓練 epoch 數
- **early_stop_count**: 當 validation loss 在指定 epoch 次數內未再下降時提早停止訓練
- **save_freq**: 模型儲存頻率（每隔多少個 epoch）
- **device**: 訓練設備，預設為 `"cuda"`
- **num_workers**: 資料載入的工作執行緒數量，預設為 0

## 損失函數設定
- **loss_set**: 損失函數類型選擇，包含以下選項:
  - `GaussCopGumLoss`: Gaussian Copula + Gumbel 分佈
  - `GaussCopNormLoss`: Gaussian Copula + Normal 分佈
  - `GumIndLoss`: Gumbel 分佈
  - `NormIndLoss`: Normal 分佈
- **loss_type**: 選擇損失函數，需從 `loss_set` 中選擇一個

## 模型架構設定
- **do_data_aug**: 是否進行資料增強
- **do_resnet**: 是否使用 ResNet module
- **do_trans_enc**: 是否使用 Transformer Encoder module

## 交易策略設定
- **must_open**: 是否無視回歸均值機率 (即 設 `r_t` 為 `0`)
- **open_prob_threshold**: 回歸均值機率門檻（論文中的 `r_t`）
- **do_dynamic_sl**: 是否啟用動態停損門檻（論文第 3.4 節）
- **停損門檻設定**:
  - **sl_offset**: 停損門檻設置為開倉門檻 + `sl_offset`
  - **sl_sigma**: 論文第 3.4 節中的 `Q`

## 期望回報門檻設定
- **do_discard_expect_prof_threshold**: 是否開啟期望回報門檻（論文第 4.6 節）
- **expect_prof_threshold**: 期望回報門檻（論文第 4.6 節的 `Z_t`）

## 其他無需更動的參數
- **use_adj_expect_prof**: 無需理會（已棄用）

## 全域參數設定
- **do_constant_output**: 是否使用統一參數，模型只輸出一組母數調整後的參數，包含以下選項:
  - **global_paras["rtop"]**: `rtop` 的分布參數
  - **global_paras["top"]**: `top` 的分布參數
  - **global_paras["close"]**: `close` 的分布參數
  - **global_paras["cormat"]**: Gaussian Copula 相關矩陣參數

## 固定門檻設定
- **do_constant_threshold**: 是否啟用固定門檻
- **constant_open**: 固定開倉門檻
- **constant_SL**: 固定停損門檻

## 其他
- **timer_precision**: 控制回測時進度條的精度(越高越精)

## 設定的優先度
固定門檻 > 全域參數 > NN模型

舉例 : 設定 `do_constant_threshold`為`True` 且 `do_constant_output`為`True` 會設定固定門檻而非設定全域參數

# Input and Output

## Input
- **stock data**: 股價資料(分鐘收盤價(min)或平均價格(average))
  - **data name**: need include date
  - **columns**: stock names
  - **rows**: minutes
  - **cells**: stock price

- **formation table**
  - **data name**: need include date
  - **columns**: 
    - **S1**: stock1 name
    - **S2**: stock1 name
    - **VECM(q)**: 落後期數?
    - **Johansen_intercept**: 截距項
    - **Johansen_slope**: 斜率項
    - **std**: Spread標準差
    - **model**: Johanson cointegration 模型 (1~5)
    - **w1**: stock1 權重
    - **w2**: stock2 權重
  - **row**: pairs

## Output

### record.csv : 逐筆交易檔
- **columns**
  - **Date**: Date, format: YYYYMMDD
  - **S1**: stock1 name
  - **S2**: stock1 name
  - **rtop**, **rtop_sigma**: NN模型預測的`rtop`分布參數
  - **top**, **top_sigma**: NN模型預測的`top`分布參數
  - **close**,**close_sigma**: NN模型預測的`close`分布參數
  - **r12**, **r13**, **r23**: NN模型預測的Gaussian copula相關矩陣參數
  - **Open_Threshold**: 開倉門檻
  - **Stop_Loss_Threshold**: 停損門檻
  - **Stop_Loss_offset**: 停損門檻-開倉門檻
  - **Final_Open_Threshold**: 最終開倉門檻, 可能是-1(代表不開倉) 或是 `Open_Threshold`
  - **Revert_Prob**: NN模型預測的回歸均值機率(論文中的`r`)
  - **Expected_Return**: 期望回報(論文中的`Z`)
  - **Backtest_Profit**: 真實回測收益
  - **stock1_num**, **stock2_num**: stock1 與 stock2 整數化的張數
  - **W1**, **W2**: stock1 與 stock2 的權重
  - **Capital**: 開倉的投入資金
  - **Open_timing**, **Close_timing**: 開倉時間與平倉時間
  - **Revert**: 是否真的回歸均值(論文中的`r_l`)
  - **Norm_Rtop**: 真正的rtop
  - **Norm_Top**: 真正的rtop
  - **Norm_Close**: 真正的rtop
  - **Norm_Tax**: 交易稅率除以標準差
  - **note**: 交易情況, 包括:
    - **Non_Open**: NN模型預測的回歸均值機率低於門檻(論文中的`r`<`r_t`)
    - **Discard_NegExp**: 期望收益沒有高於門檻(論文中的`Z`<`Z_t`)
    - **Below_Tax**: 開倉門檻沒有高於交易稅率(論文中的`T^*_o`<`c'`)
    - **Normal_Close**: 正常平倉(開倉後先回歸均值)
    - **Stop_Loss**: 停損(開倉後先碰到停損門檻)
    - **Exit**: 尾盤強平
    - **Above**: 設置門檻後spread沒碰到開倉門檻
- **row**: pairs

### backtest_performance_summery.csv.csv : 績效檔
- **Date**: 日期
- **profit**: 單日收益
- **cumulative_profit**: 累積收益
- **capital**: 單日投入資金
- **return**: 單日回報(profit/capital)

### eachday_record.csv: 每日績效檔
- **Total open count**: 總開倉次數
- **Win per open**: 賺錢的次數/開倉的次數
- **Lose per open**: 輸錢的次數/開倉的次數
- **Win per record**: 賺錢的次數/總配對數
- **Lose per record**: 輸錢的次數/總配對數
- **Tie per record**: 不開倉的次數/總配對數
- **Non Open per record**: NN模型預測的回歸均值機率低於門檻的次數/總配對數
- **Discard per record**: 期望收益沒有高於門檻的次數/總配對數
- **Below Tax per record**: 開倉門檻沒有高於交易稅率的次數/總配對數
- **Above Top per record**: 設置門檻後spread沒碰到開倉門檻的次數/總配對數
- **Normal Close per open**: 正常平倉的次數/開倉的次數
- **Stop Loss per open**: 停損的次數/開倉的次數
- **Force Close per open**: 尾盤強平的次數/開倉的次數
- **Earn amount**: 賺錢的總收益
- **Loss amount**: 賠錢的總虧損
- **Total P&L**: 總收益
- **Profit per open**: 總收益/開倉的次數
- **True earn amount per win count**: 賺錢的總收益/賺錢的次數
- **True Lose amount per lose count**: 賠錢的總收益/賠錢的次數
- **Sharp ratio(daily)**: 夏普比率(daily base)
- **Sortino ratio(daily)**: 索丁諾比率(daily base)
- **MDD**: 最大回落
- **MDD_percent**: 最大回落(百分比)

### model_output_summery.csv: 模型輸出的統計
應該不用解釋, 只需要注意 Open Threshold 代表**開倉門檻**, Opened Threshold 代表 **有開倉的開倉門檻**


