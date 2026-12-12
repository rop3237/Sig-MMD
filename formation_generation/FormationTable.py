# -*- coding: utf-8 -*-
"""
Created on Sun Apr  7 11:48:11 2024

@author: yu311707004
"""

import pandas as pd
import numpy as np
from statsmodels.tsa.api import VAR
import MyTool as mt
import os 
import matplotlib.pyplot as plt
# import ADF

form_del_min = 16           # 開盤刪除時間
trade_time = 271            # 臺股總開盤時間
final_del_time = 5          # 尾盤刪除時間
totNum = trade_time - form_del_min - final_del_time
max_p = 5                   # VAR model 最大lag期數
inNum = 150                 # Formation Table 估計期

# True：開啟 VAR 白噪音與常態性檢定；Johansen 共整合選模仍保留。
RUN_RESIDUAL_TESTS = True
ALLOWED_VECM_MODELS = (1, 2, 3)
output_root = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "formation_table",
    "BIC_based_model_selection" if RUN_RESIDUAL_TESTS
    else "BIC_based_model_selection_no_residual_tests"
)

# =============================================================================

years = ['2016','2017','2018','2019']
months = ["01","02","03","04","05","06","07","08","09","10","11","12"]
days = ["01","02","03","04","05","06","07","08","09","10",
        "11","12","13","14","15","16","17","18","19","20",
        "21","22","23","24","25","26","27","28","29","30","31"]

#days = ["05"]

# =============================================================================
for year in years:    
    for month in months:
        for day in days:
            try:
                ddd = '{}-{}-{}'.format(year,month,day)
                #讀取股價資料
                #data_path_s = r'/Users/ikechen/Desktop/nycu/project/張歆樺論文歸檔/data/{}/averageprice'.format(year) # 用均價算共整合
                base_data_path = r"C:\Users\USER\Desktop\data 2015\backtest\stock_data\min_data"
                data_path_s = os.path.join(
                    base_data_path,
                    year,
                    "averageprice"
                ) # 用均價算共整合
                raw_data_s = pd.read_csv(
                    os.path.join(
                        data_path_s,
                        f"{year}{month}{day}_averagePrice_min.csv"
                    ),
                    index_col=False
                )         
                columns = list(sorted(raw_data_s.columns)) # 每個column是一支股票並sort
                raw_data_s = raw_data_s.loc[:,columns]
                
                ddd = '{}-{}-{}'.format(year,month,day)
                print(ddd)
                
                # 股價取log去掉開盤尾盤，重置索引
                raw_data = raw_data_s # 如果只有個股要執行這行
                raw_data = raw_data.reset_index(inplace=False)
                raw_data = raw_data.drop(['index'],axis=1)
                # log_price = ADF.adf.drop_stationary(ADF.adf(raw_data)) # stationary vs. nonStationary
                log_price = np.log(raw_data)  # 沒有 ADF test 再開
                
                # daily_num = log_price.shape[0]
                col_name = {i : name for i, name in enumerate(log_price.columns)} # 行列名稱為股號
                maxcompanynu = log_price.shape[1] # 共有幾檔股票可以做配對交易
                ind = mt.Binal_comb(list(range(maxcompanynu))) # 對 0050 做 C(n,2) 的配對，回傳 [[pair1],[pair2],...]
                ind = np.hstack((ind,np.zeros([ind.shape[0], 8]))) # 在每個 pair 後面加上 8 個 0
                # ind.columns = [0:S1, 1:S2, 2:opt_q, 3:Johansen intercept, 4:Johansen slope, 5:std, 6:Model, 7:W1, 8:W2, 9: Del_min]
                cy = np.zeros([totNum,ind.shape[0]]) # cy 為 Natural Log 共整合序列，以 Capital Weight 構成
                cy_mean = np.zeros([totNum,ind.shape[0]]) # cy_mean 為共整合序列均值，以 Capital Weight 構成
            except:
                continue
            
            for mi in range(ind.shape[0]):
                rawS = log_price.iloc[form_del_min:form_del_min+inNum,[int(ind[mi,0]),int(ind[mi,1])]] # n 分鐘
                # totNum = trade_time - form_del_min
                # rawS2 = log_price.iloc[form_del_min:form_del_min+totNum,[int(ind[mi,0]),int(ind[mi,1])]]
                rawS = np.array(rawS)
                # rawS2 = np.array(rawS2)
                
                cy = np.zeros([totNum,ind.shape[0]]) # cy 為 Natural Log 共整合序列，以 Capital Weight 構成
                cy_mean = np.zeros([totNum,ind.shape[0]]) # cy_mean 為共整合序列均值，以 Capital Weight 構成
            
                    
                try:
                    opt_p = mt.order_select(rawS, max_p) # 配適 VAR(P) 模型 ，並利用 BIC 選擇落後期數
                    
                    if opt_p <1:
                        continue
                    
                    # 由開關決定是否以 VAR 殘差檢定篩選配對。
                    if RUN_RESIDUAL_TESTS:
                        var_result = VAR(rawS).fit(opt_p)
                        # 白噪音檢定的 lag 必須大於 VAR 的 lag。
                        whiteness_pvalue = var_result.test_whiteness(
                            nlags=max(5, opt_p + 1)
                        ).pvalue
                        normality_pvalue = var_result.test_normality().pvalue
                        if (not np.isfinite([whiteness_pvalue, normality_pvalue]).all()
                                or min(whiteness_pvalue, normality_pvalue) < 0.05):
                            continue
                    
                    opt_model = mt.JCI_AutoSelection(rawS, opt_p-1)  # bic based model selection
                    # Preserve the original 1-5 BIC selection, then exclude trend models.
                    # Do not replace a selected Model 4/5 with a second-best Model 1-3.
                    if opt_model not in ALLOWED_VECM_MODELS:
                        continue
                    F_a, F_b, F_ct, F_ut, F_gam, ct, omega_hat = mt.JCItestpara_spilCt(rawS,opt_model,opt_p-1)
                    # 把 array.shape(2,1) 的數字放進 shape(2,) 的 Series 
                    # 取出共整合係數
                    Beta =  pd.DataFrame(F_b).stack()
                    # 將共整合係數標準化，此為資金權重 Capital Weight
                    CapitW =  Beta / np.sum( np.absolute(Beta) )
                    pair_w1 = float(CapitW[0,0])
                    pair_w2 = float(CapitW[1,0])
                    # 計算Spread的時間趨勢均值與標準差
                    # Johansen_intcept, Johansen_slope = mt.Johansen_mean(F_a,F_b,F_gam,F_ct,opt_p-1)
                    Johansen_intcept, Johansen_slope = mt.new_mean_by_teacher_kao(F_a,F_b,F_ut,F_gam,F_ct,opt_p-1)
                    Johansen_var_correct = mt.Johansen_std_correct(F_a,F_b,F_ut, F_gam,opt_p-1)
                    variance_value = np.asarray(Johansen_var_correct).item()
                    if not np.isfinite(variance_value) or variance_value <= 0:
                        continue
                    Johansen_std = np.sqrt(variance_value)
                    estimated_values = np.array([
                        opt_p-1,
                        np.asarray(Johansen_intcept).item(),
                        np.asarray(Johansen_slope).item(),
                        Johansen_std,
                        opt_model,
                        pair_w1,
                        pair_w2,
                        form_del_min
                    ], dtype=float)
                    if not np.isfinite(estimated_values).all():
                        continue
                    # 全部參數有效才保留，避免估計失敗的配對留下部分填入的資料。
                    ind[mi,2:10] = estimated_values
                    
                except:
                    continue
                
            # 排除沒有共整合關係的配對
            deletetList = np.where(~np.isin(ind[:,6], ALLOWED_VECM_MODELS))
            ind_select = np.delete(ind, deletetList, axis=0)
            
            
            # 把股價代碼替換回來
            ind_select = ind_select.astype(str)
            for si in range(ind_select.shape[0]):
                ind_select[si,0] = col_name[(ind_select[si,0]).astype(float)]
                ind_select[si,1] = col_name[(ind_select[si,1]).astype(float)]
                
            # 把每日交易結果存成一個csv
            ind_select = pd.DataFrame(ind_select)
            ind_select.columns = ['S1','S2','VECM(q)',
                                  'Johansen_intercept','Johansen_slope','Johansen_std',
                                  'VECM_Model_Type','w1','w2','Del_min']
            
            date = ''.join( [ year , month , day]  )
            
            #if ind_select.shape[0]!=0:
            #    save_path = r"C:/Users/USER/Desktop/data 2015/backtest/formation_table/BIC_based_model_selection/2015"#'/Users/ikechen/Desktop/project/Bartlett-Corrected Trace Test/formation table 150min pvalue95'
            #    ind_select.to_csv( ''.join([ save_path ,"/", date,"_150min_nonStationary_lag5_pvalue95.csv"]))

            # Write headers even with zero eligible rows, replacing stale Model 4/5 output.

            save_path = os.path.join(
                output_root,
                year
            )

            # 如果該年份資料夾不存在，自動建立
            os.makedirs(save_path, exist_ok=True)

            ind_select.to_csv(
                os.path.join(
                    save_path,
                    f"{date}_150min_nonStationary_lag5_pvalue95"
                    f"{'' if RUN_RESIDUAL_TESTS else '_notest'}.csv"
                ),
                index=False
            )
