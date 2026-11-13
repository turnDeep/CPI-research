# 米国CPI予測リサーチ

米国CPI（総合と、食料・エネルギーを除くコアの2つ）の前月比%を、対象月の月末時点で得られる情報だけから予測する自己改善ループの記録です。自動生成され、実験が終わるたびに更新されます（五月雨式）。

- 予測時点: 対象月の月末（BLS発表前）。月次指標は参照月が対象月-1以前のもの、日次・週次指標は対象月末までの月平均を使用
- 入力: **CPI自体の直前月までの値を使う**（総合・コアの前月比ラグ: 1・2か月前と3・6・12か月平均が主力の特徴量）。対象月そのもののCPIは使わない（予測時点では未公表）。あわせて月末までに得られる他の指標（ガソリン・Brentなどのエネルギー価格、PPI、労働、期待インフレなど）を使い、コア向けにはManheim中古車卸売指数を追加する実験もある
- モデル: 直接型（対象系列をそのまま回帰）とボトムアップ型（食料・エネルギー・コア財・コアサービスの4セルを各セルのラグとドライバーで個別に予測し、実効ウエイトで集約）の両系統を検証している
- 設計変更: 当初はCPIラグを使わない設計で開始し、2026-11-12に解禁した。それ以前の実験（ラグなし）もランキングに混在する
- 選定: DEV（2008-01〜2019-12のバックテスト）だけで、対象ごとにモデルとパラメータを選ぶ
- 評価: OOS（2020-01〜最新）を選定後に一度だけ評価。RMSEの単位は%ポイント
- 候補条件: DEV・OOSの**両方**でナイーブ予測（前月の前月比をそのまま予測、同一月集合）を上回ること
- 副指標: ランキング表には追従の副指標（onset RMSE・追従率・分散比）も併記する。RMSEは平均へ圧縮した予測を優遇するため、変動開始月と大変動月の成績を分けて見る。副指標は表示専用で、候補判定には使わない
- 留保: 現在ビンテージのデータ（季節調整の改定を含む）。発表ラグは一律ルールで近似。OOSはコロナ・インフレ高騰期を含む
- グラフの破線はクリーブランド連銀の Inflation Nowcasting（発表直前値）。当botの予測時点（対象月の月末）より後、発表直前までの情報を使うため、時点の条件はbotより有利な点に注意
- 取得データと出典の一覧: [data/README.md](data/README.md)

## 🏆 総合CPI ランキング Top 10（OOS RMSEが小さい順・候補条件を満たしたものだけ）

| 順位 | 実験 | 手法 | DEV RMSE | OOS RMSE | OOS MAE | onset RMSE | 追従率 | 分散比 | OOS n | OOS参照 |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | EXP-0216 | bottomup_mh_np_ga_lag_gas | 0.1573 | 0.1513 | 0.1171 | 0.216 | 0.81 | 0.85 | 78 | 216回目 |
| 2 | EXP-0222 | bottomup_mh_np_ga_sa_lag_gas | 0.1573 | 0.1513 | 0.1171 | 0.216 | 0.81 | 0.85 | 78 | 224回目 |
| 3 | EXP-0260 | ens_direct_bu_split2_w | 0.1576 | 0.1529 | 0.1177 | 0.218 | 0.82 | 0.87 | 78 | 267回目 |
| 4 | EXP-0244 | bottomup_mh_split2_np_lag_gas_hl36 | 0.1568 | 0.1539 | 0.1179 | 0.210 | 0.85 | 0.84 | 78 | 250回目 |
| 5 | EXP-0255 | bottomup_mh_split2_np_lag_gas_hl36 | 0.1572 | 0.1539 | 0.1178 | 0.210 | 0.85 | 0.84 | 78 | 262回目 |
| 6 | EXP-0240 | bottomup_mh_split_np_lag_gas | 0.1569 | 0.1544 | 0.1193 | 0.216 | 0.76 | 0.81 | 78 | 245回目 |
| 7 | EXP-0253 | bottomup_mh_split_np_lag_gas | 0.1573 | 0.1544 | 0.1193 | 0.216 | 0.76 | 0.81 | 78 | 260回目 |
| 8 | EXP-0254 | bottomup_mh_split2_np_lag_gas | 0.1575 | 0.1547 | 0.1191 | 0.215 | 0.77 | 0.82 | 78 | 261回目 |
| 9 | EXP-0242 | bottomup_mh_split2_np_lag_gas | 0.1571 | 0.1547 | 0.1191 | 0.215 | 0.77 | 0.82 | 78 | 248回目 |
| 10 | EXP-0251 | ens_direct_bu_split2_hl36 | 0.1578 | 0.1549 | 0.1196 | 0.227 | 0.87 | 0.91 | 78 | 258回目 |

副指標（OOS・併記のみで候補判定には使わない）: onset RMSE は |実績−前月値|≥0.3 の変動開始月（17か月）だけのRMSE（ナイーブ 0.616）。追従率は |実績|≥0.5 の月（19か月）での振幅の追随（1.00=完全追随、ナイーブ 0.55）。分散比は予測のばらつき÷実績のばらつき（1未満は圧縮）。「—」は公表RMSEを再現できなかった実験（旧パネル等）。

### 総合CPI ランキングTop5の予測と実績（OOS）

![総合CPI Top5 予測 vs 実績](graphs/top5_headline.png)

### 総合CPI ランキング対象外

- EXP-0004 ridge_real: OOSでナイーブ以下（DEV 0.1970 / OOS 0.3435）
- EXP-0013 ridge_slow: OOSでナイーブ以下（DEV 0.1857 / OOS 0.6134）
- EXP-0014 ridge_noenergy: OOSでナイーブ以下（DEV 0.1607 / OOS 0.4195）
- EXP-0017 gbm_slow: OOSでナイーブ以下（DEV 0.2167 / OOS 0.3318）
- EXP-0018 rf_noenergy: OOSでナイーブ以下（DEV 0.1526 / OOS 0.3393）
- EXP-0024 pca_ridge_noenergy: OOSでナイーブ以下（DEV 0.1634 / OOS 0.3384）
- EXP-0040 ridge_lag_comp: DEVでナイーブ以下（DEV 0.2958 / OOS 0.3085）
- EXP-0050 gbm_lag_comp: DEVでナイーブ以下（DEV 0.3085 / OOS 0.3118）
- EXP-0053 ridge_all_lag_comp: OOSでナイーブ以下（DEV 0.1339 / OOS 0.3382）
- EXP-0065 ridge_lag_comp_ew60: DEVでナイーブ以下（DEV 0.2972 / OOS 0.3196）
- EXP-0066 enet_lag_comp_ew36: DEVでナイーブ以下（DEV 0.2929 / OOS 0.2941）
- EXP-0067 ridge_lag_comp_ew36: DEV・OOSともナイーブ以下（DEV 0.2986 / OOS 0.3245）
- EXP-0072 gbm_lag_comp_ew60: DEVでナイーブ以下（DEV 0.3232 / OOS 0.2938）
- EXP-0073 gbm_lag_comp_ew36: DEVでナイーブ以下（DEV 0.3299 / OOS 0.3046）
- EXP-0075 rf_lag_comp_ew60: DEVでナイーブ以下（DEV 0.3005 / OOS 0.3125）
- EXP-0076 lasso_lag_comp_ew36: DEVでナイーブ以下（DEV 0.2922 / OOS 0.2962）
- EXP-0077 rf_lag_comp_ew36: DEVでナイーブ以下（DEV 0.3044 / OOS 0.3130）
- EXP-0101 enet_lag_comp_ew24: DEVでナイーブ以下（DEV 0.3006 / OOS 0.2982）
- EXP-0102 ridge_lag_comp_ew24: DEV・OOSともナイーブ以下（DEV 0.3003 / OOS 0.3275）
- EXP-0103 gbm_lag_comp_ew24: DEVでナイーブ以下（DEV 0.3350 / OOS 0.3077）
- EXP-0104 lasso_lag_comp_ew24: DEVでナイーブ以下（DEV 0.2990 / OOS 0.2982）
- EXP-0105 rf_lag_comp_ew24: DEV・OOSともナイーブ以下（DEV 0.3078 / OOS 0.3264）
- EXP-0121 enet_lag_comp_ew12: DEVでナイーブ以下（DEV 0.3398 / OOS 0.3156）
- EXP-0122 ridge_lag_comp_ew12: DEV・OOSともナイーブ以下（DEV 0.3057 / OOS 0.3324）
- EXP-0123 gbm_lag_comp_ew12: DEV・OOSともナイーブ以下（DEV 0.3607 / OOS 0.3420）
- EXP-0124 lasso_lag_comp_ew12: DEV・OOSともナイーブ以下（DEV 0.3119 / OOS 0.3204）
- EXP-0125 rf_lag_comp_ew12: DEV・OOSともナイーブ以下（DEV 0.3177 / OOS 0.3294）
- EXP-0138 gbm_lag_gas_ew6: OOSでナイーブ以下（DEV 0.2747 / OOS 0.3452）
- EXP-0141 enet_lag_comp_ew6: DEV・OOSともナイーブ以下（DEV 0.4106 / OOS 0.3298）
- EXP-0142 ridge_lag_comp_ew6: DEV・OOSともナイーブ以下（DEV 0.3196 / OOS 0.3428）
- EXP-0143 gbm_lag_comp_ew6: DEV・OOSともナイーブ以下（DEV 0.3679 / OOS 0.3660）
- EXP-0144 lasso_lag_comp_ew6: DEV・OOSともナイーブ以下（DEV 0.3205 / OOS 0.3210）
- EXP-0145 rf_lag_comp_ew6: DEV・OOSともナイーブ以下（DEV 0.3163 / OOS 0.3353）
- EXP-0153 gbm_all_lag_comp_ew6: DEVでナイーブ以下（DEV 0.2274 / OOS 0.2903）
- EXP-0160 rf_lag_gas_ew3: DEVでナイーブ以下（DEV 0.3177 / OOS 0.3082）
- EXP-0161 enet_lag_comp_ew3: DEV・OOSともナイーブ以下（DEV 0.3886 / OOS 0.3667）
- EXP-0162 ridge_lag_comp_ew3: DEV・OOSともナイーブ以下（DEV 0.3395 / OOS 0.3802）
- EXP-0163 gbm_lag_comp_ew3: DEV・OOSともナイーブ以下（DEV 0.3834 / OOS 0.3406）
- EXP-0164 lasso_lag_comp_ew3: DEV・OOSともナイーブ以下（DEV 0.3288 / OOS 0.3379）
- EXP-0165 rf_lag_comp_ew3: DEV・OOSともナイーブ以下（DEV 0.3586 / OOS 0.3320）
- EXP-0166 enet_all_lag_ew3: OOSでナイーブ以下（DEV 0.1698 / OOS 0.3239）
- EXP-0169 lasso_all_lag_ew3: OOSでナイーブ以下（DEV 0.1686 / OOS 0.3230）
- EXP-0170 rf_all_lag_ew3: OOSでナイーブ以下（DEV 0.1828 / OOS 0.3225）
- EXP-0171 enet_all_lag_comp_ew3: OOSでナイーブ以下（DEV 0.1612 / OOS 0.3695）
- EXP-0176 locallevel_lag_gas: DEV・OOSともナイーブ以下（DEV 0.3120 / OOS 0.3331）
- EXP-0178 ens_avg_lag_gas: DEVでナイーブ以下（DEV 0.3050 / OOS 0.2420）
- EXP-0202 bottomup_persist_lag_gas: DEVでナイーブ以下（DEV 0.3013 / OOS 0.3160）

## 🏆 コアCPI（食料・エネルギーを除く） ランキング Top 10（OOS RMSEが小さい順・候補条件を満たしたものだけ）

| 順位 | 実験 | 手法 | DEV RMSE | OOS RMSE | OOS MAE | onset RMSE | 追従率 | 分散比 | OOS n | OOS参照 |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | EXP-0267 | enet_lag_gas_mh_ew96_m | 0.0677 | 0.1501 | 0.1067 | 0.347 | 0.49 | 0.67 | 78 | 265回目 |
| 2 | EXP-0266 | enet_lag_gas_mh_ew72_m | 0.0674 | 0.1503 | 0.1066 | 0.345 | 0.49 | 0.68 | 78 | 264回目 |
| 3 | EXP-0239 | enet_lag_gas_mh_ew60_m | 0.0671 | 0.1504 | 0.1068 | 0.341 | 0.51 | 0.70 | 78 | 236回目 |
| 4 | EXP-0268 | enet_lag_gas_mh_ew120_m | 0.0679 | 0.1505 | 0.1072 | 0.351 | 0.48 | 0.65 | 78 | 266回目 |
| 5 | EXP-0258 | enet_lag_gas_mh_gate_rev_m | 0.0673 | 0.1510 | 0.1077 | 0.339 | 0.51 | 0.69 | 78 | 256回目 |
| 6 | EXP-0264 | enet_lag_gas_mh_ew48_m | 0.0670 | 0.1512 | 0.1074 | 0.337 | 0.53 | 0.72 | 78 | 262回目 |
| 7 | EXP-0259 | enet_lag_gas_mh_dist_m | 0.0684 | 0.1517 | 0.1096 | 0.340 | 0.51 | 0.71 | 78 | 257回目 |
| 8 | EXP-0257 | enet_lag_gas_mh_gate_m | 0.0668 | 0.1522 | 0.1079 | 0.326 | 0.61 | 0.79 | 78 | 255回目 |
| 9 | EXP-0238 | enet_lag_gas_mh_delta_m | 0.0671 | 0.1533 | 0.1093 | 0.349 | 0.43 | 0.69 | 78 | 235回目 |
| 10 | EXP-0265 | enet_lag_gas_mh_ew36_m | 0.0672 | 0.1535 | 0.1091 | 0.335 | 0.56 | 0.76 | 78 | 263回目 |

副指標（OOS・併記のみで候補判定には使わない）: onset RMSE は |実績−前月値|≥0.3 の変動開始月（8か月）だけのRMSE（ナイーブ 0.418）。追従率は |実績|≥0.5 の月（13か月）での振幅の追随（1.00=完全追随、ナイーブ 0.62）。分散比は予測のばらつき÷実績のばらつき（1未満は圧縮）。「—」は公表RMSEを再現できなかった実験（旧パネル等）。

### コアCPI（食料・エネルギーを除く） ランキングTop5の予測と実績（OOS）

![コアCPI（食料・エネルギーを除く） Top5 予測 vs 実績](graphs/top5_core.png)

### コアCPI（食料・エネルギーを除く） ランキング対象外

- EXP-0001 ridge_all: OOSでナイーブ以下（DEV 0.0596 / OOS 0.2201）
- EXP-0002 ridge_goods: OOSでナイーブ以下（DEV 0.0740 / OOS 0.2354）
- EXP-0003 ridge_market: OOSでナイーブ以下（DEV 0.0604 / OOS 0.2255）
- EXP-0004 ridge_real: OOSでナイーブ以下（DEV 0.0596 / OOS 0.2301）
- EXP-0005 lasso_all: OOSでナイーブ以下（DEV 0.0596 / OOS 0.2202）
- EXP-0006 enet_all: OOSでナイーブ以下（DEV 0.0595 / OOS 0.2177）
- EXP-0007 rf_all: OOSでナイーブ以下（DEV 0.0605 / OOS 0.2304）
- EXP-0008 gbm_all: OOSでナイーブ以下（DEV 0.0648 / OOS 0.2151）
- EXP-0009 pca_ridge_all: OOSでナイーブ以下（DEV 0.0609 / OOS 0.2215）
- EXP-0010 ridge_ppi: OOSでナイーブ以下（DEV 0.0758 / OOS 0.2331）
- EXP-0011 ridge_energy: OOSでナイーブ以下（DEV 0.0734 / OOS 0.2362）
- EXP-0012 ridge_expectations: OOSでナイーブ以下（DEV 0.0703 / OOS 0.2287）
- EXP-0013 ridge_slow: OOSでナイーブ以下（DEV 0.0596 / OOS 0.2251）
- EXP-0014 ridge_noenergy: OOSでナイーブ以下（DEV 0.0597 / OOS 0.2202）
- EXP-0015 enet_noenergy: OOSでナイーブ以下（DEV 0.0594 / OOS 0.2147）
- EXP-0016 gbm_goods: DEV・OOSともナイーブ以下（DEV 0.0832 / OOS 0.2294）
- EXP-0017 gbm_slow: OOSでナイーブ以下（DEV 0.0632 / OOS 0.2162）
- EXP-0018 rf_noenergy: OOSでナイーブ以下（DEV 0.0605 / OOS 0.2306）
- EXP-0019 enet_slow: OOSでナイーブ以下（DEV 0.0610 / OOS 0.2177）
- EXP-0020 rf_goods: OOSでナイーブ以下（DEV 0.0746 / OOS 0.2380）
- EXP-0021 gbm_noenergy: OOSでナイーブ以下（DEV 0.0645 / OOS 0.2155）
- EXP-0022 lasso_slow: OOSでナイーブ以下（DEV 0.0606 / OOS 0.2178）
- EXP-0023 gbm_market: OOSでナイーブ以下（DEV 0.0709 / OOS 0.2301）
- EXP-0024 pca_ridge_noenergy: OOSでナイーブ以下（DEV 0.0606 / OOS 0.2255）
- EXP-0025 lasso_noenergy: OOSでナイーブ以下（DEV 0.0595 / OOS 0.2168）
- EXP-0026 rf_market: OOSでナイーブ以下（DEV 0.0614 / OOS 0.2244）
- EXP-0027 enet_goods: OOSでナイーブ以下（DEV 0.0730 / OOS 0.2391）
- EXP-0028 enet_all_lag: OOSでナイーブ以下（DEV 0.0578 / OOS 0.1909）
- EXP-0029 ridge_all_lag: OOSでナイーブ以下（DEV 0.0586 / OOS 0.1993）
- EXP-0030 ridge_lag: OOSでナイーブ以下（DEV 0.0706 / OOS 0.1910）
- EXP-0031 gbm_all_lag: OOSでナイーブ以下（DEV 0.0614 / OOS 0.2152）
- EXP-0032 lasso_all_lag: OOSでナイーブ以下（DEV 0.0580 / OOS 0.1927）
- EXP-0033 rf_all_lag: OOSでナイーブ以下（DEV 0.0602 / OOS 0.2209）
- EXP-0034 enet_lag: OOSでナイーブ以下（DEV 0.0707 / OOS 0.1911）
- EXP-0035 enet_lag_gas: OOSでナイーブ以下（DEV 0.0721 / OOS 0.1769）
- EXP-0036 enet_lag_comp: OOSでナイーブ以下（DEV 0.0710 / OOS 0.1872）
- EXP-0037 enet_all_lag_comp: OOSでナイーブ以下（DEV 0.0585 / OOS 0.1910）
- EXP-0038 ridge_lag_gas: OOSでナイーブ以下（DEV 0.0716 / OOS 0.1779）
- EXP-0039 gbm_lag_gas: OOSでナイーブ以下（DEV 0.0756 / OOS 0.1952）
- EXP-0040 ridge_lag_comp: OOSでナイーブ以下（DEV 0.0704 / OOS 0.1953）
- EXP-0041 enet_lag: OOSでナイーブ以下（DEV 0.0720 / OOS 0.1845）
- EXP-0042 enet_lag_gasreg: OOSでナイーブ以下（DEV 0.0720 / OOS 0.1844）
- EXP-0043 enet_lag_brent: OOSでナイーブ以下（DEV 0.0720 / OOS 0.1836）
- EXP-0045 ridge_lag_gasreg: OOSでナイーブ以下（DEV 0.0724 / OOS 0.1819）
- EXP-0046 gbm_lag_gasreg: OOSでナイーブ以下（DEV 0.0789 / OOS 0.1948）
- EXP-0047 ridge_lag_brent: OOSでナイーブ以下（DEV 0.0715 / OOS 0.1800）
- EXP-0048 gbm_lag_brent: OOSでナイーブ以下（DEV 0.0768 / OOS 0.1934）
- EXP-0049 lasso_lag_gasreg: OOSでナイーブ以下（DEV 0.0724 / OOS 0.1896）
- EXP-0050 gbm_lag_comp: DEV・OOSともナイーブ以下（DEV 0.0819 / OOS 0.2017）
- EXP-0052 rf_lag_gas: OOSでナイーブ以下（DEV 0.0725 / OOS 0.2114）
- EXP-0053 ridge_all_lag_comp: OOSでナイーブ以下（DEV 0.0590 / OOS 0.1970）
- EXP-0054 enet_lag_gas_roll120: OOSでナイーブ以下（DEV 0.0697 / OOS 0.1800）
- EXP-0055 enet_lag_gas_roll60: OOSでナイーブ以下（DEV 0.0732 / OOS 0.1979）
- EXP-0058 enet_all_lag_ew60: OOSでナイーブ以下（DEV 0.0588 / OOS 0.1926）
- EXP-0059 enet_lag_comp_ew60: OOSでナイーブ以下（DEV 0.0708 / OOS 0.1851）
- EXP-0061 enet_all_lag_ew36: OOSでナイーブ以下（DEV 0.0595 / OOS 0.2042）
- EXP-0062 gbm_lag_gas_ew60: OOSでナイーブ以下（DEV 0.0751 / OOS 0.1993）
- EXP-0064 gbm_lag_gas_ew36: OOSでナイーブ以下（DEV 0.0768 / OOS 0.2117）
- EXP-0065 ridge_lag_comp_ew60: OOSでナイーブ以下（DEV 0.0702 / OOS 0.1876）
- EXP-0066 enet_lag_comp_ew36: OOSでナイーブ以下（DEV 0.0697 / OOS 0.1920）
- EXP-0067 ridge_lag_comp_ew36: OOSでナイーブ以下（DEV 0.0700 / OOS 0.1920）
- EXP-0069 rf_lag_gas_ew60: OOSでナイーブ以下（DEV 0.0721 / OOS 0.2122）
- EXP-0071 rf_lag_gas_ew36: OOSでナイーブ以下（DEV 0.0724 / OOS 0.2153）
- EXP-0072 gbm_lag_comp_ew60: OOSでナイーブ以下（DEV 0.0754 / OOS 0.1996）
- EXP-0073 gbm_lag_comp_ew36: OOSでナイーブ以下（DEV 0.0756 / OOS 0.2112）
- EXP-0074 lasso_lag_comp_ew60: OOSでナイーブ以下（DEV 0.0710 / OOS 0.1860）
- EXP-0075 rf_lag_comp_ew60: OOSでナイーブ以下（DEV 0.0712 / OOS 0.2129）
- EXP-0076 lasso_lag_comp_ew36: OOSでナイーブ以下（DEV 0.0703 / OOS 0.1947）
- EXP-0077 rf_lag_comp_ew36: OOSでナイーブ以下（DEV 0.0711 / OOS 0.2156）
- EXP-0078 ridge_all_lag_ew60: OOSでナイーブ以下（DEV 0.0591 / OOS 0.2094）
- EXP-0079 ridge_all_lag_ew36: OOSでナイーブ以下（DEV 0.0595 / OOS 0.2119）
- EXP-0080 gbm_all_lag_ew60: OOSでナイーブ以下（DEV 0.0615 / OOS 0.2194）
- EXP-0081 lasso_all_lag_ew60: OOSでナイーブ以下（DEV 0.0590 / OOS 0.1922）
- EXP-0082 gbm_all_lag_ew36: OOSでナイーブ以下（DEV 0.0643 / OOS 0.2169）
- EXP-0083 lasso_all_lag_ew36: OOSでナイーブ以下（DEV 0.0595 / OOS 0.2006）
- EXP-0084 rf_all_lag_ew60: OOSでナイーブ以下（DEV 0.0606 / OOS 0.2118）
- EXP-0085 rf_all_lag_ew36: OOSでナイーブ以下（DEV 0.0609 / OOS 0.2296）
- EXP-0086 enet_all_lag_comp_ew60: OOSでナイーブ以下（DEV 0.0591 / OOS 0.1935）
- EXP-0087 ridge_all_lag_comp_ew60: OOSでナイーブ以下（DEV 0.0599 / OOS 0.2087）
- EXP-0088 gbm_all_lag_comp_ew60: OOSでナイーブ以下（DEV 0.0635 / OOS 0.2127）
- EXP-0089 lasso_all_lag_comp_ew60: OOSでナイーブ以下（DEV 0.0588 / OOS 0.1934）
- EXP-0090 rf_all_lag_comp_ew60: OOSでナイーブ以下（DEV 0.0603 / OOS 0.2101）
- EXP-0091 gbm_all_lag_comp_ew36: OOSでナイーブ以下（DEV 0.0644 / OOS 0.2090）
- EXP-0092 lasso_all_lag_comp_ew36: OOSでナイーブ以下（DEV 0.0597 / OOS 0.1989）
- EXP-0093 rf_all_lag_comp_ew36: OOSでナイーブ以下（DEV 0.0609 / OOS 0.2279）
- EXP-0094 enet_all_lag_comp_ew36: OOSでナイーブ以下（DEV 0.0600 / OOS 0.2019）
- EXP-0095 ridge_all_lag_comp_ew36: OOSでナイーブ以下（DEV 0.0601 / OOS 0.2080）
- EXP-0096 ridge_lag_gas_ew24: OOSでナイーブ以下（DEV 0.0720 / OOS 0.1908）
- EXP-0098 gbm_lag_gas_ew24: OOSでナイーブ以下（DEV 0.0774 / OOS 0.2280）
- EXP-0100 rf_lag_gas_ew24: OOSでナイーブ以下（DEV 0.0725 / OOS 0.2130）
- EXP-0101 enet_lag_comp_ew24: OOSでナイーブ以下（DEV 0.0711 / OOS 0.1922）
- EXP-0102 ridge_lag_comp_ew24: OOSでナイーブ以下（DEV 0.0705 / OOS 0.1949）
- EXP-0103 gbm_lag_comp_ew24: OOSでナイーブ以下（DEV 0.0745 / OOS 0.2162）
- EXP-0104 lasso_lag_comp_ew24: OOSでナイーブ以下（DEV 0.0712 / OOS 0.1926）
- EXP-0105 rf_lag_comp_ew24: OOSでナイーブ以下（DEV 0.0706 / OOS 0.2120）
- EXP-0106 enet_all_lag_ew24: OOSでナイーブ以下（DEV 0.0601 / OOS 0.2038）
- EXP-0107 ridge_all_lag_ew24: OOSでナイーブ以下（DEV 0.0600 / OOS 0.2108）
- EXP-0108 gbm_all_lag_ew24: OOSでナイーブ以下（DEV 0.0649 / OOS 0.2240）
- EXP-0109 lasso_all_lag_ew24: OOSでナイーブ以下（DEV 0.0599 / OOS 0.2090）
- EXP-0110 rf_all_lag_ew24: OOSでナイーブ以下（DEV 0.0609 / OOS 0.2325）
- EXP-0111 enet_all_lag_comp_ew24: OOSでナイーブ以下（DEV 0.0607 / OOS 0.2018）
- EXP-0112 ridge_all_lag_comp_ew24: OOSでナイーブ以下（DEV 0.0605 / OOS 0.2069）
- EXP-0113 gbm_all_lag_comp_ew24: OOSでナイーブ以下（DEV 0.0645 / OOS 0.2209）
- EXP-0114 lasso_all_lag_comp_ew24: OOSでナイーブ以下（DEV 0.0608 / OOS 0.2060）
- EXP-0115 rf_all_lag_comp_ew24: OOSでナイーブ以下（DEV 0.0612 / OOS 0.2314）
- EXP-0116 ridge_lag_gas_ew12: OOSでナイーブ以下（DEV 0.0735 / OOS 0.1948）
- EXP-0117 enet_lag_gas_ew12: OOSでナイーブ以下（DEV 0.0752 / OOS 0.1918）
- EXP-0118 gbm_lag_gas_ew12: DEV・OOSともナイーブ以下（DEV 0.0813 / OOS 0.2588）
- EXP-0119 lasso_lag_gas_ew12: OOSでナイーブ以下（DEV 0.0742 / OOS 0.1997）
- EXP-0120 rf_lag_gas_ew12: OOSでナイーブ以下（DEV 0.0721 / OOS 0.2130）
- EXP-0121 enet_lag_comp_ew12: OOSでナイーブ以下（DEV 0.0744 / OOS 0.1958）
- EXP-0122 ridge_lag_comp_ew12: OOSでナイーブ以下（DEV 0.0724 / OOS 0.1981）
- EXP-0123 gbm_lag_comp_ew12: DEV・OOSともナイーブ以下（DEV 0.0816 / OOS 0.2280）
- EXP-0124 lasso_lag_comp_ew12: OOSでナイーブ以下（DEV 0.0736 / OOS 0.1966）
- EXP-0125 rf_lag_comp_ew12: OOSでナイーブ以下（DEV 0.0713 / OOS 0.2028）
- EXP-0126 enet_all_lag_ew12: OOSでナイーブ以下（DEV 0.0610 / OOS 0.2110）
- EXP-0127 ridge_all_lag_ew12: OOSでナイーブ以下（DEV 0.0612 / OOS 0.2061）
- EXP-0128 gbm_all_lag_ew12: OOSでナイーブ以下（DEV 0.0677 / OOS 0.2400）
- EXP-0129 lasso_all_lag_ew12: OOSでナイーブ以下（DEV 0.0622 / OOS 0.2023）
- EXP-0130 rf_all_lag_ew12: OOSでナイーブ以下（DEV 0.0620 / OOS 0.2224）
- EXP-0131 enet_all_lag_comp_ew12: OOSでナイーブ以下（DEV 0.0616 / OOS 0.1993）
- EXP-0132 ridge_all_lag_comp_ew12: OOSでナイーブ以下（DEV 0.0613 / OOS 0.2043）
- EXP-0133 gbm_all_lag_comp_ew12: OOSでナイーブ以下（DEV 0.0675 / OOS 0.2341）
- EXP-0134 lasso_all_lag_comp_ew12: OOSでナイーブ以下（DEV 0.0622 / OOS 0.1986）
- EXP-0135 rf_all_lag_comp_ew12: OOSでナイーブ以下（DEV 0.0624 / OOS 0.2175）
- EXP-0136 ridge_lag_gas_ew6: OOSでナイーブ以下（DEV 0.0756 / OOS 0.2096）
- EXP-0137 enet_lag_gas_ew6: OOSでナイーブ以下（DEV 0.0788 / OOS 0.2005）
- EXP-0138 gbm_lag_gas_ew6: DEV・OOSともナイーブ以下（DEV 0.0870 / OOS 0.2462）
- EXP-0139 lasso_lag_gas_ew6: OOSでナイーブ以下（DEV 0.0758 / OOS 0.2037）
- EXP-0140 rf_lag_gas_ew6: OOSでナイーブ以下（DEV 0.0753 / OOS 0.2098）
- EXP-0141 enet_lag_comp_ew6: OOSでナイーブ以下（DEV 0.0781 / OOS 0.2087）
- EXP-0142 ridge_lag_comp_ew6: OOSでナイーブ以下（DEV 0.0756 / OOS 0.2094）
- EXP-0143 gbm_lag_comp_ew6: DEV・OOSともナイーブ以下（DEV 0.0846 / OOS 0.2035）
- EXP-0144 lasso_lag_comp_ew6: OOSでナイーブ以下（DEV 0.0758 / OOS 0.1951）
- EXP-0145 rf_lag_comp_ew6: OOSでナイーブ以下（DEV 0.0753 / OOS 0.2110）
- EXP-0146 enet_all_lag_ew6: OOSでナイーブ以下（DEV 0.0627 / OOS 0.2182）
- EXP-0147 ridge_all_lag_ew6: OOSでナイーブ以下（DEV 0.0626 / OOS 0.2068）
- EXP-0148 gbm_all_lag_ew6: OOSでナイーブ以下（DEV 0.0711 / OOS 0.2421）
- EXP-0149 lasso_all_lag_ew6: OOSでナイーブ以下（DEV 0.0638 / OOS 0.2140）
- EXP-0150 rf_all_lag_ew6: OOSでナイーブ以下（DEV 0.0640 / OOS 0.2145）
- EXP-0151 enet_all_lag_comp_ew6: OOSでナイーブ以下（DEV 0.0630 / OOS 0.2085）
- EXP-0152 ridge_all_lag_comp_ew6: OOSでナイーブ以下（DEV 0.0625 / OOS 0.2068）
- EXP-0153 gbm_all_lag_comp_ew6: OOSでナイーブ以下（DEV 0.0689 / OOS 0.2429）
- EXP-0154 lasso_all_lag_comp_ew6: OOSでナイーブ以下（DEV 0.0638 / OOS 0.2049）
- EXP-0155 rf_all_lag_comp_ew6: OOSでナイーブ以下（DEV 0.0640 / OOS 0.2158）
- EXP-0156 ridge_lag_gas_ew3: OOSでナイーブ以下（DEV 0.0775 / OOS 0.2070）
- EXP-0157 enet_lag_gas_ew3: OOSでナイーブ以下（DEV 0.0795 / OOS 0.2070）
- EXP-0158 gbm_lag_gas_ew3: DEV・OOSともナイーブ以下（DEV 0.0893 / OOS 0.2385）
- EXP-0159 lasso_lag_gas_ew3: OOSでナイーブ以下（DEV 0.0774 / OOS 0.2051）
- EXP-0160 rf_lag_gas_ew3: OOSでナイーブ以下（DEV 0.0774 / OOS 0.2071）
- EXP-0161 enet_lag_comp_ew3: DEV・OOSともナイーブ以下（DEV 0.0811 / OOS 0.2511）
- EXP-0162 ridge_lag_comp_ew3: OOSでナイーブ以下（DEV 0.0778 / OOS 0.2081）
- EXP-0163 gbm_lag_comp_ew3: DEV・OOSともナイーブ以下（DEV 0.0912 / OOS 0.2122）
- EXP-0164 lasso_lag_comp_ew3: OOSでナイーブ以下（DEV 0.0774 / OOS 0.1957）
- EXP-0165 rf_lag_comp_ew3: OOSでナイーブ以下（DEV 0.0774 / OOS 0.2083）
- EXP-0166 enet_all_lag_ew3: OOSでナイーブ以下（DEV 0.0637 / OOS 0.2496）
- EXP-0167 ridge_all_lag_ew3: OOSでナイーブ以下（DEV 0.0639 / OOS 0.2213）
- EXP-0168 gbm_all_lag_ew3: DEV・OOSともナイーブ以下（DEV 0.0819 / OOS 0.2281）
- EXP-0169 lasso_all_lag_ew3: OOSでナイーブ以下（DEV 0.0644 / OOS 0.2556）
- EXP-0170 rf_all_lag_ew3: OOSでナイーブ以下（DEV 0.0659 / OOS 0.2097）
- EXP-0171 enet_all_lag_comp_ew3: OOSでナイーブ以下（DEV 0.0645 / OOS 0.2341）
- EXP-0175 kalman_tvp_lag_gas: DEV・OOSともナイーブ以下（DEV 0.1052 / OOS 0.3010）
- EXP-0176 locallevel_lag_gas: OOSでナイーブ以下（DEV 0.0751 / OOS 0.2133）
- EXP-0177 enet_lag_gas_biascorr: OOSでナイーブ以下（DEV 0.0743 / OOS 0.1918）
- EXP-0178 ens_avg_lag_gas: OOSでナイーブ以下（DEV 0.0779 / OOS 0.2049）
- EXP-0181 rf_all_lag_comp_ew3: OOSでナイーブ以下（DEV 0.0659 / OOS 0.2108）
- EXP-0184 gbm_lag_gas_ew60_m: OOSでナイーブ以下（DEV 0.0712 / OOS 0.1829）
- EXP-0186 gbm_lag_gas_roll120_m: OOSでナイーブ以下（DEV 0.0715 / OOS 0.1918）
- EXP-0188 rf_lag_gas_ew60_m: OOSでナイーブ以下（DEV 0.0692 / OOS 0.1922）
- EXP-0189 rf_lag_gas_roll120_m: OOSでナイーブ以下（DEV 0.0689 / OOS 0.2040）
- EXP-0190 kalman_tvp_lag_gas_m: DEV・OOSともナイーブ以下（DEV 0.0951 / OOS 0.1998）
- EXP-0191 locallevel_lag_gas_m: OOSでナイーブ以下（DEV 0.0685 / OOS 0.1840）
- EXP-0192 enet_lag_gas_biascorr_m: OOSでナイーブ以下（DEV 0.0692 / OOS 0.1869）
- EXP-0199 enet_lag_gas_seasgas: OOSでナイーブ以下（DEV 0.0734 / OOS 0.1794）
- EXP-0202 bottomup_persist_lag_gas: DEV・OOSともナイーブ以下（DEV 0.0806 / OOS 0.1801）

## 検証ログ（新しい順）

- **EXP-0268** enet_lag_gas_mh_ew120_m（2026-11-13 15:22 JST）: 総合 DEV 0.1631 / OOS 0.1737（ナイーブ 0.3179）→✅候補 ｜ コア DEV 0.0679 / OOS 0.1505（ナイーブ 0.1789）→✅候補 [詳細](experiments/EXP-0268.md)
- **EXP-0267** enet_lag_gas_mh_ew96_m（2026-11-13 15:21 JST）: 総合 DEV 0.1628 / OOS 0.1725（ナイーブ 0.3179）→✅候補 ｜ コア DEV 0.0677 / OOS 0.1501（ナイーブ 0.1789）→✅候補 [詳細](experiments/EXP-0267.md)
- **EXP-0266** enet_lag_gas_mh_ew72_m（2026-11-13 15:21 JST）: 総合 DEV 0.1625 / OOS 0.1710（ナイーブ 0.3179）→✅候補 ｜ コア DEV 0.0674 / OOS 0.1503（ナイーブ 0.1789）→✅候補 [詳細](experiments/EXP-0266.md)
- **EXP-0265** enet_lag_gas_mh_ew36_m（2026-11-13 15:20 JST）: 総合 DEV 0.1619 / OOS 0.1774（ナイーブ 0.3179）→✅候補 ｜ コア DEV 0.0672 / OOS 0.1535（ナイーブ 0.1789）→✅候補 [詳細](experiments/EXP-0265.md)
- **EXP-0264** enet_lag_gas_mh_ew48_m（2026-11-13 15:19 JST）: 総合 DEV 0.1621 / OOS 0.1773（ナイーブ 0.3179）→✅候補 ｜ コア DEV 0.0670 / OOS 0.1512（ナイーブ 0.1789）→✅候補 [詳細](experiments/EXP-0264.md)
- **EXP-0263** ens_delta_bu_split2_hl36_w（2026-11-13 15:19 JST）: 総合 DEV 0.1556 / OOS 0.1549（ナイーブ 0.3179）→✅候補 ｜ コア DEV 0.0641 / OOS 0.1591（ナイーブ 0.1789）→✅候補 [詳細](experiments/EXP-0263.md)
- **EXP-0262** ens_delta_bu_split2_w（2026-11-13 14:35 JST）: 総合 DEV 0.1558 / OOS 0.1573（ナイーブ 0.3179）→✅候補 ｜ コア DEV 0.0642 / OOS 0.1614（ナイーブ 0.1789）→✅候補 [詳細](experiments/EXP-0262.md)
- **EXP-0261** ens_direct_bu_split2_hl36_w（2026-11-13 14:19 JST）: 総合 DEV 0.1571 / OOS 0.1577（ナイーブ 0.3179）→✅候補 ｜ コア DEV 0.0648 / OOS 0.1629（ナイーブ 0.1789）→✅候補 [詳細](experiments/EXP-0261.md)
- **EXP-0260** ens_direct_bu_split2_w（2026-11-13 14:02 JST）: 総合 DEV 0.1576 / OOS 0.1529（ナイーブ 0.3179）→✅候補 ｜ コア DEV 0.0649 / OOS 0.1656（ナイーブ 0.1789）→✅候補 [詳細](experiments/EXP-0260.md)
- **EXP-0259** enet_lag_gas_mh_dist_m（2026-11-13 13:27 JST）: 総合 DEV 0.1626 / OOS 0.1785（ナイーブ 0.3179）→✅候補 ｜ コア DEV 0.0684 / OOS 0.1517（ナイーブ 0.1789）→✅候補 [詳細](experiments/EXP-0259.md)
- **EXP-0258** enet_lag_gas_mh_gate_rev_m（2026-11-13 13:26 JST）: 総合 DEV 0.1598 / OOS 0.1681（ナイーブ 0.3179）→✅候補 ｜ コア DEV 0.0673 / OOS 0.1510（ナイーブ 0.1789）→✅候補 [詳細](experiments/EXP-0258.md)
- **EXP-0257** enet_lag_gas_mh_gate_m（2026-11-13 13:25 JST）: 総合 DEV 0.1629 / OOS 0.1682（ナイーブ 0.3179）→✅候補 ｜ コア DEV 0.0668 / OOS 0.1522（ナイーブ 0.1789）→✅候補 [詳細](experiments/EXP-0257.md)
- **EXP-0256** enet_lag_gas_mh_ew24_m（2026-11-13 13:23 JST）: 総合 DEV 0.1632 / OOS 0.1788（ナイーブ 0.3179）→✅候補 ｜ コア DEV 0.0677 / OOS 0.1579（ナイーブ 0.1789）→✅候補 [詳細](experiments/EXP-0256.md)
- **EXP-0255** bottomup_mh_split2_np_lag_gas_hl36（2026-11-13 13:23 JST）: 総合 DEV 0.1572 / OOS 0.1539（ナイーブ 0.3179）→✅候補 ｜ コア DEV 0.0652 / OOS 0.1592（ナイーブ 0.1789）→✅候補 [詳細](experiments/EXP-0255.md)
- **EXP-0254** bottomup_mh_split2_np_lag_gas（2026-11-13 13:17 JST）: 総合 DEV 0.1575 / OOS 0.1547（ナイーブ 0.3179）→✅候補 ｜ コア DEV 0.0654 / OOS 0.1618（ナイーブ 0.1789）→✅候補 [詳細](experiments/EXP-0254.md)
- **EXP-0253** bottomup_mh_split_np_lag_gas（2026-11-13 13:11 JST）: 総合 DEV 0.1573 / OOS 0.1544（ナイーブ 0.3179）→✅候補 ｜ コア DEV 0.0656 / OOS 0.1624（ナイーブ 0.1789）→✅候補 [詳細](experiments/EXP-0253.md)
- **EXP-0252** ens_delta_bu_split2（2026-11-13 13:06 JST）: 総合 DEV 0.1561 / OOS 0.1605（ナイーブ 0.3179）→✅候補 ｜ コア DEV 0.0642 / OOS 0.1622（ナイーブ 0.1789）→✅候補 [詳細](experiments/EXP-0252.md)
- **EXP-0251** ens_direct_bu_split2_hl36（2026-11-13 12:59 JST）: 総合 DEV 0.1578 / OOS 0.1549（ナイーブ 0.3179）→✅候補 ｜ コア DEV 0.0656 / OOS 0.1563（ナイーブ 0.1789）→✅候補 [詳細](experiments/EXP-0251.md)
- **EXP-0250** ens_direct_bu_split2（2026-11-13 12:52 JST）: 総合 DEV 0.1581 / OOS 0.1552（ナイーブ 0.3179）→✅候補 ｜ コア DEV 0.0653 / OOS 0.1576（ナイーブ 0.1789）→✅候補 [詳細](experiments/EXP-0250.md)
- **EXP-0249** bottomup_mh_sserv_np_slow_lag_gas（2026-11-13 12:40 JST）: 総合 DEV 0.1576 / OOS 0.1574（ナイーブ 0.3179）→✅候補 ｜ コア DEV 0.0655 / OOS 0.1646（ナイーブ 0.1789）→✅候補 [詳細](experiments/EXP-0249.md)
- **EXP-0248** bottomup_mh_split2_np_lag_gas_hl36_sw60（2026-11-13 12:36 JST）: 総合 DEV 0.1526 / OOS 0.1565（ナイーブ 0.3179）→✅候補 ｜ コア DEV 0.0651 / OOS 0.1597（ナイーブ 0.1789）→✅候補 [詳細](experiments/EXP-0248.md)
- **EXP-0247** bottomup_mh_split2_np_lag_gas_sw60（2026-11-13 12:20 JST）: 総合 DEV 0.1518 / OOS 0.1580（ナイーブ 0.3179）→✅候補 ｜ コア DEV 0.0651 / OOS 0.1621（ナイーブ 0.1789）→✅候補 [詳細](experiments/EXP-0247.md)
- **EXP-0246** bottomup_mh_split_np_lag_gas_sw60（2026-11-13 12:14 JST）: 総合 DEV 0.1515 / OOS 0.1574（ナイーブ 0.3179）→✅候補 ｜ コア DEV 0.0652 / OOS 0.1632（ナイーブ 0.1789）→✅候補 [詳細](experiments/EXP-0246.md)
- **EXP-0245** bottomup_mh_sserv_np_fast_lag_gas（2026-11-13 12:08 JST）: 総合 DEV 0.1576 / OOS 0.1603（ナイーブ 0.3179）→✅候補 ｜ コア DEV 0.0658 / OOS 0.1685（ナイーブ 0.1789）→✅候補 [詳細](experiments/EXP-0245.md)
- **EXP-0244** bottomup_mh_split2_np_lag_gas_hl36（2026-11-13 12:03 JST）: 総合 DEV 0.1568 / OOS 0.1539（ナイーブ 0.3179）→✅候補 ｜ コア DEV 0.0650 / OOS 0.1593（ナイーブ 0.1789）→✅候補 [詳細](experiments/EXP-0244.md)
- **EXP-0243** enet_lag_gas_delta_gate_m（2026-11-13 11:57 JST）: 総合 DEV 0.1597 / OOS 0.1692（ナイーブ 0.3179）→✅候補 ｜ コア DEV 0.0662 / OOS 0.1576（ナイーブ 0.1789）→✅候補 [詳細](experiments/EXP-0243.md)
- **EXP-0242** bottomup_mh_split2_np_lag_gas（2026-11-13 11:56 JST）: 総合 DEV 0.1571 / OOS 0.1547（ナイーブ 0.3179）→✅候補 ｜ コア DEV 0.0652 / OOS 0.1619（ナイーブ 0.1789）→✅候補 [詳細](experiments/EXP-0242.md)
- **EXP-0241** bottomup_mh_sserv_np_lag_gas（2026-11-13 11:46 JST）: 総合 DEV 0.1576 / OOS 0.1577（ナイーブ 0.3179）→✅候補 ｜ コア DEV 0.0656 / OOS 0.1650（ナイーブ 0.1789）→✅候補 [詳細](experiments/EXP-0241.md)
- **EXP-0240** bottomup_mh_split_np_lag_gas（2026-11-13 11:41 JST）: 総合 DEV 0.1569 / OOS 0.1544（ナイーブ 0.3179）→✅候補 ｜ コア DEV 0.0654 / OOS 0.1624（ナイーブ 0.1789）→✅候補 [詳細](experiments/EXP-0240.md)
- **EXP-0239** enet_lag_gas_mh_ew60_m（2026-11-13 11:36 JST）: 総合 DEV 0.1624 / OOS 0.1704（ナイーブ 0.3179）→✅候補 ｜ コア DEV 0.0671 / OOS 0.1504（ナイーブ 0.1789）→✅候補 [詳細](experiments/EXP-0239.md)
- **EXP-0238** enet_lag_gas_mh_delta_m（2026-11-13 11:36 JST）: 総合 DEV 0.1617 / OOS 0.1708（ナイーブ 0.3179）→✅候補 ｜ コア DEV 0.0671 / OOS 0.1533（ナイーブ 0.1789）→✅候補 [詳細](experiments/EXP-0238.md)
- **EXP-0237** bottomup_mh_np_en_lag_gas_hl36（2026-11-13 11:35 JST）: 総合 DEV 0.1571 / OOS 0.1582（ナイーブ 0.3179）→✅候補 ｜ コア DEV 0.0659 / OOS 0.1634（ナイーブ 0.1789）→✅候補 [詳細](experiments/EXP-0237.md)
- **EXP-0236** bottomup_mh_np_sa_en_lag_gas（2026-11-13 11:32 JST）: 総合 DEV 0.1567 / OOS 0.1582（ナイーブ 0.3179）→✅候補 ｜ コア DEV 0.0658 / OOS 0.1651（ナイーブ 0.1789）→✅候補 [詳細](experiments/EXP-0236.md)
- **EXP-0235** bottomup_mh_np_ga_en_lag_gas（2026-11-13 11:27 JST）: 総合 DEV 0.1567 / OOS 0.1582（ナイーブ 0.3179）→✅候補 ｜ コア DEV 0.0658 / OOS 0.1651（ナイーブ 0.1789）→✅候補 [詳細](experiments/EXP-0235.md)
- **EXP-0234** bottomup_mh_np_ga_sa_en_lag_gas（2026-11-13 11:18 JST）: 総合 DEV 0.1567 / OOS 0.1582（ナイーブ 0.3179）→✅候補 ｜ コア DEV 0.0658 / OOS 0.1651（ナイーブ 0.1789）→✅候補 [詳細](experiments/EXP-0234.md)
- **EXP-0233** enet_lag_gas_delta_ew48_m（2026-11-13 11:04 JST）: 総合 DEV 0.1587 / OOS 0.1765（ナイーブ 0.3179）→✅候補 ｜ コア DEV 0.0663 / OOS 0.1606（ナイーブ 0.1789）→✅候補 [詳細](experiments/EXP-0233.md)
- **EXP-0232** bottomup_mh_np_en_lag_gas（2026-11-13 11:04 JST）: 総合 DEV 0.1567 / OOS 0.1582（ナイーブ 0.3179）→✅候補 ｜ コア DEV 0.0658 / OOS 0.1651（ナイーブ 0.1789）→✅候補 [詳細](experiments/EXP-0232.md)
- **EXP-0231** bottomup_mh_np_ga_sa_lag_gas_hl24_sw60（2026-11-13 11:01 JST）: 総合 DEV 0.1549 / OOS 0.1616（ナイーブ 0.3179）→✅候補 ｜ コア DEV 0.0666 / OOS 0.1699（ナイーブ 0.1789）→✅候補 [詳細](experiments/EXP-0231.md)
- **EXP-0230** bottomup_mh_np_sa_lag_gas_hl36_sw60（2026-11-13 10:53 JST）: 総合 DEV 0.1526 / OOS 0.1581（ナイーブ 0.3179）→✅候補 ｜ コア DEV 0.0659 / OOS 0.1639（ナイーブ 0.1789）→✅候補 [詳細](experiments/EXP-0230.md)
- **EXP-0229** bottomup_mh_np_ga_sa_lag_gas_hl36_sw60（2026-11-13 10:51 JST）: 総合 DEV 0.1526 / OOS 0.1581（ナイーブ 0.3179）→✅候補 ｜ コア DEV 0.0659 / OOS 0.1639（ナイーブ 0.1789）→✅候補 [詳細](experiments/EXP-0229.md)
- **EXP-0228** bottomup_mh_np_sa_lag_gas_hl24（2026-11-13 10:45 JST）: 総合 DEV 0.1584 / OOS 0.1604（ナイーブ 0.3179）→✅候補 ｜ コア DEV 0.0667 / OOS 0.1695（ナイーブ 0.1789）→✅候補 [詳細](experiments/EXP-0228.md)
- **EXP-0227** bottomup_mh_np_ga_sa_lag_gas_hl24（2026-11-13 10:42 JST）: 総合 DEV 0.1584 / OOS 0.1604（ナイーブ 0.3179）→✅候補 ｜ コア DEV 0.0667 / OOS 0.1695（ナイーブ 0.1789）→✅候補 [詳細](experiments/EXP-0227.md)
- **EXP-0226** bottomup_mh_np_ga_sa_lag_gas_sw60（2026-11-13 10:33 JST）: 総合 DEV 0.1518 / OOS 0.1602（ナイーブ 0.3179）→✅候補 ｜ コア DEV 0.0658 / OOS 0.1658（ナイーブ 0.1789）→✅候補 [詳細](experiments/EXP-0226.md)
- **EXP-0225** bottomup_mh_np_sa_lag_gas_sw60（2026-11-13 10:28 JST）: 総合 DEV 0.1518 / OOS 0.1602（ナイーブ 0.3179）→✅候補 ｜ コア DEV 0.0658 / OOS 0.1658（ナイーブ 0.1789）→✅候補 [詳細](experiments/EXP-0225.md)
- **EXP-0224** bottomup_mh_np_ga_sa_lag_gas_hl36（2026-11-13 10:24 JST）: 総合 DEV 0.1572 / OOS 0.1562（ナイーブ 0.3179）→✅候補 ｜ コア DEV 0.0659 / OOS 0.1634（ナイーブ 0.1789）→✅候補 [詳細](experiments/EXP-0224.md)
- **EXP-0223** bottomup_mh_np_sa_lag_gas_hl36（2026-11-13 10:14 JST）: 総合 DEV 0.1572 / OOS 0.1562（ナイーブ 0.3179）→✅候補 ｜ コア DEV 0.0659 / OOS 0.1634（ナイーブ 0.1789）→✅候補 [詳細](experiments/EXP-0223.md)
- **EXP-0222** bottomup_mh_np_ga_sa_lag_gas（2026-11-13 10:11 JST）: 総合 DEV 0.1573 / OOS 0.1513（ナイーブ 0.3179）→✅候補 ｜ コア DEV 0.0658 / OOS 0.1651（ナイーブ 0.1789）→✅候補 [詳細](experiments/EXP-0222.md)
- **EXP-0221** bottomup_mh_np_sa_lag_gas（2026-11-13 10:06 JST）: 総合 DEV 0.1574 / OOS 0.1573（ナイーブ 0.3179）→✅候補 ｜ コア DEV 0.0658 / OOS 0.1651（ナイーブ 0.1789）→✅候補 [詳細](experiments/EXP-0221.md)
- **EXP-0220** bottomup_mh_np_ga_lag_gas_hl36_sw60（2026-11-13 10:01 JST）: 総合 DEV 0.1526 / OOS 0.1581（ナイーブ 0.3179）→✅候補 ｜ コア DEV 0.0659 / OOS 0.1639（ナイーブ 0.1789）→✅候補 [詳細](experiments/EXP-0220.md)
- **EXP-0219** bottomup_mh_np_ga_lag_gas_sw60（2026-11-13 09:46 JST）: 総合 DEV 0.1518 / OOS 0.1602（ナイーブ 0.3179）→✅候補 ｜ コア DEV 0.0658 / OOS 0.1658（ナイーブ 0.1789）→✅候補 [詳細](experiments/EXP-0219.md)
- **EXP-0218** bottomup_mh_np_ga_lag_gas_hl24（2026-11-13 09:42 JST）: 総合 DEV 0.1584 / OOS 0.1604（ナイーブ 0.3179）→✅候補 ｜ コア DEV 0.0667 / OOS 0.1695（ナイーブ 0.1789）→✅候補 [詳細](experiments/EXP-0218.md)
- **EXP-0217** bottomup_mh_np_ga_lag_gas_hl36（2026-11-13 09:39 JST）: 総合 DEV 0.1572 / OOS 0.1562（ナイーブ 0.3179）→✅候補 ｜ コア DEV 0.0659 / OOS 0.1634（ナイーブ 0.1789）→✅候補 [詳細](experiments/EXP-0217.md)
- **EXP-0216** bottomup_mh_np_ga_lag_gas（2026-11-13 09:29 JST）: 総合 DEV 0.1573 / OOS 0.1513（ナイーブ 0.3179）→✅候補 ｜ コア DEV 0.0658 / OOS 0.1651（ナイーブ 0.1789）→✅候補 [詳細](experiments/EXP-0216.md)
- **EXP-0215** bottomup_mh_np_lag_gas_cal（2026-11-13 09:26 JST）: 総合 DEV 0.1631 / OOS 0.1574（ナイーブ 0.3179）→✅候補 ｜ コア DEV 0.0670 / OOS 0.1688（ナイーブ 0.1789）→✅候補 [詳細](experiments/EXP-0215.md)
- **EXP-0214** enet_lag_gas_ew60_m_cal（2026-11-13 09:23 JST）: 総合 DEV 0.1617 / OOS 0.1714（ナイーブ 0.3179）→✅候補 ｜ コア DEV 0.0675 / OOS 0.1718（ナイーブ 0.1789）→✅候補 [詳細](experiments/EXP-0214.md)
- **EXP-0213** bottomup_mh_np_lag_gas_hl36_sw60（2026-11-13 09:36 JST）: 総合 DEV 0.1526 / OOS 0.1581（ナイーブ 0.3179）→✅候補 ｜ コア DEV 0.0659 / OOS 0.1639（ナイーブ 0.1789）→✅候補 [詳細](experiments/EXP-0213.md)
- **EXP-0212** bottomup_mh_np_lag_gas_sw60（2026-11-13 09:33 JST）: 総合 DEV 0.1518 / OOS 0.1602（ナイーブ 0.3179）→✅候補 ｜ コア DEV 0.0658 / OOS 0.1658（ナイーブ 0.1789）→✅候補 [詳細](experiments/EXP-0212.md)
- **EXP-0211** bottomup_mh_lag_gas_hl24（2026-11-13 09:22 JST）: 総合 DEV 0.1595 / OOS 0.1618（ナイーブ 0.3179）→✅候補 ｜ コア DEV 0.0667 / OOS 0.1695（ナイーブ 0.1789）→✅候補 [詳細](experiments/EXP-0211.md)
- **EXP-0210** bottomup_mh_lag_gas_hl36（2026-11-13 09:03 JST）: 総合 DEV 0.1586 / OOS 0.1593（ナイーブ 0.3179）→✅候補 ｜ コア DEV 0.0659 / OOS 0.1634（ナイーブ 0.1789）→✅候補 [詳細](experiments/EXP-0210.md)
- **EXP-0209** bottomup_mh_np_lag_gas_hl24（2026-11-13 09:00 JST）: 総合 DEV 0.1584 / OOS 0.1604（ナイーブ 0.3179）→✅候補 ｜ コア DEV 0.0667 / OOS 0.1695（ナイーブ 0.1789）→✅候補 [詳細](experiments/EXP-0209.md)
- **EXP-0208** enet_lag_gas_delta_ew12_m（2026-11-13 08:56 JST）: 総合 DEV 0.1701 / OOS 0.1870（ナイーブ 0.3179）→✅候補 ｜ コア DEV 0.0701 / OOS 0.1709（ナイーブ 0.1789）→✅候補 [詳細](experiments/EXP-0208.md)
- **EXP-0207** bottomup_mh_np_lag_gas_hl36（2026-11-13 08:52 JST）: 総合 DEV 0.1572 / OOS 0.1562（ナイーブ 0.3179）→✅候補 ｜ コア DEV 0.0659 / OOS 0.1634（ナイーブ 0.1789）→✅候補 [詳細](experiments/EXP-0207.md)
- **EXP-0206** enet_lag_gas_delta_ew24_m（2026-11-13 08:48 JST）: 総合 DEV 0.1612 / OOS 0.1803（ナイーブ 0.3179）→✅候補 ｜ コア DEV 0.0672 / OOS 0.1664（ナイーブ 0.1789）→✅候補 [詳細](experiments/EXP-0206.md)
- **EXP-0205** enet_lag_gas_delta_ew36_m（2026-11-13 08:48 JST）: 総合 DEV 0.1591 / OOS 0.1779（ナイーブ 0.3179）→✅候補 ｜ コア DEV 0.0665 / OOS 0.1622（ナイーブ 0.1789）→✅候補 [詳細](experiments/EXP-0205.md)
- **EXP-0204** bottomup_mh_lag_gas（2026-11-13 08:40 JST）: 総合 DEV 0.1593 / OOS 0.1605（ナイーブ 0.3179）→✅候補 ｜ コア DEV 0.0658 / OOS 0.1651（ナイーブ 0.1789）→✅候補 [詳細](experiments/EXP-0204.md)
- **EXP-0203** bottomup_mh_np_lag_gas（2026-11-13 08:37 JST）: 総合 DEV 0.1574 / OOS 0.1573（ナイーブ 0.3179）→✅候補 ｜ コア DEV 0.0658 / OOS 0.1651（ナイーブ 0.1789）→✅候補 [詳細](experiments/EXP-0203.md)
- **EXP-0202** bottomup_persist_lag_gas（2026-11-13 07:43 JST）: 総合 DEV 0.3013 / OOS 0.3160（ナイーブ 0.3179）→棄却 ｜ コア DEV 0.0806 / OOS 0.1801（ナイーブ 0.1789）→棄却 [詳細](experiments/EXP-0202.md)
- **EXP-0201** bottomup_np_lag_gas（2026-11-13 07:43 JST）: 総合 DEV 0.1576 / OOS 0.1622（ナイーブ 0.3179）→✅候補 ｜ コア DEV 0.0663 / OOS 0.1714（ナイーブ 0.1789）→✅候補 [詳細](experiments/EXP-0201.md)
- **EXP-0200** bottomup_lag_gas（2026-11-13 07:40 JST）: 総合 DEV 0.1596 / OOS 0.1656（ナイーブ 0.3179）→✅候補 ｜ コア DEV 0.0663 / OOS 0.1714（ナイーブ 0.1789）→✅候補 [詳細](experiments/EXP-0200.md)
- **EXP-0199** enet_lag_gas_seasgas（2026-11-13 08:43 JST）: 総合 DEV 0.1458 / OOS 0.1789（ナイーブ 0.3179）→✅候補 ｜ コア DEV 0.0734 / OOS 0.1794（ナイーブ 0.1789）→棄却 [詳細](experiments/EXP-0199.md)
- **EXP-0198** enet_lag_gas_shrinklong（2026-11-13 08:41 JST）: 総合 DEV 0.1629 / OOS 0.1760（ナイーブ 0.3179）→✅候補 ｜ コア DEV 0.0702 / OOS 0.1746（ナイーブ 0.1789）→✅候補 [詳細](experiments/EXP-0198.md)
- **EXP-0197** enet_lag_gas_delta（2026-11-13 08:41 JST）: 総合 DEV 0.1603 / OOS 0.1879（ナイーブ 0.3179）→✅候補 ｜ コア DEV 0.0690 / OOS 0.1671（ナイーブ 0.1789）→✅候補 [詳細](experiments/EXP-0197.md)
- **EXP-0196** enet_lag_gas_seasgas_m（2026-11-13 06:57 JST）: 総合 DEV 0.1430 / OOS 0.1798（ナイーブ 0.3179）→✅候補 ｜ コア DEV 0.0681 / OOS 0.1657（ナイーブ 0.1789）→✅候補 [詳細](experiments/EXP-0196.md)
- **EXP-0195** enet_lag_gas_shrinklong_m（2026-11-13 06:56 JST）: 総合 DEV 0.1593 / OOS 0.1661（ナイーブ 0.3179）→✅候補 ｜ コア DEV 0.0667 / OOS 0.1609（ナイーブ 0.1789）→✅候補 [詳細](experiments/EXP-0195.md)
- **EXP-0194** enet_lag_gas_delta_m（2026-11-13 06:55 JST）: 総合 DEV 0.1587 / OOS 0.1750（ナイーブ 0.3179）→✅候補 ｜ コア DEV 0.0663 / OOS 0.1602（ナイーブ 0.1789）→✅候補 [詳細](experiments/EXP-0194.md)
- **EXP-0193** ens_avg_lag_gas_m（2026-11-13 06:55 JST）: 総合 DEV 0.2165 / OOS 0.2223（ナイーブ 0.3179）→✅候補 ｜ コア DEV 0.0665 / OOS 0.1680（ナイーブ 0.1789）→✅候補 [詳細](experiments/EXP-0193.md)
- **EXP-0192** enet_lag_gas_biascorr_m（2026-11-13 06:55 JST）: 総合 DEV 0.1674 / OOS 0.1729（ナイーブ 0.3179）→✅候補 ｜ コア DEV 0.0692 / OOS 0.1869（ナイーブ 0.1789）→棄却 [詳細](experiments/EXP-0192.md)
- **EXP-0191** locallevel_lag_gas_m（2026-11-13 06:53 JST）: 総合 DEV 0.2881 / OOS 0.3051（ナイーブ 0.3179）→✅候補 ｜ コア DEV 0.0685 / OOS 0.1840（ナイーブ 0.1789）→棄却 [詳細](experiments/EXP-0191.md)
- **EXP-0190** kalman_tvp_lag_gas_m（2026-11-13 06:53 JST）: 総合 DEV 0.1613 / OOS 0.1947（ナイーブ 0.3179）→✅候補 ｜ コア DEV 0.0951 / OOS 0.1998（ナイーブ 0.1789）→棄却 [詳細](experiments/EXP-0190.md)
- **EXP-0189** rf_lag_gas_roll120_m（2026-11-13 08:33 JST）: 総合 DEV 0.2020 / OOS 0.2209（ナイーブ 0.3179）→✅候補 ｜ コア DEV 0.0689 / OOS 0.2040（ナイーブ 0.1789）→棄却 [詳細](experiments/EXP-0189.md)
- **EXP-0188** rf_lag_gas_ew60_m（2026-11-13 08:05 JST）: 総合 DEV 0.1915 / OOS 0.1921（ナイーブ 0.3179）→✅候補 ｜ コア DEV 0.0692 / OOS 0.1922（ナイーブ 0.1789）→棄却 [詳細](experiments/EXP-0188.md)
- **EXP-0187** lasso_lag_gas_roll120_m（2026-11-13 07:11 JST）: 総合 DEV 0.1645 / OOS 0.1704（ナイーブ 0.3179）→✅候補 ｜ コア DEV 0.0673 / OOS 0.1663（ナイーブ 0.1789）→✅候補 [詳細](experiments/EXP-0187.md)
- **EXP-0186** gbm_lag_gas_roll120_m（2026-11-13 07:10 JST）: 総合 DEV 0.2275 / OOS 0.2337（ナイーブ 0.3179）→✅候補 ｜ コア DEV 0.0715 / OOS 0.1918（ナイーブ 0.1789）→棄却 [詳細](experiments/EXP-0186.md)
- **EXP-0185** lasso_lag_gas_ew60_m（2026-11-13 06:57 JST）: 総合 DEV 0.1596 / OOS 0.1659（ナイーブ 0.3179）→✅候補 ｜ コア DEV 0.0664 / OOS 0.1617（ナイーブ 0.1789）→✅候補 [詳細](experiments/EXP-0185.md)
- **EXP-0184** gbm_lag_gas_ew60_m（2026-11-13 06:52 JST）: 総合 DEV 0.2069 / OOS 0.1835（ナイーブ 0.3179）→✅候補 ｜ コア DEV 0.0712 / OOS 0.1829（ナイーブ 0.1789）→棄却 [詳細](experiments/EXP-0184.md)
- **EXP-0183** ridge_lag_gas_roll120_m（2026-11-13 06:09 JST）: 総合 DEV 0.1673 / OOS 0.1724（ナイーブ 0.3179）→✅候補 ｜ コア DEV 0.0671 / OOS 0.1635（ナイーブ 0.1789）→✅候補 [詳細](experiments/EXP-0183.md)
- **EXP-0182** ridge_lag_gas_ew60_m（2026-11-13 06:09 JST）: 総合 DEV 0.1617 / OOS 0.1663（ナイーブ 0.3179）→✅候補 ｜ コア DEV 0.0663 / OOS 0.1610（ナイーブ 0.1789）→✅候補 [詳細](experiments/EXP-0182.md)
- **EXP-0181** rf_all_lag_comp_ew3（2026-11-13 06:08 JST）: 総合 DEV 0.1829 / OOS 0.3180（ナイーブ 0.3209）→✅候補 ｜ コア DEV 0.0659 / OOS 0.2108（ナイーブ 0.1820）→棄却 [詳細](experiments/EXP-0181.md)
- **EXP-0180** enet_lag_gas_ew60_m（2026-11-13 05:59 JST）: 総合 DEV 0.1593 / OOS 0.1666（ナイーブ 0.3179）→✅候補 ｜ コア DEV 0.0665 / OOS 0.1610（ナイーブ 0.1789）→✅候補 [詳細](experiments/EXP-0180.md)
- **EXP-0179** enet_lag_gas_roll120_m（2026-11-13 05:58 JST）: 総合 DEV 0.1644 / OOS 0.1715（ナイーブ 0.3179）→✅候補 ｜ コア DEV 0.0671 / OOS 0.1656（ナイーブ 0.1789）→✅候補 [詳細](experiments/EXP-0179.md)
- **EXP-0178** ens_avg_lag_gas（2026-11-13 05:58 JST）: 総合 DEV 0.3050 / OOS 0.2420（ナイーブ 0.3179）→棄却 ｜ コア DEV 0.0779 / OOS 0.2049（ナイーブ 0.1789）→棄却 [詳細](experiments/EXP-0178.md)
- **EXP-0177** enet_lag_gas_biascorr（2026-11-13 05:58 JST）: 総合 DEV 0.1713 / OOS 0.1849（ナイーブ 0.3179）→✅候補 ｜ コア DEV 0.0743 / OOS 0.1918（ナイーブ 0.1789）→棄却 [詳細](experiments/EXP-0177.md)
- **EXP-0176** locallevel_lag_gas（2026-11-13 05:57 JST）: 総合 DEV 0.3120 / OOS 0.3331（ナイーブ 0.3179）→棄却 ｜ コア DEV 0.0751 / OOS 0.2133（ナイーブ 0.1789）→棄却 [詳細](experiments/EXP-0176.md)
- **EXP-0175** kalman_tvp_lag_gas（2026-11-13 05:57 JST）: 総合 DEV 0.1558 / OOS 0.2366（ナイーブ 0.3179）→✅候補 ｜ コア DEV 0.1052 / OOS 0.3010（ナイーブ 0.1789）→棄却 [詳細](experiments/EXP-0175.md)
- **EXP-0174** lasso_all_lag_comp_ew3（2026-11-13 05:57 JST）: エラー
- **EXP-0173** gbm_all_lag_comp_ew3（2026-11-13 05:57 JST）: エラー
- **EXP-0172** ridge_all_lag_comp_ew3（2026-11-13 05:57 JST）: エラー
- **EXP-0171** enet_all_lag_comp_ew3（2026-11-13 05:47 JST）: 総合 DEV 0.1612 / OOS 0.3695（ナイーブ 0.3209）→棄却 ｜ コア DEV 0.0645 / OOS 0.2341（ナイーブ 0.1820）→棄却 [詳細](experiments/EXP-0171.md)
- **EXP-0170** rf_all_lag_ew3（2026-11-13 05:47 JST）: 総合 DEV 0.1828 / OOS 0.3225（ナイーブ 0.3189）→棄却 ｜ コア DEV 0.0659 / OOS 0.2097（ナイーブ 0.1811）→棄却 [詳細](experiments/EXP-0170.md)
- **EXP-0169** lasso_all_lag_ew3（2026-11-13 05:44 JST）: 総合 DEV 0.1686 / OOS 0.3230（ナイーブ 0.3189）→棄却 ｜ コア DEV 0.0644 / OOS 0.2556（ナイーブ 0.1811）→棄却 [詳細](experiments/EXP-0169.md)
- **EXP-0168** gbm_all_lag_ew3（2026-11-13 05:36 JST）: 総合 DEV 0.2066 / OOS 0.2948（ナイーブ 0.3189）→✅候補 ｜ コア DEV 0.0819 / OOS 0.2281（ナイーブ 0.1811）→棄却 [詳細](experiments/EXP-0168.md)
- **EXP-0167** ridge_all_lag_ew3（2026-11-13 05:35 JST）: 総合 DEV 0.1783 / OOS 0.3131（ナイーブ 0.3189）→✅候補 ｜ コア DEV 0.0639 / OOS 0.2213（ナイーブ 0.1811）→棄却 [詳細](experiments/EXP-0167.md)
- **EXP-0166** enet_all_lag_ew3（2026-11-13 05:34 JST）: 総合 DEV 0.1698 / OOS 0.3239（ナイーブ 0.3189）→棄却 ｜ コア DEV 0.0637 / OOS 0.2496（ナイーブ 0.1811）→棄却 [詳細](experiments/EXP-0166.md)
- **EXP-0165** rf_lag_comp_ew3（2026-11-13 05:31 JST）: 総合 DEV 0.3586 / OOS 0.3320（ナイーブ 0.3198）→棄却 ｜ コア DEV 0.0774 / OOS 0.2083（ナイーブ 0.1798）→棄却 [詳細](experiments/EXP-0165.md)
- **EXP-0164** lasso_lag_comp_ew3（2026-11-13 05:28 JST）: 総合 DEV 0.3288 / OOS 0.3379（ナイーブ 0.3198）→棄却 ｜ コア DEV 0.0774 / OOS 0.1957（ナイーブ 0.1798）→棄却 [詳細](experiments/EXP-0164.md)
- **EXP-0163** gbm_lag_comp_ew3（2026-11-13 05:28 JST）: 総合 DEV 0.3834 / OOS 0.3406（ナイーブ 0.3198）→棄却 ｜ コア DEV 0.0912 / OOS 0.2122（ナイーブ 0.1798）→棄却 [詳細](experiments/EXP-0163.md)
- **EXP-0162** ridge_lag_comp_ew3（2026-11-13 05:18 JST）: 総合 DEV 0.3395 / OOS 0.3802（ナイーブ 0.3198）→棄却 ｜ コア DEV 0.0778 / OOS 0.2081（ナイーブ 0.1798）→棄却 [詳細](experiments/EXP-0162.md)
- **EXP-0161** enet_lag_comp_ew3（2026-11-13 05:18 JST）: 総合 DEV 0.3886 / OOS 0.3667（ナイーブ 0.3198）→棄却 ｜ コア DEV 0.0811 / OOS 0.2511（ナイーブ 0.1798）→棄却 [詳細](experiments/EXP-0161.md)
- **EXP-0160** rf_lag_gas_ew3（2026-11-13 05:17 JST）: 総合 DEV 0.3177 / OOS 0.3082（ナイーブ 0.3179）→棄却 ｜ コア DEV 0.0774 / OOS 0.2071（ナイーブ 0.1789）→棄却 [詳細](experiments/EXP-0160.md)
- **EXP-0159** lasso_lag_gas_ew3（2026-11-13 05:06 JST）: 総合 DEV 0.2615 / OOS 0.3150（ナイーブ 0.3179）→✅候補 ｜ コア DEV 0.0774 / OOS 0.2051（ナイーブ 0.1789）→棄却 [詳細](experiments/EXP-0159.md)
- **EXP-0158** gbm_lag_gas_ew3（2026-11-13 05:06 JST）: 総合 DEV 0.2635 / OOS 0.3093（ナイーブ 0.3179）→✅候補 ｜ コア DEV 0.0893 / OOS 0.2385（ナイーブ 0.1789）→棄却 [詳細](experiments/EXP-0158.md)
- **EXP-0157** enet_lag_gas_ew3（2026-11-13 05:04 JST）: 総合 DEV 0.2876 / OOS 0.2872（ナイーブ 0.3179）→✅候補 ｜ コア DEV 0.0795 / OOS 0.2070（ナイーブ 0.1789）→棄却 [詳細](experiments/EXP-0157.md)
- **EXP-0156** ridge_lag_gas_ew3（2026-11-13 05:00 JST）: 総合 DEV 0.2657 / OOS 0.2857（ナイーブ 0.3179）→✅候補 ｜ コア DEV 0.0775 / OOS 0.2070（ナイーブ 0.1789）→棄却 [詳細](experiments/EXP-0156.md)
- **EXP-0155** rf_all_lag_comp_ew6（2026-11-13 05:00 JST）: 総合 DEV 0.1703 / OOS 0.3013（ナイーブ 0.3209）→✅候補 ｜ コア DEV 0.0640 / OOS 0.2158（ナイーブ 0.1820）→棄却 [詳細](experiments/EXP-0155.md)
- **EXP-0154** lasso_all_lag_comp_ew6（2026-11-13 04:57 JST）: 総合 DEV 0.1384 / OOS 0.2549（ナイーブ 0.3209）→✅候補 ｜ コア DEV 0.0638 / OOS 0.2049（ナイーブ 0.1820）→棄却 [詳細](experiments/EXP-0154.md)
- **EXP-0153** gbm_all_lag_comp_ew6（2026-11-13 04:47 JST）: 総合 DEV 0.2274 / OOS 0.2903（ナイーブ 0.3209）→棄却 ｜ コア DEV 0.0689 / OOS 0.2429（ナイーブ 0.1820）→棄却 [詳細](experiments/EXP-0153.md)
- **EXP-0152** ridge_all_lag_comp_ew6（2026-11-13 04:45 JST）: 総合 DEV 0.1587 / OOS 0.2519（ナイーブ 0.3209）→✅候補 ｜ コア DEV 0.0625 / OOS 0.2068（ナイーブ 0.1820）→棄却 [詳細](experiments/EXP-0152.md)
- **EXP-0151** enet_all_lag_comp_ew6（2026-11-13 04:45 JST）: 総合 DEV 0.1362 / OOS 0.2560（ナイーブ 0.3209）→✅候補 ｜ コア DEV 0.0630 / OOS 0.2085（ナイーブ 0.1820）→棄却 [詳細](experiments/EXP-0151.md)
- **EXP-0150** rf_all_lag_ew6（2026-11-13 04:39 JST）: 総合 DEV 0.1686 / OOS 0.3003（ナイーブ 0.3189）→✅候補 ｜ コア DEV 0.0640 / OOS 0.2145（ナイーブ 0.1811）→棄却 [詳細](experiments/EXP-0150.md)
- **EXP-0149** lasso_all_lag_ew6（2026-11-13 04:37 JST）: 総合 DEV 0.1391 / OOS 0.2681（ナイーブ 0.3189）→✅候補 ｜ コア DEV 0.0638 / OOS 0.2140（ナイーブ 0.1811）→棄却 [詳細](experiments/EXP-0149.md)
- **EXP-0148** gbm_all_lag_ew6（2026-11-13 04:36 JST）: 総合 DEV 0.1867 / OOS 0.2859（ナイーブ 0.3189）→✅候補 ｜ コア DEV 0.0711 / OOS 0.2421（ナイーブ 0.1811）→棄却 [詳細](experiments/EXP-0148.md)
- **EXP-0147** ridge_all_lag_ew6（2026-11-13 04:29 JST）: 総合 DEV 0.1591 / OOS 0.2420（ナイーブ 0.3189）→✅候補 ｜ コア DEV 0.0626 / OOS 0.2068（ナイーブ 0.1811）→棄却 [詳細](experiments/EXP-0147.md)
- **EXP-0146** enet_all_lag_ew6（2026-11-13 04:29 JST）: 総合 DEV 0.1370 / OOS 0.2654（ナイーブ 0.3189）→✅候補 ｜ コア DEV 0.0627 / OOS 0.2182（ナイーブ 0.1811）→棄却 [詳細](experiments/EXP-0146.md)
- **EXP-0145** rf_lag_comp_ew6（2026-11-13 04:29 JST）: 総合 DEV 0.3163 / OOS 0.3353（ナイーブ 0.3198）→棄却 ｜ コア DEV 0.0753 / OOS 0.2110（ナイーブ 0.1798）→棄却 [詳細](experiments/EXP-0145.md)
- **EXP-0144** lasso_lag_comp_ew6（2026-11-13 04:18 JST）: 総合 DEV 0.3205 / OOS 0.3210（ナイーブ 0.3198）→棄却 ｜ コア DEV 0.0758 / OOS 0.1951（ナイーブ 0.1798）→棄却 [詳細](experiments/EXP-0144.md)
- **EXP-0143** gbm_lag_comp_ew6（2026-11-13 04:18 JST）: 総合 DEV 0.3679 / OOS 0.3660（ナイーブ 0.3198）→棄却 ｜ コア DEV 0.0846 / OOS 0.2035（ナイーブ 0.1798）→棄却 [詳細](experiments/EXP-0143.md)
- **EXP-0142** ridge_lag_comp_ew6（2026-11-13 04:15 JST）: 総合 DEV 0.3196 / OOS 0.3428（ナイーブ 0.3198）→棄却 ｜ コア DEV 0.0756 / OOS 0.2094（ナイーブ 0.1798）→棄却 [詳細](experiments/EXP-0142.md)
- **EXP-0141** enet_lag_comp_ew6（2026-11-13 04:09 JST）: 総合 DEV 0.4106 / OOS 0.3298（ナイーブ 0.3198）→棄却 ｜ コア DEV 0.0781 / OOS 0.2087（ナイーブ 0.1798）→棄却 [詳細](experiments/EXP-0141.md)
- **EXP-0140** rf_lag_gas_ew6（2026-11-13 04:08 JST）: 総合 DEV 0.2513 / OOS 0.2739（ナイーブ 0.3179）→✅候補 ｜ コア DEV 0.0753 / OOS 0.2098（ナイーブ 0.1789）→棄却 [詳細](experiments/EXP-0140.md)
- **EXP-0139** lasso_lag_gas_ew6（2026-11-13 04:05 JST）: 総合 DEV 0.1952 / OOS 0.2648（ナイーブ 0.3179）→✅候補 ｜ コア DEV 0.0758 / OOS 0.2037（ナイーブ 0.1789）→棄却 [詳細](experiments/EXP-0139.md)
- **EXP-0138** gbm_lag_gas_ew6（2026-11-13 03:57 JST）: 総合 DEV 0.2747 / OOS 0.3452（ナイーブ 0.3179）→棄却 ｜ コア DEV 0.0870 / OOS 0.2462（ナイーブ 0.1789）→棄却 [詳細](experiments/EXP-0138.md)
- **EXP-0137** enet_lag_gas_ew6（2026-11-13 03:55 JST）: 総合 DEV 0.1980 / OOS 0.2582（ナイーブ 0.3179）→✅候補 ｜ コア DEV 0.0788 / OOS 0.2005（ナイーブ 0.1789）→棄却 [詳細](experiments/EXP-0137.md)
- **EXP-0136** ridge_lag_gas_ew6（2026-11-13 03:55 JST）: 総合 DEV 0.2320 / OOS 0.2473（ナイーブ 0.3179）→✅候補 ｜ コア DEV 0.0756 / OOS 0.2096（ナイーブ 0.1789）→棄却 [詳細](experiments/EXP-0136.md)
- **EXP-0135** rf_all_lag_comp_ew12（2026-11-13 03:49 JST）: 総合 DEV 0.1498 / OOS 0.2817（ナイーブ 0.3209）→✅候補 ｜ コア DEV 0.0624 / OOS 0.2175（ナイーブ 0.1820）→棄却 [詳細](experiments/EXP-0135.md)
- **EXP-0134** lasso_all_lag_comp_ew12（2026-11-13 03:46 JST）: 総合 DEV 0.1210 / OOS 0.2507（ナイーブ 0.3209）→✅候補 ｜ コア DEV 0.0622 / OOS 0.1986（ナイーブ 0.1820）→棄却 [詳細](experiments/EXP-0134.md)
- **EXP-0133** gbm_all_lag_comp_ew12（2026-11-13 03:46 JST）: 総合 DEV 0.2026 / OOS 0.2537（ナイーブ 0.3209）→✅候補 ｜ コア DEV 0.0675 / OOS 0.2341（ナイーブ 0.1820）→棄却 [詳細](experiments/EXP-0133.md)
- **EXP-0132** ridge_all_lag_comp_ew12（2026-11-13 03:37 JST）: 総合 DEV 0.1421 / OOS 0.2492（ナイーブ 0.3209）→✅候補 ｜ コア DEV 0.0613 / OOS 0.2043（ナイーブ 0.1820）→棄却 [詳細](experiments/EXP-0132.md)
- **EXP-0131** enet_all_lag_comp_ew12（2026-11-13 03:37 JST）: 総合 DEV 0.1201 / OOS 0.2461（ナイーブ 0.3209）→✅候補 ｜ コア DEV 0.0616 / OOS 0.1993（ナイーブ 0.1820）→棄却 [詳細](experiments/EXP-0131.md)
- **EXP-0130** rf_all_lag_ew12（2026-11-13 03:37 JST）: 総合 DEV 0.1498 / OOS 0.2837（ナイーブ 0.3189）→✅候補 ｜ コア DEV 0.0620 / OOS 0.2224（ナイーブ 0.1811）→棄却 [詳細](experiments/EXP-0130.md)
- **EXP-0129** lasso_all_lag_ew12（2026-11-13 03:26 JST）: 総合 DEV 0.1211 / OOS 0.2583（ナイーブ 0.3189）→✅候補 ｜ コア DEV 0.0622 / OOS 0.2023（ナイーブ 0.1811）→棄却 [詳細](experiments/EXP-0129.md)
- **EXP-0128** gbm_all_lag_ew12（2026-11-13 03:26 JST）: 総合 DEV 0.1691 / OOS 0.2589（ナイーブ 0.3189）→✅候補 ｜ コア DEV 0.0677 / OOS 0.2400（ナイーブ 0.1811）→棄却 [詳細](experiments/EXP-0128.md)
- **EXP-0127** ridge_all_lag_ew12（2026-11-13 03:24 JST）: 総合 DEV 0.1406 / OOS 0.2670（ナイーブ 0.3189）→✅候補 ｜ コア DEV 0.0612 / OOS 0.2061（ナイーブ 0.1811）→棄却 [詳細](experiments/EXP-0127.md)
- **EXP-0126** enet_all_lag_ew12（2026-11-13 03:18 JST）: 総合 DEV 0.1194 / OOS 0.2543（ナイーブ 0.3189）→✅候補 ｜ コア DEV 0.0610 / OOS 0.2110（ナイーブ 0.1811）→棄却 [詳細](experiments/EXP-0126.md)
- **EXP-0125** rf_lag_comp_ew12（2026-11-13 03:18 JST）: 総合 DEV 0.3177 / OOS 0.3294（ナイーブ 0.3198）→棄却 ｜ コア DEV 0.0713 / OOS 0.2028（ナイーブ 0.1798）→棄却 [詳細](experiments/EXP-0125.md)
- **EXP-0124** lasso_lag_comp_ew12（2026-11-13 03:15 JST）: 総合 DEV 0.3119 / OOS 0.3204（ナイーブ 0.3198）→棄却 ｜ コア DEV 0.0736 / OOS 0.1966（ナイーブ 0.1798）→棄却 [詳細](experiments/EXP-0124.md)
- **EXP-0123** gbm_lag_comp_ew12（2026-11-13 03:13 JST）: 総合 DEV 0.3607 / OOS 0.3420（ナイーブ 0.3198）→棄却 ｜ コア DEV 0.0816 / OOS 0.2280（ナイーブ 0.1798）→棄却 [詳細](experiments/EXP-0123.md)
- **EXP-0122** ridge_lag_comp_ew12（2026-11-13 03:10 JST）: 総合 DEV 0.3057 / OOS 0.3324（ナイーブ 0.3198）→棄却 ｜ コア DEV 0.0724 / OOS 0.1981（ナイーブ 0.1798）→棄却 [詳細](experiments/EXP-0122.md)
- **EXP-0121** enet_lag_comp_ew12（2026-11-13 03:10 JST）: 総合 DEV 0.3398 / OOS 0.3156（ナイーブ 0.3198）→棄却 ｜ コア DEV 0.0744 / OOS 0.1958（ナイーブ 0.1798）→棄却 [詳細](experiments/EXP-0121.md)
- **EXP-0120** rf_lag_gas_ew12（2026-11-13 03:10 JST）: 総合 DEV 0.2179 / OOS 0.2718（ナイーブ 0.3179）→✅候補 ｜ コア DEV 0.0721 / OOS 0.2130（ナイーブ 0.1789）→棄却 [詳細](experiments/EXP-0120.md)
- **EXP-0119** lasso_lag_gas_ew12（2026-11-13 03:06 JST）: 総合 DEV 0.1745 / OOS 0.2132（ナイーブ 0.3179）→✅候補 ｜ コア DEV 0.0742 / OOS 0.1997（ナイーブ 0.1789）→棄却 [詳細](experiments/EXP-0119.md)
- **EXP-0118** gbm_lag_gas_ew12（2026-11-13 03:06 JST）: 総合 DEV 0.2518 / OOS 0.2511（ナイーブ 0.3179）→✅候補 ｜ コア DEV 0.0813 / OOS 0.2588（ナイーブ 0.1789）→棄却 [詳細](experiments/EXP-0118.md)
- **EXP-0117** enet_lag_gas_ew12（2026-11-13 02:38 JST）: 総合 DEV 0.1733 / OOS 0.2365（ナイーブ 0.3179）→✅候補 ｜ コア DEV 0.0752 / OOS 0.1918（ナイーブ 0.1789）→棄却 [詳細](experiments/EXP-0117.md)
- **EXP-0116** ridge_lag_gas_ew12（2026-11-13 02:38 JST）: 総合 DEV 0.1836 / OOS 0.2054（ナイーブ 0.3179）→✅候補 ｜ コア DEV 0.0735 / OOS 0.1948（ナイーブ 0.1789）→棄却 [詳細](experiments/EXP-0116.md)
- **EXP-0115** rf_all_lag_comp_ew24（2026-11-13 02:37 JST）: 総合 DEV 0.1380 / OOS 0.2584（ナイーブ 0.3209）→✅候補 ｜ コア DEV 0.0612 / OOS 0.2314（ナイーブ 0.1820）→棄却 [詳細](experiments/EXP-0115.md)
- **EXP-0114** lasso_all_lag_comp_ew24（2026-11-13 02:25 JST）: 総合 DEV 0.1198 / OOS 0.2263（ナイーブ 0.3209）→✅候補 ｜ コア DEV 0.0608 / OOS 0.2060（ナイーブ 0.1820）→棄却 [詳細](experiments/EXP-0114.md)
- **EXP-0113** gbm_all_lag_comp_ew24（2026-11-13 02:25 JST）: 総合 DEV 0.1751 / OOS 0.2270（ナイーブ 0.3209）→✅候補 ｜ コア DEV 0.0645 / OOS 0.2209（ナイーブ 0.1820）→棄却 [詳細](experiments/EXP-0113.md)
- **EXP-0112** ridge_all_lag_comp_ew24（2026-11-13 02:24 JST）: 総合 DEV 0.1386 / OOS 0.2389（ナイーブ 0.3209）→✅候補 ｜ コア DEV 0.0605 / OOS 0.2069（ナイーブ 0.1820）→棄却 [詳細](experiments/EXP-0112.md)
- **EXP-0111** enet_all_lag_comp_ew24（2026-11-13 02:17 JST）: 総合 DEV 0.1211 / OOS 0.2191（ナイーブ 0.3209）→✅候補 ｜ コア DEV 0.0607 / OOS 0.2018（ナイーブ 0.1820）→棄却 [詳細](experiments/EXP-0111.md)
- **EXP-0110** rf_all_lag_ew24（2026-11-13 02:17 JST）: 総合 DEV 0.1373 / OOS 0.2608（ナイーブ 0.3189）→✅候補 ｜ コア DEV 0.0609 / OOS 0.2325（ナイーブ 0.1811）→棄却 [詳細](experiments/EXP-0110.md)
- **EXP-0109** lasso_all_lag_ew24（2026-11-13 02:14 JST）: 総合 DEV 0.1189 / OOS 0.2328（ナイーブ 0.3189）→✅候補 ｜ コア DEV 0.0599 / OOS 0.2090（ナイーブ 0.1811）→棄却 [詳細](experiments/EXP-0109.md)
- **EXP-0108** gbm_all_lag_ew24（2026-11-13 02:06 JST）: 総合 DEV 0.1588 / OOS 0.2271（ナイーブ 0.3189）→✅候補 ｜ コア DEV 0.0649 / OOS 0.2240（ナイーブ 0.1811）→棄却 [詳細](experiments/EXP-0108.md)
- **EXP-0107** ridge_all_lag_ew24（2026-11-13 02:05 JST）: 総合 DEV 0.1380 / OOS 0.2446（ナイーブ 0.3189）→✅候補 ｜ コア DEV 0.0600 / OOS 0.2108（ナイーブ 0.1811）→棄却 [詳細](experiments/EXP-0107.md)
- **EXP-0106** enet_all_lag_ew24（2026-11-13 02:05 JST）: 総合 DEV 0.1191 / OOS 0.2279（ナイーブ 0.3189）→✅候補 ｜ コア DEV 0.0601 / OOS 0.2038（ナイーブ 0.1811）→棄却 [詳細](experiments/EXP-0106.md)
- **EXP-0105** rf_lag_comp_ew24（2026-11-13 02:01 JST）: 総合 DEV 0.3078 / OOS 0.3264（ナイーブ 0.3198）→棄却 ｜ コア DEV 0.0706 / OOS 0.2120（ナイーブ 0.1798）→棄却 [詳細](experiments/EXP-0105.md)
- **EXP-0104** lasso_lag_comp_ew24（2026-11-13 01:57 JST）: 総合 DEV 0.2990 / OOS 0.2982（ナイーブ 0.3198）→棄却 ｜ コア DEV 0.0712 / OOS 0.1926（ナイーブ 0.1798）→棄却 [詳細](experiments/EXP-0104.md)
- **EXP-0103** gbm_lag_comp_ew24（2026-11-13 01:57 JST）: 総合 DEV 0.3350 / OOS 0.3077（ナイーブ 0.3198）→棄却 ｜ コア DEV 0.0745 / OOS 0.2162（ナイーブ 0.1798）→棄却 [詳細](experiments/EXP-0103.md)
- **EXP-0102** ridge_lag_comp_ew24（2026-11-13 01:50 JST）: 総合 DEV 0.3003 / OOS 0.3275（ナイーブ 0.3198）→棄却 ｜ コア DEV 0.0705 / OOS 0.1949（ナイーブ 0.1798）→棄却 [詳細](experiments/EXP-0102.md)
- **EXP-0101** enet_lag_comp_ew24（2026-11-13 01:50 JST）: 総合 DEV 0.3006 / OOS 0.2982（ナイーブ 0.3198）→棄却 ｜ コア DEV 0.0711 / OOS 0.1922（ナイーブ 0.1798）→棄却 [詳細](experiments/EXP-0101.md)
- **EXP-0100** rf_lag_gas_ew24（2026-11-13 01:49 JST）: 総合 DEV 0.2053 / OOS 0.2451（ナイーブ 0.3179）→✅候補 ｜ コア DEV 0.0725 / OOS 0.2130（ナイーブ 0.1789）→棄却 [詳細](experiments/EXP-0100.md)
- **EXP-0099** lasso_lag_gas_ew24（2026-11-13 01:38 JST）: 総合 DEV 0.1626 / OOS 0.1914（ナイーブ 0.3179）→✅候補 ｜ コア DEV 0.0719 / OOS 0.1777（ナイーブ 0.1789）→✅候補 [詳細](experiments/EXP-0099.md)
- **EXP-0098** gbm_lag_gas_ew24（2026-11-13 01:38 JST）: 総合 DEV 0.2468 / OOS 0.2104（ナイーブ 0.3179）→✅候補 ｜ コア DEV 0.0774 / OOS 0.2280（ナイーブ 0.1789）→棄却 [詳細](experiments/EXP-0098.md)
- **EXP-0097** enet_lag_gas_ew24（2026-11-13 01:36 JST）: 総合 DEV 0.1633 / OOS 0.1922（ナイーブ 0.3179）→✅候補 ｜ コア DEV 0.0719 / OOS 0.1776（ナイーブ 0.1789）→✅候補 [詳細](experiments/EXP-0097.md)
- **EXP-0096** ridge_lag_gas_ew24（2026-11-13 01:27 JST）: 総合 DEV 0.1675 / OOS 0.1942（ナイーブ 0.3179）→✅候補 ｜ コア DEV 0.0720 / OOS 0.1908（ナイーブ 0.1789）→棄却 [詳細](experiments/EXP-0096.md)
- **EXP-0095** ridge_all_lag_comp_ew36（2026-11-13 01:27 JST）: 総合 DEV 0.1344 / OOS 0.2381（ナイーブ 0.3209）→✅候補 ｜ コア DEV 0.0601 / OOS 0.2080（ナイーブ 0.1820）→棄却 [詳細](experiments/EXP-0095.md)
- **EXP-0094** enet_all_lag_comp_ew36（2026-11-13 01:27 JST）: 総合 DEV 0.1213 / OOS 0.2132（ナイーブ 0.3209）→✅候補 ｜ コア DEV 0.0600 / OOS 0.2019（ナイーブ 0.1820）→棄却 [詳細](experiments/EXP-0094.md)
- **EXP-0093** rf_all_lag_comp_ew36（2026-11-13 01:19 JST）: 総合 DEV 0.1349 / OOS 0.2426（ナイーブ 0.3209）→✅候補 ｜ コア DEV 0.0609 / OOS 0.2279（ナイーブ 0.1820）→棄却 [詳細](experiments/EXP-0093.md)
- **EXP-0092** lasso_all_lag_comp_ew36（2026-11-13 01:16 JST）: 総合 DEV 0.1194 / OOS 0.2187（ナイーブ 0.3209）→✅候補 ｜ コア DEV 0.0597 / OOS 0.1989（ナイーブ 0.1820）→棄却 [詳細](experiments/EXP-0092.md)
- **EXP-0091** gbm_all_lag_comp_ew36（2026-11-13 01:16 JST）: 総合 DEV 0.1749 / OOS 0.2252（ナイーブ 0.3209）→✅候補 ｜ コア DEV 0.0644 / OOS 0.2090（ナイーブ 0.1820）→棄却 [詳細](experiments/EXP-0091.md)
- **EXP-0090** rf_all_lag_comp_ew60（2026-11-13 01:09 JST）: 総合 DEV 0.1362 / OOS 0.2272（ナイーブ 0.3209）→✅候補 ｜ コア DEV 0.0603 / OOS 0.2101（ナイーブ 0.1820）→棄却 [詳細](experiments/EXP-0090.md)
- **EXP-0089** lasso_all_lag_comp_ew60（2026-11-13 01:06 JST）: 総合 DEV 0.1196 / OOS 0.2073（ナイーブ 0.3209）→✅候補 ｜ コア DEV 0.0588 / OOS 0.1934（ナイーブ 0.1820）→棄却 [詳細](experiments/EXP-0089.md)
- **EXP-0088** gbm_all_lag_comp_ew60（2026-11-13 01:06 JST）: 総合 DEV 0.1783 / OOS 0.2379（ナイーブ 0.3209）→✅候補 ｜ コア DEV 0.0635 / OOS 0.2127（ナイーブ 0.1820）→棄却 [詳細](experiments/EXP-0088.md)
- **EXP-0087** ridge_all_lag_comp_ew60（2026-11-13 00:59 JST）: 総合 DEV 0.1326 / OOS 0.2553（ナイーブ 0.3209）→✅候補 ｜ コア DEV 0.0599 / OOS 0.2087（ナイーブ 0.1820）→棄却 [詳細](experiments/EXP-0087.md)
- **EXP-0086** enet_all_lag_comp_ew60（2026-11-13 00:59 JST）: 総合 DEV 0.1217 / OOS 0.1973（ナイーブ 0.3209）→✅候補 ｜ コア DEV 0.0591 / OOS 0.1935（ナイーブ 0.1820）→棄却 [詳細](experiments/EXP-0086.md)
- **EXP-0085** rf_all_lag_ew36（2026-11-13 00:58 JST）: 総合 DEV 0.1347 / OOS 0.2436（ナイーブ 0.3189）→✅候補 ｜ コア DEV 0.0609 / OOS 0.2296（ナイーブ 0.1811）→棄却 [詳細](experiments/EXP-0085.md)
- **EXP-0084** rf_all_lag_ew60（2026-11-13 00:49 JST）: 総合 DEV 0.1359 / OOS 0.2263（ナイーブ 0.3189）→✅候補 ｜ コア DEV 0.0606 / OOS 0.2118（ナイーブ 0.1811）→棄却 [詳細](experiments/EXP-0084.md)
- **EXP-0083** lasso_all_lag_ew36（2026-11-13 00:46 JST）: 総合 DEV 0.1186 / OOS 0.2234（ナイーブ 0.3189）→✅候補 ｜ コア DEV 0.0595 / OOS 0.2006（ナイーブ 0.1811）→棄却 [詳細](experiments/EXP-0083.md)
- **EXP-0082** gbm_all_lag_ew36（2026-11-13 00:46 JST）: 総合 DEV 0.1616 / OOS 0.2293（ナイーブ 0.3189）→✅候補 ｜ コア DEV 0.0643 / OOS 0.2169（ナイーブ 0.1811）→棄却 [詳細](experiments/EXP-0082.md)
- **EXP-0081** lasso_all_lag_ew60（2026-11-13 00:37 JST）: 総合 DEV 0.1189 / OOS 0.2114（ナイーブ 0.3189）→✅候補 ｜ コア DEV 0.0590 / OOS 0.1922（ナイーブ 0.1811）→棄却 [詳細](experiments/EXP-0081.md)
- **EXP-0080** gbm_all_lag_ew60（2026-11-13 00:36 JST）: 総合 DEV 0.1649 / OOS 0.2361（ナイーブ 0.3189）→✅候補 ｜ コア DEV 0.0615 / OOS 0.2194（ナイーブ 0.1811）→棄却 [詳細](experiments/EXP-0080.md)
- **EXP-0079** ridge_all_lag_ew36（2026-11-13 00:35 JST）: 総合 DEV 0.1334 / OOS 0.2438（ナイーブ 0.3189）→✅候補 ｜ コア DEV 0.0595 / OOS 0.2119（ナイーブ 0.1811）→棄却 [詳細](experiments/EXP-0079.md)
- **EXP-0078** ridge_all_lag_ew60（2026-11-13 00:28 JST）: 総合 DEV 0.1312 / OOS 0.2495（ナイーブ 0.3189）→✅候補 ｜ コア DEV 0.0591 / OOS 0.2094（ナイーブ 0.1811）→棄却 [詳細](experiments/EXP-0078.md)
- **EXP-0077** rf_lag_comp_ew36（2026-11-13 00:28 JST）: 総合 DEV 0.3044 / OOS 0.3130（ナイーブ 0.3198）→棄却 ｜ コア DEV 0.0711 / OOS 0.2156（ナイーブ 0.1798）→棄却 [詳細](experiments/EXP-0077.md)
- **EXP-0076** lasso_lag_comp_ew36（2026-11-13 00:25 JST）: 総合 DEV 0.2922 / OOS 0.2962（ナイーブ 0.3198）→棄却 ｜ コア DEV 0.0703 / OOS 0.1947（ナイーブ 0.1798）→棄却 [詳細](experiments/EXP-0076.md)
- **EXP-0075** rf_lag_comp_ew60（2026-11-13 00:22 JST）: 総合 DEV 0.3005 / OOS 0.3125（ナイーブ 0.3198）→棄却 ｜ コア DEV 0.0712 / OOS 0.2129（ナイーブ 0.1798）→棄却 [詳細](experiments/EXP-0075.md)
- **EXP-0074** lasso_lag_comp_ew60（2026-11-13 00:18 JST）: 総合 DEV 0.2893 / OOS 0.2959（ナイーブ 0.3198）→✅候補 ｜ コア DEV 0.0710 / OOS 0.1860（ナイーブ 0.1798）→棄却 [詳細](experiments/EXP-0074.md)
- **EXP-0073** gbm_lag_comp_ew36（2026-11-13 00:18 JST）: 総合 DEV 0.3299 / OOS 0.3046（ナイーブ 0.3198）→棄却 ｜ コア DEV 0.0756 / OOS 0.2112（ナイーブ 0.1798）→棄却 [詳細](experiments/EXP-0073.md)
- **EXP-0072** gbm_lag_comp_ew60（2026-11-13 00:12 JST）: 総合 DEV 0.3232 / OOS 0.2938（ナイーブ 0.3198）→棄却 ｜ コア DEV 0.0754 / OOS 0.1996（ナイーブ 0.1798）→棄却 [詳細](experiments/EXP-0072.md)
- **EXP-0071** rf_lag_gas_ew36（2026-11-13 00:09 JST）: 総合 DEV 0.2036 / OOS 0.2201（ナイーブ 0.3179）→✅候補 ｜ コア DEV 0.0724 / OOS 0.2153（ナイーブ 0.1789）→棄却 [詳細](experiments/EXP-0071.md)
- **EXP-0070** lasso_lag_gas_ew36（2026-11-13 00:05 JST）: 総合 DEV 0.1625 / OOS 0.1880（ナイーブ 0.3179）→✅候補 ｜ コア DEV 0.0705 / OOS 0.1767（ナイーブ 0.1789）→✅候補 [詳細](experiments/EXP-0070.md)
- **EXP-0069** rf_lag_gas_ew60（2026-11-12 23:59 JST）: 総合 DEV 0.2039 / OOS 0.2051（ナイーブ 0.3179）→✅候補 ｜ コア DEV 0.0721 / OOS 0.2122（ナイーブ 0.1789）→棄却 [詳細](experiments/EXP-0069.md)
- **EXP-0068** lasso_lag_gas_ew60（2026-11-12 23:56 JST）: 総合 DEV 0.1627 / OOS 0.1800（ナイーブ 0.3179）→✅候補 ｜ コア DEV 0.0701 / OOS 0.1753（ナイーブ 0.1789）→✅候補 [詳細](experiments/EXP-0068.md)
- **EXP-0067** ridge_lag_comp_ew36（2026-11-12 23:55 JST）: 総合 DEV 0.2986 / OOS 0.3245（ナイーブ 0.3198）→棄却 ｜ コア DEV 0.0700 / OOS 0.1920（ナイーブ 0.1798）→棄却 [詳細](experiments/EXP-0067.md)
- **EXP-0066** enet_lag_comp_ew36（2026-11-12 23:48 JST）: 総合 DEV 0.2929 / OOS 0.2941（ナイーブ 0.3198）→棄却 ｜ コア DEV 0.0697 / OOS 0.1920（ナイーブ 0.1798）→棄却 [詳細](experiments/EXP-0066.md)
- **EXP-0065** ridge_lag_comp_ew60（2026-11-12 23:48 JST）: 総合 DEV 0.2972 / OOS 0.3196（ナイーブ 0.3198）→棄却 ｜ コア DEV 0.0702 / OOS 0.1876（ナイーブ 0.1798）→棄却 [詳細](experiments/EXP-0065.md)
- **EXP-0064** gbm_lag_gas_ew36（2026-11-12 23:47 JST）: 総合 DEV 0.2396 / OOS 0.1967（ナイーブ 0.3179）→✅候補 ｜ コア DEV 0.0768 / OOS 0.2117（ナイーブ 0.1789）→棄却 [詳細](experiments/EXP-0064.md)
- **EXP-0063** ridge_lag_gas_ew36（2026-11-12 23:38 JST）: 総合 DEV 0.1637 / OOS 0.1915（ナイーブ 0.3179）→✅候補 ｜ コア DEV 0.0701 / OOS 0.1735（ナイーブ 0.1789）→✅候補 [詳細](experiments/EXP-0063.md)
- **EXP-0062** gbm_lag_gas_ew60（2026-11-12 23:37 JST）: 総合 DEV 0.2361 / OOS 0.1921（ナイーブ 0.3179）→✅候補 ｜ コア DEV 0.0751 / OOS 0.1993（ナイーブ 0.1789）→棄却 [詳細](experiments/EXP-0062.md)
- **EXP-0061** enet_all_lag_ew36（2026-11-12 23:35 JST）: 総合 DEV 0.1191 / OOS 0.2187（ナイーブ 0.3189）→✅候補 ｜ コア DEV 0.0595 / OOS 0.2042（ナイーブ 0.1811）→棄却 [詳細](experiments/EXP-0061.md)
- **EXP-0060** ridge_lag_gas_ew60（2026-11-12 23:26 JST）: 総合 DEV 0.1627 / OOS 0.1819（ナイーブ 0.3179）→✅候補 ｜ コア DEV 0.0696 / OOS 0.1722（ナイーブ 0.1789）→✅候補 [詳細](experiments/EXP-0060.md)
- **EXP-0059** enet_lag_comp_ew60（2026-11-12 23:26 JST）: 総合 DEV 0.2889 / OOS 0.2942（ナイーブ 0.3198）→✅候補 ｜ コア DEV 0.0708 / OOS 0.1851（ナイーブ 0.1798）→棄却 [詳細](experiments/EXP-0059.md)
- **EXP-0058** enet_all_lag_ew60（2026-11-12 23:26 JST）: 総合 DEV 0.1195 / OOS 0.2024（ナイーブ 0.3189）→✅候補 ｜ コア DEV 0.0588 / OOS 0.1926（ナイーブ 0.1811）→棄却 [詳細](experiments/EXP-0058.md)
- **EXP-0057** enet_lag_gas_ew60（2026-11-12 23:22 JST）: 総合 DEV 0.1628 / OOS 0.1805（ナイーブ 0.3179）→✅候補 ｜ コア DEV 0.0699 / OOS 0.1747（ナイーブ 0.1789）→✅候補 [詳細](experiments/EXP-0057.md)
- **EXP-0056** enet_lag_gas_ew36（2026-11-12 23:22 JST）: 総合 DEV 0.1623 / OOS 0.1861（ナイーブ 0.3179）→✅候補 ｜ コア DEV 0.0702 / OOS 0.1757（ナイーブ 0.1789）→✅候補 [詳細](experiments/EXP-0056.md)
- **EXP-0055** enet_lag_gas_roll60（2026-11-12 23:22 JST）: 総合 DEV 0.1583 / OOS 0.2023（ナイーブ 0.3179）→✅候補 ｜ コア DEV 0.0732 / OOS 0.1979（ナイーブ 0.1789）→棄却 [詳細](experiments/EXP-0055.md)
- **EXP-0054** enet_lag_gas_roll120（2026-11-12 23:21 JST）: 総合 DEV 0.1700 / OOS 0.1882（ナイーブ 0.3179）→✅候補 ｜ コア DEV 0.0697 / OOS 0.1800（ナイーブ 0.1789）→棄却 [詳細](experiments/EXP-0054.md)
- **EXP-0053** ridge_all_lag_comp（2026-11-12 23:18 JST）: 総合 DEV 0.1339 / OOS 0.3382（ナイーブ 0.3209）→棄却 ｜ コア DEV 0.0590 / OOS 0.1970（ナイーブ 0.1820）→棄却 [詳細](experiments/EXP-0053.md)
- **EXP-0052** rf_lag_gas（2026-11-12 23:17 JST）: 総合 DEV 0.2062 / OOS 0.2181（ナイーブ 0.3179）→✅候補 ｜ コア DEV 0.0725 / OOS 0.2114（ナイーブ 0.1789）→棄却 [詳細](experiments/EXP-0052.md)
- **EXP-0051** lasso_lag_gas（2026-11-12 23:14 JST）: 総合 DEV 0.1647 / OOS 0.1728（ナイーブ 0.3179）→✅候補 ｜ コア DEV 0.0720 / OOS 0.1778（ナイーブ 0.1789）→✅候補 [詳細](experiments/EXP-0051.md)
- **EXP-0050** gbm_lag_comp（2026-11-12 23:11 JST）: 総合 DEV 0.3085 / OOS 0.3118（ナイーブ 0.3198）→棄却 ｜ コア DEV 0.0819 / OOS 0.2017（ナイーブ 0.1798）→棄却 [詳細](experiments/EXP-0050.md)
- **EXP-0049** lasso_lag_gasreg（2026-11-12 23:09 JST）: 総合 DEV 0.1667 / OOS 0.1756（ナイーブ 0.3179）→✅候補 ｜ コア DEV 0.0724 / OOS 0.1896（ナイーブ 0.1789）→棄却 [詳細](experiments/EXP-0049.md)
- **EXP-0048** gbm_lag_brent（2026-11-12 23:09 JST）: 総合 DEV 0.2615 / OOS 0.2216（ナイーブ 0.3179）→✅候補 ｜ コア DEV 0.0768 / OOS 0.1934（ナイーブ 0.1789）→棄却 [詳細](experiments/EXP-0048.md)
- **EXP-0047** ridge_lag_brent（2026-11-12 23:06 JST）: 総合 DEV 0.2249 / OOS 0.2055（ナイーブ 0.3179）→✅候補 ｜ コア DEV 0.0715 / OOS 0.1800（ナイーブ 0.1789）→棄却 [詳細](experiments/EXP-0047.md)
- **EXP-0046** gbm_lag_gasreg（2026-11-12 23:06 JST）: 総合 DEV 0.2364 / OOS 0.2053（ナイーブ 0.3179）→✅候補 ｜ コア DEV 0.0789 / OOS 0.1948（ナイーブ 0.1789）→棄却 [詳細](experiments/EXP-0046.md)
- **EXP-0045** ridge_lag_gasreg（2026-11-12 23:04 JST）: 総合 DEV 0.1665 / OOS 0.1767（ナイーブ 0.3179）→✅候補 ｜ コア DEV 0.0724 / OOS 0.1819（ナイーブ 0.1789）→棄却 [詳細](experiments/EXP-0045.md)
- **EXP-0044** enet_lag_gas（2026-11-12 22:48 JST）: 総合 DEV 0.1649 / OOS 0.1728（ナイーブ 0.3179）→✅候補 ｜ コア DEV 0.0718 / OOS 0.1786（ナイーブ 0.1789）→✅候補 [詳細](experiments/EXP-0044.md)
- **EXP-0043** enet_lag_brent（2026-11-12 22:48 JST）: 総合 DEV 0.2196 / OOS 0.2117（ナイーブ 0.3179）→✅候補 ｜ コア DEV 0.0720 / OOS 0.1836（ナイーブ 0.1789）→棄却 [詳細](experiments/EXP-0043.md)
- **EXP-0042** enet_lag_gasreg（2026-11-12 22:48 JST）: 総合 DEV 0.1669 / OOS 0.1758（ナイーブ 0.3179）→✅候補 ｜ コア DEV 0.0720 / OOS 0.1844（ナイーブ 0.1789）→棄却 [詳細](experiments/EXP-0042.md)
- **EXP-0041** enet_lag（2026-11-12 22:48 JST）: 総合 DEV 0.2830 / OOS 0.2883（ナイーブ 0.3179）→✅候補 ｜ コア DEV 0.0720 / OOS 0.1845（ナイーブ 0.1789）→棄却 [詳細](experiments/EXP-0041.md)
- **EXP-0040** ridge_lag_comp（2026-11-12 22:45 JST）: 総合 DEV 0.2958 / OOS 0.3085（ナイーブ 0.3180）→棄却 ｜ コア DEV 0.0704 / OOS 0.1953（ナイーブ 0.1788）→棄却 [詳細](experiments/EXP-0040.md)
- **EXP-0039** gbm_lag_gas（2026-11-12 22:45 JST）: 総合 DEV 0.2306 / OOS 0.1867（ナイーブ 0.3142）→✅候補 ｜ コア DEV 0.0756 / OOS 0.1952（ナイーブ 0.1768）→棄却 [詳細](experiments/EXP-0039.md)
- **EXP-0038** ridge_lag_gas（2026-11-12 22:43 JST）: 総合 DEV 0.1641 / OOS 0.1735（ナイーブ 0.3142）→✅候補 ｜ コア DEV 0.0716 / OOS 0.1779（ナイーブ 0.1768）→棄却 [詳細](experiments/EXP-0038.md)
- **EXP-0037** enet_all_lag_comp（2026-11-12 22:37 JST）: 総合 DEV 0.1218 / OOS 0.1887（ナイーブ 0.3191）→✅候補 ｜ コア DEV 0.0585 / OOS 0.1910（ナイーブ 0.1810）→棄却 [詳細](experiments/EXP-0037.md)
- **EXP-0036** enet_lag_comp（2026-11-12 22:37 JST）: 総合 DEV 0.2866 / OOS 0.2966（ナイーブ 0.3180）→✅候補 ｜ コア DEV 0.0710 / OOS 0.1872（ナイーブ 0.1788）→棄却 [詳細](experiments/EXP-0036.md)
- **EXP-0035** enet_lag_gas（2026-11-12 22:37 JST）: 総合 DEV 0.1643 / OOS 0.1727（ナイーブ 0.3142）→✅候補 ｜ コア DEV 0.0721 / OOS 0.1769（ナイーブ 0.1768）→棄却 [詳細](experiments/EXP-0035.md)
- **EXP-0034** enet_lag（2026-11-12 22:36 JST）: 総合 DEV 0.2789 / OOS 0.2864（ナイーブ 0.3142）→✅候補 ｜ コア DEV 0.0707 / OOS 0.1911（ナイーブ 0.1768）→棄却 [詳細](experiments/EXP-0034.md)
- **EXP-0033** rf_all_lag（2026-11-12 22:36 JST）: 総合 DEV 0.1379 / OOS 0.2187（ナイーブ 0.3172）→✅候補 ｜ コア DEV 0.0602 / OOS 0.2209（ナイーブ 0.1800）→棄却 [詳細](experiments/EXP-0033.md)
- **EXP-0032** lasso_all_lag（2026-11-12 22:33 JST）: 総合 DEV 0.1194 / OOS 0.2535（ナイーブ 0.3172）→✅候補 ｜ コア DEV 0.0580 / OOS 0.1927（ナイーブ 0.1800）→棄却 [詳細](experiments/EXP-0032.md)
- **EXP-0031** gbm_all_lag（2026-11-12 22:29 JST）: 総合 DEV 0.1703 / OOS 0.2338（ナイーブ 0.3172）→✅候補 ｜ コア DEV 0.0614 / OOS 0.2152（ナイーブ 0.1800）→棄却 [詳細](experiments/EXP-0031.md)
- **EXP-0030** ridge_lag（2026-11-12 22:28 JST）: 総合 DEV 0.2800 / OOS 0.2849（ナイーブ 0.3142）→✅候補 ｜ コア DEV 0.0706 / OOS 0.1910（ナイーブ 0.1768）→棄却 [詳細](experiments/EXP-0030.md)
- **EXP-0029** ridge_all_lag（2026-11-12 22:27 JST）: 総合 DEV 0.1304 / OOS 0.2688（ナイーブ 0.3172）→✅候補 ｜ コア DEV 0.0586 / OOS 0.1993（ナイーブ 0.1800）→棄却 [詳細](experiments/EXP-0029.md)
- **EXP-0028** enet_all_lag（2026-11-12 22:27 JST）: 総合 DEV 0.1202 / OOS 0.1875（ナイーブ 0.3172）→✅候補 ｜ コア DEV 0.0578 / OOS 0.1909（ナイーブ 0.1800）→棄却 [詳細](experiments/EXP-0028.md)
- **EXP-0027** enet_goods（2026-11-12 22:26 JST）: 総合 DEV 0.1705 / OOS 0.2299（ナイーブ 0.3144）→✅候補 ｜ コア DEV 0.0730 / OOS 0.2391（ナイーブ 0.1778）→棄却 [詳細](experiments/EXP-0027.md)
- **EXP-0026** rf_market（2026-11-12 22:26 JST）: 総合 DEV 0.1365 / OOS 0.2293（ナイーブ 0.3144）→✅候補 ｜ コア DEV 0.0614 / OOS 0.2244（ナイーブ 0.1778）→棄却 [詳細](experiments/EXP-0026.md)
- **EXP-0025** lasso_noenergy（2026-11-12 22:23 JST）: 総合 DEV 0.1609 / OOS 0.2654（ナイーブ 0.3172）→✅候補 ｜ コア DEV 0.0595 / OOS 0.2168（ナイーブ 0.1800）→棄却 [詳細](experiments/EXP-0025.md)
- **EXP-0024** pca_ridge_noenergy（2026-11-12 22:15 JST）: 総合 DEV 0.1634 / OOS 0.3384（ナイーブ 0.3172）→棄却 ｜ コア DEV 0.0606 / OOS 0.2255（ナイーブ 0.1800）→棄却 [詳細](experiments/EXP-0024.md)
- **EXP-0023** gbm_market（2026-11-12 22:15 JST）: 総合 DEV 0.1838 / OOS 0.2483（ナイーブ 0.3144）→✅候補 ｜ コア DEV 0.0709 / OOS 0.2301（ナイーブ 0.1778）→棄却 [詳細](experiments/EXP-0023.md)
- **EXP-0022** lasso_slow（2026-11-12 22:13 JST）: 総合 DEV 0.1834 / OOS 0.3151（ナイーブ 0.3172）→✅候補 ｜ コア DEV 0.0606 / OOS 0.2178（ナイーブ 0.1800）→棄却 [詳細](experiments/EXP-0022.md)
- **EXP-0021** gbm_noenergy（2026-11-12 22:08 JST）: 総合 DEV 0.1788 / OOS 0.2980（ナイーブ 0.3172）→✅候補 ｜ コア DEV 0.0645 / OOS 0.2155（ナイーブ 0.1800）→棄却 [詳細](experiments/EXP-0021.md)
- **EXP-0020** rf_goods（2026-11-12 22:07 JST）: 総合 DEV 0.2093 / OOS 0.2471（ナイーブ 0.3144）→✅候補 ｜ コア DEV 0.0746 / OOS 0.2380（ナイーブ 0.1778）→棄却 [詳細](experiments/EXP-0020.md)
- **EXP-0019** enet_slow（2026-11-12 22:03 JST）: 総合 DEV 0.1905 / OOS 0.2854（ナイーブ 0.3172）→✅候補 ｜ コア DEV 0.0610 / OOS 0.2177（ナイーブ 0.1800）→棄却 [詳細](experiments/EXP-0019.md)
- **EXP-0018** rf_noenergy（2026-11-12 21:59 JST）: 総合 DEV 0.1526 / OOS 0.3393（ナイーブ 0.3172）→棄却 ｜ コア DEV 0.0605 / OOS 0.2306（ナイーブ 0.1800）→棄却 [詳細](experiments/EXP-0018.md)
- **EXP-0017** gbm_slow（2026-11-12 21:56 JST）: 総合 DEV 0.2167 / OOS 0.3318（ナイーブ 0.3172）→棄却 ｜ コア DEV 0.0632 / OOS 0.2162（ナイーブ 0.1800）→棄却 [詳細](experiments/EXP-0017.md)
- **EXP-0016** gbm_goods（2026-11-12 21:55 JST）: 総合 DEV 0.2371 / OOS 0.2317（ナイーブ 0.3144）→✅候補 ｜ コア DEV 0.0832 / OOS 0.2294（ナイーブ 0.1778）→棄却 [詳細](experiments/EXP-0016.md)
- **EXP-0015** enet_noenergy（2026-11-12 21:44 JST）: 総合 DEV 0.1616 / OOS 0.2691（ナイーブ 0.3172）→✅候補 ｜ コア DEV 0.0594 / OOS 0.2147（ナイーブ 0.1800）→棄却 [詳細](experiments/EXP-0015.md)
- **EXP-0014** ridge_noenergy（2026-11-12 21:43 JST）: 総合 DEV 0.1607 / OOS 0.4195（ナイーブ 0.3172）→棄却 ｜ コア DEV 0.0597 / OOS 0.2202（ナイーブ 0.1800）→棄却 [詳細](experiments/EXP-0014.md)
- **EXP-0013** ridge_slow（2026-11-12 21:43 JST）: 総合 DEV 0.1857 / OOS 0.6134（ナイーブ 0.3172）→棄却 ｜ コア DEV 0.0596 / OOS 0.2251（ナイーブ 0.1800）→棄却 [詳細](experiments/EXP-0013.md)
- **EXP-0012** ridge_expectations（2026-11-12 21:38 JST）: 総合 DEV 0.2217 / OOS 0.2684（ナイーブ 0.3144）→✅候補 ｜ コア DEV 0.0703 / OOS 0.2287（ナイーブ 0.1778）→棄却 [詳細](experiments/EXP-0012.md)
- **EXP-0011** ridge_energy（2026-11-12 21:38 JST）: 総合 DEV 0.1715 / OOS 0.2429（ナイーブ 0.3142）→✅候補 ｜ コア DEV 0.0734 / OOS 0.2362（ナイーブ 0.1768）→棄却 [詳細](experiments/EXP-0011.md)
- **EXP-0010** ridge_ppi（2026-11-12 21:37 JST）: 総合 DEV 0.2838 / OOS 0.2980（ナイーブ 0.3144）→✅候補 ｜ コア DEV 0.0758 / OOS 0.2331（ナイーブ 0.1778）→棄却 [詳細](experiments/EXP-0010.md)
- **EXP-0009** pca_ridge_all（2026-11-12 21:37 JST）: 総合 DEV 0.1387 / OOS 0.2874（ナイーブ 0.3172）→✅候補 ｜ コア DEV 0.0609 / OOS 0.2215（ナイーブ 0.1800）→棄却 [詳細](experiments/EXP-0009.md)
- **EXP-0008** gbm_all（2026-11-12 21:37 JST）: 総合 DEV 0.1761 / OOS 0.2366（ナイーブ 0.3172）→✅候補 ｜ コア DEV 0.0648 / OOS 0.2151（ナイーブ 0.1800）→棄却 [詳細](experiments/EXP-0008.md)
- **EXP-0007** rf_all（2026-11-12 21:35 JST）: 総合 DEV 0.1376 / OOS 0.2199（ナイーブ 0.3172）→✅候補 ｜ コア DEV 0.0605 / OOS 0.2304（ナイーブ 0.1800）→棄却 [詳細](experiments/EXP-0007.md)
- **EXP-0006** enet_all（2026-11-12 21:33 JST）: 総合 DEV 0.1223 / OOS 0.2055（ナイーブ 0.3172）→✅候補 ｜ コア DEV 0.0595 / OOS 0.2177（ナイーブ 0.1800）→棄却 [詳細](experiments/EXP-0006.md)
- **EXP-0005** lasso_all（2026-11-12 21:32 JST）: 総合 DEV 0.1194 / OOS 0.2535（ナイーブ 0.3172）→✅候補 ｜ コア DEV 0.0596 / OOS 0.2202（ナイーブ 0.1800）→棄却 [詳細](experiments/EXP-0005.md)
- **EXP-0004** ridge_real（2026-11-12 21:32 JST）: 総合 DEV 0.1970 / OOS 0.3435（ナイーブ 0.3172）→棄却 ｜ コア DEV 0.0596 / OOS 0.2301（ナイーブ 0.1800）→棄却 [詳細](experiments/EXP-0004.md)
- **EXP-0003** ridge_market（2026-11-12 21:32 JST）: 総合 DEV 0.1298 / OOS 0.2194（ナイーブ 0.3144）→✅候補 ｜ コア DEV 0.0604 / OOS 0.2255（ナイーブ 0.1778）→棄却 [詳細](experiments/EXP-0003.md)
- **EXP-0002** ridge_goods（2026-11-12 21:32 JST）: 総合 DEV 0.1797 / OOS 0.2247（ナイーブ 0.3144）→✅候補 ｜ コア DEV 0.0740 / OOS 0.2354（ナイーブ 0.1778）→棄却 [詳細](experiments/EXP-0002.md)
- **EXP-0001** ridge_all（2026-11-12 21:32 JST）: 総合 DEV 0.1319 / OOS 0.2825（ナイーブ 0.3172）→✅候補 ｜ コア DEV 0.0596 / OOS 0.2201（ナイーブ 0.1800）→棄却 [詳細](experiments/EXP-0001.md)

---
研究専用です。実運用の判断には使いません。通過した手法がなければ「予測しない（ナイーブ）」が正しい結論です。
