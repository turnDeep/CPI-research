"""フェーズ2 第8弾 (PHASE2.md の事前固定どおり)。
フロンティア項目1: 期待・claims 列の締切時点ビンテージ再構築と追加効果の分離。
  EXP2-0026 W8_exp_v     : S3 + 再構築した期待 6本
  EXP2-0027 W8_claims_v  : S3 + 再構築した claims 3本
  EXP2-0028 W8_ens_s3_c351v : S3 + 再構築版 c351 の 50:50 (EXP2-0017 の再評価)
  診断 (レジストリ外): S3 + 現行パネル列の期待 / claims (情報追加と再構築の分離用)
土台 S3 は再生成して第1弾の OOS 再現を確認してから使う。
注意: 再構築列は 2003-01 以降のみ存在するため、0026/0027/c351v の学習は
2003-01 から始まる (S3 単体の再生成は 1995 年からで第1弾と同一)。
診断の現行列も比較を揃えるため 2003-01 より前を NaN 化する。
"""
import json, os
import numpy as np
import pandas as pd
from scipy import stats
from run_p2 import backtest, add_intervals, metrics, SETS, GRID, DEV, OOS, TARGETS, LAG

BASE = os.path.dirname(os.path.abspath(__file__))
P1 = os.path.dirname(BASE)
MH = ["gd_manheim__mom1", "gd_manheim__mom2", "gd_manheim__avg3"]
EXPECT_V = ["mich__diff_v", "mich__lvl_v", "t10yie__diff", "t10yie__lvl", "t5yie__diff", "t5yie__lvl"]
CLAIMS_V = ["icsa__chg1_v", "icsa__peakdrop12_v", "icsa__dev36_v"]
EXPECT_CUR = ["mich__diff", "mich__lvl", "t10yie__diff", "t10yie__lvl", "t5yie__diff", "t5yie__lvl"]
CLAIMS_CUR = ["icsa__chg1", "icsa__peakdrop12", "icsa__dev36"]
S3 = SETS["S3_mh0"]

def sel_and_run(FP, feats, tcol):
    best = None
    for params in GRID:
        m = metrics(backtest(FP, feats, tcol, params, *DEV))
        if best is None or m["rmse"] < best[0]["rmse"]:
            best = (m, params)
    dev_df = backtest(FP, feats, tcol, best[1], *DEV)
    oos_df = backtest(FP, feats, tcol, best[1], *OOS)
    return best[1], dev_df, oos_df

def ens_frame(dfs):
    ps = [d.set_index("origin")["pred"] for d in dfs]
    y = dfs[0].set_index("origin")["y"]
    yp = dfs[0].set_index("origin")["y_prev"]
    P = pd.concat(ps, axis=1).dropna()
    return pd.DataFrame({"origin": P.index, "y": y.reindex(P.index).values,
                         "pred": P.mean(axis=1).values, "y_prev": yp.reindex(P.index).values})

def paired(a_df, b_df, key):
    a = a_df.set_index("origin"); b = b_df.set_index("origin")
    j = a.join(b, lsuffix="_a", rsuffix="_b").dropna(subset=["y_a", "y_b", "pred_a", "pred_b"])
    d2 = ((j["pred_a"] - j["y_a"]) ** 2 - (j["pred_b"] - j["y_b"]) ** 2).dropna()
    return {key: {"n": int(len(d2)), "mean_sqerr_diff_first_minus_second": float(np.mean(d2)),
                  "t": float(stats.ttest_1samp(d2, 0.0).statistic) if len(d2) > 2 else None}}

def main():
    panel = pd.read_parquet(os.path.join(BASE, "panel_p2.parquet"))
    p1panel = pd.read_parquet(os.path.join(P1, "data", "panel.parquet"))
    vint = pd.read_parquet(os.path.join(BASE, "panel_vint_mich_icsa.parquet"))
    FP = panel.copy()
    for c in ("mich__diff_v", "mich__lvl_v", "icsa__lvl_v", "icsa__diff_v",
              "icsa__chg1_v", "icsa__peakdrop12_v", "icsa__dev36_v"):
        FP[c] = vint[c].reindex(FP.index)
    for c in EXPECT_CUR + CLAIMS_CUR:
        FP[c] = p1panel[c].reindex(FP.index)
    # 診断の現行列も 2003-01 以降に揃える (再構築列との比較を同じ学習窓にする)
    mask_pre2003 = FP.index < pd.Timestamp("2003-01-01")
    for c in EXPECT_CUR + CLAIMS_CUR:
        FP.loc[mask_pre2003, c] = np.nan

    w1 = json.load(open(os.path.join(BASE, "results_p2_wave1.json")))["results"]
    comps = {"S3": S3,
             "W8_exp_v": S3 + EXPECT_V,
             "W8_claims_v": S3 + CLAIMS_V,
             "W8_c351v": EXPECT_V + LAG + CLAIMS_V + MH,
             "W8_exp_cur_diag": S3 + EXPECT_CUR,
             "W8_claims_cur_diag": S3 + CLAIMS_CUR}
    series = {}
    results = {}
    for cname, feats in comps.items():
        for tname, tcol in TARGETS.items():
            params, dev_df, oos_df = sel_and_run(FP, feats, tcol)
            series[(cname, tname)] = (params, dev_df, oos_df)
            print(cname, tname, "params", params, "DEV", round(metrics(dev_df)["rmse"], 4),
                  "OOS", round(metrics(oos_df)["rmse"], 4), flush=True)
            if cname == "S3":
                ref = w1["S3_mh0"][tname]["oos"]["rmse"]
                got = metrics(oos_df)["rmse"]
                print("  S3 reproduction check:", round(got, 6), "vs wave1", round(ref, 6),
                      "OK" if abs(got - ref) < 1e-9 else "MISMATCH", flush=True)
    for cname in ("W8_exp_v", "W8_claims_v", "W8_c351v"):
        results[cname] = {}
        for tname in TARGETS:
            params, dev_df, oos_df = series[(cname, tname)]
            oos_i = add_intervals(oos_df)
            dm, om = metrics(dev_df), metrics(oos_i)
            results[cname][tname] = {"params": params, "dev": dm, "oos": om,
                                     "candidate": bool(dm["rmse"] < dm["naive_rmse"] and om["rmse"] < om["naive_rmse"])}
            oos_i.to_parquet(os.path.join(BASE, f"pred_{cname}_{tname}.parquet"))
    # 診断 (現行列) も予測を保存するがレジストリ実験ではない
    diag = {}
    for cname in ("W8_exp_cur_diag", "W8_claims_cur_diag"):
        diag[cname] = {}
        for tname in TARGETS:
            params, dev_df, oos_df = series[(cname, tname)]
            oos_i = add_intervals(oos_df)
            dm, om = metrics(dev_df), metrics(oos_i)
            diag[cname][tname] = {"params": params, "dev": dm, "oos": om,
                                  "candidate": bool(dm["rmse"] < dm["naive_rmse"] and om["rmse"] < om["naive_rmse"])}
            oos_i.to_parquet(os.path.join(BASE, f"pred_{cname}_{tname}.parquet"))

    # EXP2-0028: S3 + 再構築版 c351 の 50:50
    paired_all = {}
    results["W8_ens_s3_c351v"] = {}
    for tname in TARGETS:
        dev_e = ens_frame([series[("S3", tname)][1], series[("W8_c351v", tname)][1]])
        oos_e = add_intervals(ens_frame([series[("S3", tname)][2], series[("W8_c351v", tname)][2]]))
        dm, om = metrics(dev_e), metrics(oos_e)
        results["W8_ens_s3_c351v"][tname] = {"params": {"ensemble": "S3 + W8_c351v", "weights": "50:50"},
                                            "dev": dm, "oos": om,
                                            "candidate": bool(dm["rmse"] < dm["naive_rmse"] and om["rmse"] < om["naive_rmse"])}
        oos_e.to_parquet(os.path.join(BASE, f"pred_W8_ens_s3_c351v_{tname}.parquet"))
        print("W8_ens_s3_c351v", tname, "DEV", round(dm["rmse"], 4), "OOS", round(om["rmse"], 4), flush=True)

    def loadp(name, tname):
        return pd.read_parquet(os.path.join(BASE, f"pred_{name}_{tname}.parquet"))
    for tname in TARGETS:
        s3o = series[("S3", tname)][2]
        e26 = loadp("W8_exp_v", tname); e27 = loadp("W8_claims_v", tname)
        e28 = loadp("W8_ens_s3_c351v", tname); c351v = loadp("W8_c351v", tname)
        d26 = loadp("W8_exp_cur_diag", tname); d27 = loadp("W8_claims_cur_diag", tname)
        old17 = loadp("W5_ens_s3_c351", tname); old14 = loadp("W4_c351", tname)
        paired_all.update(paired(e26, s3o, f"exp_v_vs_S3_{tname}"))
        paired_all.update(paired(e27, s3o, f"claims_v_vs_S3_{tname}"))
        paired_all.update(paired(e28, s3o, f"ens_v_vs_S3_{tname}"))
        paired_all.update(paired(e28, old17, f"ens_v_vs_old0017_{tname}"))
        paired_all.update(paired(c351v, old14, f"c351v_vs_old0014_{tname}"))
        paired_all.update(paired(e26, d26, f"exp_v_vs_exp_cur_{tname}"))
        paired_all.update(paired(e27, d27, f"claims_v_vs_claims_cur_{tname}"))
    diff = json.load(open(os.path.join(BASE, "diff_vint_mich_icsa.json")))
    diff_sum = {c: {k: v[k] for k in ("n_both", "n_changed", "max_abs_diff", "mean_abs_diff")}
                for c, v in diff["columns"].items()}
    json.dump({"results": results, "diagnostics": diag, "paired": paired_all,
               "diff_summary": diff_sum,
               "fallback_icsa_months": diff["fallback_icsa_months"]},
              open(os.path.join(BASE, "results_p2_wave8.json"), "w"), indent=1, default=str)
    print("SAVED results_p2_wave8.json")
    print(json.dumps(paired_all, indent=1, default=str))

if __name__ == "__main__":
    main()
