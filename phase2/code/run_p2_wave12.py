"""フェーズ2 第12弾 (PHASE2.md の事前固定どおり)。
フロンティア項目4: claims派生つきラグセットの単体移植の残り (3件)。
  EXP2-0039 W12_slow     : EXP-0342 移植 (slow_lag_claims + Manheim)
  EXP2-0040 W12_noenergy : EXP-0350 移植 (noenergy_lag_claims + Manheim)
  EXP2-0041 W12_ppi      : EXP-0356 移植 (ppi_lag_claims + Manheim)
移植規則は EXP2-0013/0014 および第11弾と同じ。CPIラグ10は初回値版 (panel_p2 の LAG)、
claims 3 は再構築版 (icsa__*_v)、非CPI列はフェーズ1パネルの値を継承
(labor 内の icsa__diff/lvl と mich は _v 版を使わず第11弾と同一規則)、
+ Manheim ラグ3本 (panel_p2 の gd_manheim__mom1/2/avg3)。
S3 の OOS 再現は未改変の panel_p2 で確認してから使う。
"""
import json, os
import numpy as np
import pandas as pd
from scipy import stats
from run_p2 import backtest, add_intervals, metrics, SETS, GRID, DEV, OOS, TARGETS, LAG

BASE = os.path.dirname(os.path.abspath(__file__))
P1 = os.path.dirname(BASE)

PPI = ["ppiaco__mom", "ppiaco__mom3", "wpsfd49207__mom", "wpsfd49207__mom3"]
FOOD = ["pmaizmtusdm__mom", "pmaizmtusdm__mom3", "psoybusdm__mom", "psoybusdm__mom3",
        "pwheamtusdm__mom", "pwheamtusdm__mom3"]
LABOR = ["ces0500000003__mom", "ces0500000003__mom3", "icsa__diff", "icsa__lvl",
         "payems__avg3", "payems__lvl", "unrate__diff", "unrate__lvl"]
DEMAND = ["houst__mom", "houst__mom3", "indpro__mom", "indpro__mom3",
          "permit__mom", "permit__mom3", "rsxfs__mom", "rsxfs__mom3"]
HOUSING = ["csushpisa__mom", "csushpisa__mom3"]
ALT = ["pcepi__mom", "pcepi__mom3"]
MONEY = ["dexuseu__mom", "dexuseu__mom3", "dff__diff", "dff__lvl", "dtwexbgs__mom", "dtwexbgs__mom3",
         "fedfunds__diff", "fedfunds__lvl", "m2sl__mom", "m2sl__mom3", "nfci__diff", "nfci__lvl"]
EXPECT = ["mich__diff", "mich__lvl", "t10yie__diff", "t10yie__lvl", "t5yie__diff", "t5yie__lvl"]
CLAIMS_V = ["icsa__chg1_v", "icsa__peakdrop12_v", "icsa__dev36_v"]
MH = ["gd_manheim__mom1", "gd_manheim__mom2", "gd_manheim__avg3"]
NONCPI = sorted(set(PPI + FOOD + LABOR + DEMAND + HOUSING + ALT + MONEY + EXPECT))


def sel_and_run(FP, feats, tcol):
    best = None
    for params in GRID:
        m = metrics(backtest(FP, feats, tcol, params, *DEV))
        if best is None or m["rmse"] < best[0]["rmse"]:
            best = (m, params)
    dev_df = backtest(FP, feats, tcol, best[1], *DEV)
    oos_df = backtest(FP, feats, tcol, best[1], *OOS)
    return best[1], dev_df, oos_df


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
    for c in NONCPI:
        FP[c] = p1panel[c].reindex(FP.index)
    for c in CLAIMS_V:
        FP[c] = vint[c].reindex(FP.index)
    missing = [c for c in NONCPI + CLAIMS_V + LAG + MH if c not in FP.columns]
    assert not missing, f"missing columns: {missing}"
    # 移植対象の列数を確認 (フェーズ1の n_features + Manheim 3)
    assert len(PPI + FOOD + LABOR + DEMAND + HOUSING + ALT + LAG + CLAIMS_V) == 43, "slow set size"
    assert len(FOOD + PPI + LABOR + DEMAND + HOUSING + MONEY + EXPECT + ALT + LAG + CLAIMS_V) == 61, "noenergy set size"
    assert len(PPI + LAG + CLAIMS_V) == 17, "ppi set size"

    # ---- S3 再現確認 (未改変の panel_p2 で) ----
    w1 = json.load(open(os.path.join(BASE, "results_p2_wave1.json")))["results"]
    s3_oos = {}
    for tname, tcol in TARGETS.items():
        params, dev_df, oos_df = sel_and_run(panel, SETS["S3_mh0"], tcol)
        ref = w1["S3_mh0"][tname]["oos"]["rmse"]
        got = metrics(oos_df)["rmse"]
        print("S3", tname, "params", params, "OOS", round(got, 6), "vs wave1", round(ref, 6),
              "OK" if abs(got - ref) < 1e-9 else "MISMATCH", flush=True)
        assert abs(got - ref) < 1e-9, "S3 reproduction failed"
        s3_oos[tname] = oos_df

    # ---- 比較相手の保存済み予測 ----
    ref0020 = {t: pd.read_parquet(os.path.join(BASE, f"pred_W6_bu_goodsalpha_{t}.parquet")) for t in TARGETS}
    ref0027 = {t: pd.read_parquet(os.path.join(BASE, f"pred_W8_claims_v_{t}.parquet")) for t in TARGETS}

    comps = {"W12_slow": PPI + FOOD + LABOR + DEMAND + HOUSING + ALT + LAG + CLAIMS_V + MH,
             "W12_noenergy": FOOD + PPI + LABOR + DEMAND + HOUSING + MONEY + EXPECT + ALT + LAG + CLAIMS_V + MH,
             "W12_ppi": PPI + LAG + CLAIMS_V + MH}
    for cname, feats in comps.items():
        print(cname, "n_features", len(feats), flush=True)

    results, paired_all = {}, {}
    for cname, feats in comps.items():
        results[cname] = {}
        for tname, tcol in TARGETS.items():
            params, dev_df, oos_df = sel_and_run(FP, feats, tcol)
            oos_i = add_intervals(oos_df)
            dm, om = metrics(dev_df), metrics(oos_i)
            results[cname][tname] = {"params": params, "dev": dm, "oos": om,
                                     "candidate": bool(dm["rmse"] < dm["naive_rmse"] and om["rmse"] < om["naive_rmse"])}
            oos_i.to_parquet(os.path.join(BASE, f"pred_{cname}_{tname}.parquet"))
            print(cname, tname, "params", params, "DEV n", dm["n"], "DEV", round(dm["rmse"], 4),
                  "OOS n", om["n"], "OOS", round(om["rmse"], 4), "naive", round(om["naive_rmse"], 4),
                  "candidate", results[cname][tname]["candidate"], flush=True)
            paired_all.update(paired(oos_i, ref0020[tname], f"{cname}_vs_0020_{tname}"))
            paired_all.update(paired(oos_i, ref0027[tname], f"{cname}_vs_0027_{tname}"))
            paired_all.update(paired(oos_i, s3_oos[tname], f"{cname}_vs_S3_{tname}"))

    out = {"results": results, "paired": paired_all,
           "note": "移植規則は EXP2-0013/0014 および第11弾と同一。CPIラグは初回値版、claims 3 は再構築版 (_v)、非CPI列はフェーズ1パネル値を継承 (labor 内 icsa__diff/lvl と mich は _v 版を使わず)。S3 再現は未改変 panel_p2 で確認。"}
    with open(os.path.join(BASE, "results_p2_wave12.json"), "w") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print("SAVED results_p2_wave12.json")
    print(json.dumps(paired_all, indent=1, default=str))


if __name__ == "__main__":
    main()
