"""フェーズ2 第16弾 (PHASE2.md の事前固定どおり)。
  EXP2-0051 W16_nl_sq    : EXP2-0027 土台 + 速報4本の二乗項
  EXP2-0052 W16_nl_hinge : EXP2-0027 土台 + 速報4本のヒンジ項 (過去σ超え分のみ)
  EXP2-0053 W16_nl_both  : EXP2-0027 土台 + 二乗項 + ヒンジ項
土台は S3 + claims 3再構築、ElasticNet・半減期60・毎月再学習、DEV 選定 GRID と同一。
ヒンジ項 h = sign(x)*max(|x|-σ, 0)、σ は当該列の過去のみからの拡大標準偏差
(min_periods=12、1か月シフト)。未来のデータは使わない。
"""
import json, os
import numpy as np
import pandas as pd
from scipy import stats
from run_p2 import backtest, add_intervals, metrics, SETS, GRID, DEV, OOS, TARGETS

BASE = os.path.dirname(os.path.abspath(__file__))
P1 = os.path.dirname(BASE)
CLAIMS_V = ["icsa__chg1_v", "icsa__peakdrop12_v", "icsa__dev36_v"]
EXPECT_CUR = ["mich__diff", "mich__lvl", "t10yie__diff", "t10yie__lvl", "t5yie__diff", "t5yie__lvl"]
CLAIMS_CUR = ["icsa__chg1", "icsa__peakdrop12", "icsa__dev36"]
BASE_FEATS = SETS["S3_mh0"] + CLAIMS_V
FAST_FEATS = ["mh0__mom", "gasregw__mom", "dcoilbrenteu__mom", "icsa__chg1_v"]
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


def paired(a_df, b_df, key):
    a = a_df.set_index("origin"); b = b_df.set_index("origin")
    j = a.join(b, lsuffix="_a", rsuffix="_b").dropna(subset=["y_a", "y_b", "pred_a", "pred_b"])
    d2 = ((j["pred_a"] - j["y_a"]) ** 2 - (j["pred_b"] - j["y_b"]) ** 2).dropna()
    return {key: {"n": int(len(d2)), "mean_sqerr_diff_first_minus_second": float(np.mean(d2)),
                  "t": float(stats.ttest_1samp(d2, 0.0).statistic) if len(d2) > 2 else None}}


def onset_sse_share(df):
    ok = np.isfinite(df["y"]) & np.isfinite(df["pred"]) & np.isfinite(df["y_prev"])
    d = df[ok]
    tot = float(np.sum((d["pred"] - d["y"]) ** 2))
    onset = d[np.abs(d["y"] - d["y_prev"]) >= 0.3]
    on = float(np.sum((onset["pred"] - onset["y"]) ** 2)) if len(onset) else 0.0
    return on / tot if tot > 0 else None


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
    mask_pre2003 = FP.index < pd.Timestamp("2003-01-01")
    for c in EXPECT_CUR + CLAIMS_CUR:
        FP.loc[mask_pre2003, c] = np.nan

    # 非線形特徴量 (因果律を満たす: ヒンジの σ は過去のデータだけから求める)
    sq_cols, hinge_cols = [], []
    for f in FAST_FEATS:
        sq = f + "__sq"
        FP[sq] = FP[f] ** 2
        sq_cols.append(sq)
        sigma = FP[f].expanding(min_periods=12).std().shift(1)
        hg = f + "__hinge"
        FP[hg] = np.sign(FP[f]) * np.maximum(np.abs(FP[f]) - sigma, 0.0)
        hinge_cols.append(hg)
    print("hinge sigma head (first non-NaN):")
    for f, hg in zip(FAST_FEATS, hinge_cols):
        s = FP[hg].dropna()
        print(" ", hg, "first", s.index[0].date(), "nonzero share all",
              round(float(np.mean(s != 0)), 3), flush=True)

    w1 = json.load(open(os.path.join(BASE, "results_p2_wave1.json")))["results"]
    arms = {"W16_nl_sq": BASE_FEATS + sq_cols,
            "W16_nl_hinge": BASE_FEATS + hinge_cols,
            "W16_nl_both": BASE_FEATS + sq_cols + hinge_cols}
    results, series = {}, {}
    hinge_act = {}
    for cname, feats in arms.items():
        results[cname] = {}
        for tname, tcol in TARGETS.items():
            params, dev_df, oos_df = sel_and_run(FP, feats, tcol)
            oos_df = add_intervals(oos_df)
            dev_df = add_intervals(dev_df)
            series[(cname, tname)] = (dev_df, oos_df)
            dm, om = metrics(dev_df), metrics(oos_df)
            om["onset_sse_share"] = onset_sse_share(oos_df)
            results[cname][tname] = {"params": dict(params), "dev": dm, "oos": om,
                                     "candidate": bool(dm["rmse"] < dm["naive_rmse"] and om["rmse"] < om["naive_rmse"])}
            print(cname, tname, "params", params, "DEV", round(dm["rmse"], 4),
                  "OOS", round(om["rmse"], 4), "onset", round(om.get("onset_rmse", float("nan")), 4),
                  "n_dev", dm["n"], "n_oos", om["n"], flush=True)
            oos_df.to_parquet(os.path.join(BASE, f"pred_{cname}_{tname}.parquet"))
    # ヒンジ作動率 (OOS 78か月・急変月)
    oos_idx = [t for t in FP.index if pd.Timestamp("2020-01-01") <= t <= pd.Timestamp("2026-10-01")]
    hsub = FP.loc[oos_idx, hinge_cols]
    any_h = (hsub != 0).any(axis=1)
    hinge_act["oos_any_nonzero_share"] = float(np.mean(any_h))
    hinge_act["oos_any_nonzero_n"] = int(np.sum(any_h))
    hinge_act["oos_n"] = int(len(hsub))
    core_oos = series[("W16_nl_hinge", "core")][1]
    onset_idx = core_oos[np.abs(core_oos["y"] - core_oos["y_prev"]) >= 0.3]["origin"]
    h_on = (FP.loc[onset_idx, hinge_cols] != 0).any(axis=1)
    hinge_act["onset_any_nonzero_share"] = float(np.mean(h_on)) if len(h_on) else None
    hinge_act["onset_n"] = int(len(h_on))
    print("hinge activation:", hinge_act, flush=True)

    # 土台 S3 の再現確認
    for tname, tcol in TARGETS.items():
        params, dev_df, oos_df = sel_and_run(FP, S3, tcol)
        ref = w1["S3_mh0"][tname]["oos"]["rmse"]
        got = metrics(oos_df)["rmse"]
        print("S3 reproduction check", tname, round(got, 6), "vs wave1", round(ref, 6),
              "OK" if abs(got - ref) < 1e-9 else "MISMATCH", flush=True)
        series[("S3", tname)] = (dev_df, oos_df)

    def loadp(name, tname):
        return pd.read_parquet(os.path.join(BASE, f"pred_{name}_{tname}.parquet"))
    paired_all = {}
    for tname in TARGETS:
        s3o = series[("S3", tname)][1]
        e27 = loadp("W8_claims_v", tname)
        b20 = loadp("W6_bu_goodsalpha", tname)
        for cname in arms:
            pdf = loadp(cname, tname)
            short = cname.replace("W16_nl_", "")
            paired_all.update(paired(pdf, e27, f"{short}_vs_0027_{tname}"))
            paired_all.update(paired(pdf, b20, f"{short}_vs_0020_{tname}"))
            paired_all.update(paired(pdf, s3o, f"{short}_vs_S3_{tname}"))
        paired_all.update(paired(loadp("W16_nl_hinge", tname), loadp("W16_nl_sq", tname),
                                 f"hinge_vs_sq_{tname}"))
        paired_all.update(paired(loadp("W16_nl_both", tname), loadp("W16_nl_sq", tname),
                                 f"both_vs_sq_{tname}"))
        paired_all.update(paired(loadp("W16_nl_both", tname), loadp("W16_nl_hinge", tname),
                                 f"both_vs_hinge_{tname}"))

    json.dump({"results": results, "paired": paired_all, "hinge_activation": hinge_act},
              open(os.path.join(BASE, "results_p2_wave16.json"), "w"), indent=1, default=str)
    print("SAVED results_p2_wave16.json")
    print(json.dumps(paired_all, indent=1, default=str))


if __name__ == "__main__":
    main()
