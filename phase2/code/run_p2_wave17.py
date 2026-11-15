"""フェーズ2 第17弾 (PHASE2.md の事前固定どおり)。
フロンティア項目1〜5完了後の残る方向:
  EXP2-0054 W17_ens_s3_0027_0020 : S3 + EXP2-0027 + EXP2-0020 の等重み 3者
  EXP2-0055 W17_nl_clipsq        : EXP2-0027 土台 + 速報4本のクリッピング付き二乗項
  EXP2-0056 W17_nl_clipsq_hinge  : EXP2-0027 土台 + クリッピング付き二乗項 + ヒンジ項
クリッピング: 各速報列 x について過去のみからの拡大分位数 q01/q99
(min_periods=12、1か月シフト) で xc = clip(x, q01, q99)、二乗項 xc^2。
ヒンジ: h = sign(x)*max(|x|-σ, 0)、σ は過去のみからの拡大標準偏差
(min_periods=12、1か月シフト)。未来のデータは使わない。
構成モデルは自身の DEV 選定パラメータを固定して再生成し、OOS が公開値と
完全一致することを確認してからアンサンブルに使う。混合比の探索なし。
"""
import json, os
import numpy as np
import pandas as pd
from scipy import stats
from run_p2 import backtest, add_intervals, metrics, SETS, GRID, DEV, OOS, TARGETS
from run_p2_wave2 import load_frame, DEV as DEV2, OOS as OOS2
from run_p2_wave3 import aggregate2
from run_p2_wave6 import run_arm_ga, YCOL

BASE = os.path.dirname(os.path.abspath(__file__))
P1 = os.path.dirname(BASE)
CLAIMS_V = ["icsa__chg1_v", "icsa__peakdrop12_v", "icsa__dev36_v"]
FAST_FEATS = ["mh0__mom", "gasregw__mom", "dcoilbrenteu__mom", "icsa__chg1_v"]
S3 = SETS["S3_mh0"]
PARAMS = {
    "S3": {"headline": {"alpha": 0.03, "l1_ratio": 0.8}, "core": {"alpha": 0.01, "l1_ratio": 0.8}},
    "W8_claims_v": {"headline": {"alpha": 0.03, "l1_ratio": 0.8}, "core": {"alpha": 0.01, "l1_ratio": 0.5}},
    "W6_bu_goodsalpha": {"headline": {"alpha": 0.01, "l1_ratio": 0.5}, "core": {"alpha": 0.03, "l1_ratio": 0.2}},
}
REF_FILES = {"S3": ("results_p2_wave1.json", "S3_mh0"),
             "W8_claims_v": ("results_p2_wave8.json", "W8_claims_v"),
             "W6_bu_goodsalpha": ("results_p2_wave6.json", "W6_bu_goodsalpha")}


def load_ref_oos():
    ref = {}
    for cname, (fname, key) in REF_FILES.items():
        d = json.load(open(os.path.join(BASE, fname)))["results"][key]
        ref[cname] = {t: d[t]["oos"]["rmse"] for t in TARGETS}
    return ref


REF_OOS = load_ref_oos()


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


def ens_frame(dfs):
    ps = [d.set_index("origin")["pred"] for d in dfs]
    y = dfs[0].set_index("origin")["y"]
    yp = dfs[0].set_index("origin")["y_prev"]
    P = pd.concat(ps, axis=1).dropna()
    return pd.DataFrame({"origin": P.index, "y": y.reindex(P.index).values,
                         "pred": P.mean(axis=1).values, "y_prev": yp.reindex(P.index).values})


def sel_and_run(FP, feats, tcol):
    best = None
    for params in GRID:
        m = metrics(backtest(FP, feats, tcol, params, *DEV))
        if best is None or m["rmse"] < best[0]["rmse"]:
            best = (m, params)
    dev_df = backtest(FP, feats, tcol, best[1], *DEV)
    oos_df = backtest(FP, feats, tcol, best[1], *OOS)
    return best[1], dev_df, oos_df


def main():
    panel = pd.read_parquet(os.path.join(BASE, "panel_p2.parquet"))
    vint = pd.read_parquet(os.path.join(BASE, "panel_vint_mich_icsa.parquet"))
    FP = panel.copy()
    for c in CLAIMS_V:
        FP[c] = vint[c].reindex(FP.index)

    # ---- 構成モデルの再生成 + OOS 再現確認 ----
    comp = {}
    for cname in ("S3", "W8_claims_v"):
        comp[cname] = {}
        feats = S3 if cname == "S3" else S3 + CLAIMS_V
        for tname, tcol in TARGETS.items():
            dev_df = backtest(FP, feats, tcol, PARAMS[cname][tname], *DEV)
            oos_df = backtest(FP, feats, tcol, PARAMS[cname][tname], *OOS)
            got = metrics(oos_df)["rmse"]
            ref = REF_OOS[cname][tname]
            print(cname, tname, "params", PARAMS[cname][tname], "DEV", round(metrics(dev_df)["rmse"], 4),
                  "OOS", round(got, 6), "vs published", ref,
                  "OK" if abs(got - ref) < 1e-9 else "MISMATCH", flush=True)
            assert abs(got - ref) < 1e-9, f"{cname} {tname} reproduction failed"
            comp[cname][tname] = (dev_df, oos_df)
    # 0020 (BU) の再生成: DEV2/OOS2 の origin で run_arm_ga + aggregate2
    F = load_frame()
    months = F.index
    dev2_o = [t for t in months if DEV2[0] <= t <= DEV2[1]]
    oos2_o = [t for t in months if OOS2[0] <= t <= OOS2[1]]
    comp["W6_bu_goodsalpha"] = {}
    for tname in TARGETS:
        p = PARAMS["W6_bu_goodsalpha"][tname]
        dev_df = aggregate2(F, run_arm_ga(F, p, dev2_o), tname, YCOL[tname])
        oos_df = add_intervals(aggregate2(F, run_arm_ga(F, p, oos2_o), tname, YCOL[tname]))
        got = metrics(oos_df)["rmse"]
        ref = REF_OOS["W6_bu_goodsalpha"][tname]
        print("W6_bu_goodsalpha", tname, "params", p, "DEV n", metrics(dev_df)["n"],
              "DEV", round(metrics(dev_df)["rmse"], 4), "OOS", round(got, 6), "vs published", ref,
              "OK" if abs(got - ref) < 1e-9 else "MISMATCH", flush=True)
        assert abs(got - ref) < 1e-9, f"W6_bu_goodsalpha {tname} reproduction failed"
        comp["W6_bu_goodsalpha"][tname] = (dev_df, oos_df)

    # ---- EXP2-0054: 3者アンサンブル ----
    results, paired_all = {}, {}
    ref0020 = {t: pd.read_parquet(os.path.join(BASE, f"pred_W6_bu_goodsalpha_{t}.parquet")) for t in TARGETS}
    ref0027 = {t: pd.read_parquet(os.path.join(BASE, f"pred_W8_claims_v_{t}.parquet")) for t in TARGETS}
    results["W17_ens_s3_0027_0020"] = {}
    for tname in TARGETS:
        members = ["S3", "W8_claims_v", "W6_bu_goodsalpha"]
        dev_e = ens_frame([comp[m][tname][0] for m in members])
        oos_e = add_intervals(ens_frame([comp[m][tname][1] for m in members]))
        dm, om = metrics(dev_e), metrics(oos_e)
        om["onset_sse_share"] = onset_sse_share(oos_e)
        results["W17_ens_s3_0027_0020"][tname] = {
            "params": {"ensemble": "S3 + W8_claims_v + W6_bu_goodsalpha", "weights": "equal 1/3"},
            "dev": dm, "oos": om,
            "candidate": bool(dm["rmse"] < dm["naive_rmse"] and om["rmse"] < om["naive_rmse"])}
        oos_e.to_parquet(os.path.join(BASE, f"pred_W17_ens_s3_0027_0020_{tname}.parquet"))
        print("W17_ens_s3_0027_0020", tname, "DEV n", dm["n"], "DEV", round(dm["rmse"], 4),
              "OOS n", om["n"], "OOS", round(om["rmse"], 4), "onset", round(om.get("onset_rmse", float("nan")), 4),
              "candidate", results["W17_ens_s3_0027_0020"][tname]["candidate"], flush=True)
        paired_all.update(paired(oos_e, ref0020[tname], f"ens3_vs_0020_{tname}"))
        paired_all.update(paired(oos_e, ref0027[tname], f"ens3_vs_0027_{tname}"))
        paired_all.update(paired(oos_e, comp["S3"][tname][1], f"ens3_vs_S3_{tname}"))

    # ---- クリッピング付き二乗項 + ヒンジ項 (因果律を満たす) ----
    clipsq_cols, hinge_cols = [], []
    clip_diag = {}
    for f in FAST_FEATS:
        q01 = FP[f].expanding(min_periods=12).quantile(0.01).shift(1)
        q99 = FP[f].expanding(min_periods=12).quantile(0.99).shift(1)
        xc = FP[f].clip(lower=q01, upper=q99)
        cs = f + "__clipsq"
        FP[cs] = xc ** 2
        clipsq_cols.append(cs)
        sigma = FP[f].expanding(min_periods=12).std().shift(1)
        hg = f + "__hinge"
        FP[hg] = np.sign(FP[f]) * np.maximum(np.abs(FP[f]) - sigma, 0.0)
        hinge_cols.append(hg)
        clip_diag[f] = {"raw_2020_03": float(FP.loc[pd.Timestamp("2020-03-01"), f]),
                        "clipq01_2020_03": float(q01.loc[pd.Timestamp("2020-03-01")]),
                        "clipq99_2020_03": float(q99.loc[pd.Timestamp("2020-03-01")]),
                        "clipped_2020_03": float(xc.loc[pd.Timestamp("2020-03-01")]),
                        "clipsq_2020_03": float(FP.loc[pd.Timestamp("2020-03-01"), cs]),
                        "rawsq_2020_03": float(FP.loc[pd.Timestamp("2020-03-01"), f] ** 2)}
    oos_idx = [t for t in FP.index if pd.Timestamp("2020-01-01") <= t <= pd.Timestamp("2026-10-01")]
    clip_diag["oos_clipsq_max"] = {c: float(FP.loc[oos_idx, c].max()) for c in clipsq_cols}
    clip_diag["oos_rawsq_max"] = {f: float((FP.loc[oos_idx, f] ** 2).max()) for f in FAST_FEATS}
    print("clip diagnostics:", json.dumps(clip_diag, indent=1, default=str), flush=True)

    base_feats = S3 + CLAIMS_V
    arms = {"W17_nl_clipsq": base_feats + clipsq_cols,
            "W17_nl_clipsq_hinge": base_feats + clipsq_cols + hinge_cols}
    for cname, feats in arms.items():
        results[cname] = {}
        for tname, tcol in TARGETS.items():
            params, dev_df, oos_df = sel_and_run(FP, feats, tcol)
            oos_df = add_intervals(oos_df)
            dev_df = add_intervals(dev_df)
            dm, om = metrics(dev_df), metrics(oos_df)
            om["onset_sse_share"] = onset_sse_share(oos_df)
            results[cname][tname] = {"params": dict(params), "dev": dm, "oos": om,
                                     "candidate": bool(dm["rmse"] < dm["naive_rmse"] and om["rmse"] < om["naive_rmse"])}
            print(cname, tname, "params", params, "DEV", round(dm["rmse"], 4),
                  "OOS", round(om["rmse"], 4), "onset", round(om.get("onset_rmse", float("nan")), 4),
                  "n_dev", dm["n"], "n_oos", om["n"], flush=True)
            oos_df.to_parquet(os.path.join(BASE, f"pred_{cname}_{tname}.parquet"))
            paired_all.update(paired(oos_df, ref0027[tname], f"{cname}_vs_0027_{tname}"))
            paired_all.update(paired(oos_df, ref0020[tname], f"{cname}_vs_0020_{tname}"))
            paired_all.update(paired(oos_df, comp["S3"][tname][1], f"{cname}_vs_S3_{tname}"))
    # 生の二乗項 (第16弾) との対比
    for tname in TARGETS:
        raw_sq = pd.read_parquet(os.path.join(BASE, f"pred_W16_nl_sq_{tname}.parquet"))
        paired_all.update(paired(pd.read_parquet(os.path.join(BASE, f"pred_W17_nl_clipsq_{tname}.parquet")),
                                 raw_sq, f"clipsq_vs_rawsq_{tname}"))
        paired_all.update(paired(pd.read_parquet(os.path.join(BASE, f"pred_W17_nl_clipsq_hinge_{tname}.parquet")),
                                 pd.read_parquet(os.path.join(BASE, f"pred_W17_nl_clipsq_{tname}.parquet")),
                                 f"clipsq_hinge_vs_clipsq_{tname}"))

    json.dump({"results": results, "paired": paired_all, "clip_diagnostics": clip_diag},
              open(os.path.join(BASE, "results_p2_wave17.json"), "w"), indent=1, default=str)
    print("SAVED results_p2_wave17.json")
    print(json.dumps(paired_all, indent=1, default=str))


if __name__ == "__main__":
    main()
