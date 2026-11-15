"""フェーズ2 第19弾 (PHASE2.md の事前固定どおり)。
打開フロンティア項目1の残り: 3者スタッキング (重みは DEV のみで学習)。
  EXP2-0060 W19_stack_nnls : S3 + EXP2-0027 + EXP2-0020、NNLS(切片なし)で
                             DEV 共通起源(n=41)から重みを学習し合計1に正規化
  EXP2-0061 W19_stack_ols  : 同3者、切片付き OLS で DEV 共通起源から重み・切片を学習
OOS での混合比探索は禁止。構成モデルは自身の DEV 選定パラメータを固定して再生成し、
OOS RMSE が公表値と完全一致することを確認してから使う。
"""
import json, os
import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import nnls
from run_p2 import backtest, add_intervals, metrics, SETS, DEV, OOS, TARGETS
from run_p2_wave2 import load_frame, DEV as DEV2, OOS as OOS2
from run_p2_wave3 import aggregate2
from run_p2_wave6 import run_arm_ga, YCOL

BASE = os.path.dirname(os.path.abspath(__file__))
CLAIMS_V = ["icsa__chg1_v", "icsa__peakdrop12_v", "icsa__dev36_v"]
S3 = SETS["S3_mh0"]
PARAMS = {
    "S3": {"headline": {"alpha": 0.03, "l1_ratio": 0.8}, "core": {"alpha": 0.01, "l1_ratio": 0.8}},
    "W8_claims_v": {"headline": {"alpha": 0.03, "l1_ratio": 0.8}, "core": {"alpha": 0.01, "l1_ratio": 0.5}},
    "W6_bu_goodsalpha": {"headline": {"alpha": 0.01, "l1_ratio": 0.5}, "core": {"alpha": 0.03, "l1_ratio": 0.2}},
}
REF_FILES = {"S3": ("results_p2_wave1.json", "S3_mh0"),
             "W8_claims_v": ("results_p2_wave8.json", "W8_claims_v"),
             "W6_bu_goodsalpha": ("results_p2_wave6.json", "W6_bu_goodsalpha")}
MEMBERS = ["S3", "W8_claims_v", "W6_bu_goodsalpha"]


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


def stack_frame(dfs, weights, intercept=0.0):
    """dfs: list of frames with origin/y/pred/y_prev. Common origins only."""
    ps = [d.set_index("origin")["pred"] for d in dfs]
    y = dfs[0].set_index("origin")["y"]
    yp = dfs[0].set_index("origin")["y_prev"]
    P = pd.concat(ps, axis=1).dropna()
    assert (P.index == y.reindex(P.index).index).all()
    pred = intercept + P.values @ np.asarray(weights, dtype=float)
    return pd.DataFrame({"origin": P.index, "y": y.reindex(P.index).values,
                         "pred": pred, "y_prev": yp.reindex(P.index).values})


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
            print(cname, tname, "params", PARAMS[cname][tname], "DEV n", metrics(dev_df)["n"],
                  "DEV", round(metrics(dev_df)["rmse"], 4),
                  "OOS", round(got, 6), "vs published", ref,
                  "OK" if abs(got - ref) < 1e-9 else "MISMATCH", flush=True)
            assert abs(got - ref) < 1e-9, f"{cname} {tname} reproduction failed"
            comp[cname][tname] = (dev_df, oos_df)
    # 0020 (BU) の再生成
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

    # ---- スタッキング: 重みは DEV 共通起源のみで学習 ----
    results, paired_all, weights_all = {}, {}, {}
    ref0020 = {t: pd.read_parquet(os.path.join(BASE, f"pred_W6_bu_goodsalpha_{t}.parquet")) for t in TARGETS}
    ref0027 = {t: pd.read_parquet(os.path.join(BASE, f"pred_W8_claims_v_{t}.parquet")) for t in TARGETS}
    ref0054 = {t: pd.read_parquet(os.path.join(BASE, f"pred_W17_ens_s3_0027_0020_{t}.parquet")) for t in TARGETS}

    for tname in TARGETS:
        dev_frames = [comp[m][tname][0] for m in MEMBERS]
        oos_frames = [comp[m][tname][1] for m in MEMBERS]
        # 共通 DEV 起源 (BU の DEV 予測は 48起源中 41起源のみ有限のため dropna で絞る。
        # 第17弾の等重み 3者アンサンブルの DEV n=41 と一致することを assert する)
        P_dev = pd.concat([d.set_index("origin")["pred"] for d in dev_frames], axis=1).dropna()
        dev_idx = P_dev.index
        print(tname, "common DEV origins (finite preds):", len(dev_idx), flush=True)
        assert len(dev_idx) == 41, f"common DEV n={len(dev_idx)}, expected 41"
        y_dev = dev_frames[0].set_index("origin")["y"].loc[dev_idx]
        assert P_dev.notna().all().all(), "NaN in DEV design matrix"
        # NNLS (切片なし) -> 合計1に正規化
        w_raw, _ = nnls(P_dev.values, y_dev.values)
        assert w_raw.sum() > 0, "NNLS weights sum to zero"
        w_nnls = w_raw / w_raw.sum()
        # OLS (切片付き)
        X = np.column_stack([np.ones(len(dev_idx)), P_dev.values])
        coef, *_ = np.linalg.lstsq(X, y_dev.values, rcond=None)
        intercept_ols, w_ols = float(coef[0]), coef[1:]

        weights_all[tname] = {
            "nnls_raw": [float(x) for x in w_raw], "nnls": [float(x) for x in w_nnls],
            "ols_intercept": intercept_ols, "ols_weights": [float(x) for x in w_ols],
            "dev_n": int(len(dev_idx)),
            "members": MEMBERS,
        }
        print(tname, "NNLS weights:", [round(x, 4) for x in w_nnls],
              "| OLS intercept:", round(intercept_ols, 4),
              "weights:", [round(x, 4) for x in w_ols], flush=True)

        arms = {"W19_stack_nnls": (w_nnls, 0.0), "W19_stack_ols": (w_ols, intercept_ols)}
        for cname, (w, b) in arms.items():
            results.setdefault(cname, {})
            dev_e = stack_frame(dev_frames, w, b)
            oos_e = add_intervals(stack_frame(oos_frames, w, b))
            assert metrics(oos_e)["n"] == 78, f"{cname} {tname} OOS n != 78"
            dm, om = metrics(dev_e), metrics(oos_e)
            om["onset_sse_share"] = onset_sse_share(oos_e)
            results[cname][tname] = {
                "params": {"ensemble": "S3 + W8_claims_v + W6_bu_goodsalpha",
                           "weights": {"members": MEMBERS,
                                       "nnls" if "nnls" in cname else "ols": [float(x) for x in w],
                                       **({"intercept": float(b)} if "ols" in cname else {})}},
                "dev": dm, "oos": om,
                "candidate": bool(dm["rmse"] < dm["naive_rmse"] and om["rmse"] < om["naive_rmse"])}
            print(cname, tname, "DEV n", dm["n"], "DEV", round(dm["rmse"], 4),
                  "(naive", round(dm["naive_rmse"], 4), ")",
                  "OOS n", om["n"], "OOS", round(om["rmse"], 4),
                  "onset", round(om.get("onset_rmse", float("nan")), 4),
                  "candidate", results[cname][tname]["candidate"], flush=True)
            oos_e.to_parquet(os.path.join(BASE, f"pred_{cname}_{tname}.parquet"))
            paired_all.update(paired(oos_e, ref0054[tname], f"{cname}_vs_0054_{tname}"))
            paired_all.update(paired(oos_e, ref0020[tname], f"{cname}_vs_0020_{tname}"))
            paired_all.update(paired(oos_e, ref0027[tname], f"{cname}_vs_0027_{tname}"))
            paired_all.update(paired(oos_e, comp["S3"][tname][1], f"{cname}_vs_S3_{tname}"))
    # 2腕間の paired t
    for tname in TARGETS:
        a = pd.read_parquet(os.path.join(BASE, f"pred_W19_stack_nnls_{tname}.parquet"))
        b = pd.read_parquet(os.path.join(BASE, f"pred_W19_stack_ols_{tname}.parquet"))
        paired_all.update(paired(a, b, f"nnls_vs_ols_{tname}"))

    json.dump({"results": results, "paired": paired_all, "weights": weights_all},
              open(os.path.join(BASE, "results_p2_wave19.json"), "w"), indent=1, default=str)
    print("SAVED results_p2_wave19.json")
    print(json.dumps(paired_all, indent=1, default=str))
    print(json.dumps(weights_all, indent=1, default=str))


if __name__ == "__main__":
    main()
