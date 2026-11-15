"""フェーズ2 第15弾 (PHASE2.md の事前固定どおり)。
  EXP2-0048 W15_corr_ridge_all  : EXP2-0027 土台 + 残差 Ridge (全20特徴量)
  EXP2-0049 W15_corr_ridge_fast : EXP2-0027 土台 + 残差 Ridge (速報4特徴量)
  EXP2-0050 W15_corr_bias24     : EXP2-0027 土台 + 直近24か月残差平均
補正は各 origin o について o より前の origin の残差だけから学習する
(2008-01〜2026-10 の連続パス、蓄積残差 24件未満は補正 0)。
土台パラメータは DEV 選定済みで固定 (総合 (0.03, 0.8)・コア (0.01, 0.5))。
"""
import json, os
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import ElasticNet, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from run_p2 import backtest, add_intervals, metrics, SETS, GRID, DEV, OOS, TARGETS, MIN_TRAIN

BASE = os.path.dirname(os.path.abspath(__file__))
P1 = os.path.dirname(BASE)
CLAIMS_V = ["icsa__chg1_v", "icsa__peakdrop12_v", "icsa__dev36_v"]
EXPECT_CUR = ["mich__diff", "mich__lvl", "t10yie__diff", "t10yie__lvl", "t5yie__diff", "t5yie__lvl"]
CLAIMS_CUR = ["icsa__chg1", "icsa__peakdrop12", "icsa__dev36"]
BASE_FEATS = SETS["S3_mh0"] + CLAIMS_V
FAST_FEATS = ["mh0__mom", "gasregw__mom", "dcoilbrenteu__mom", "icsa__chg1_v"]
BASE_PARAMS = {"headline": {"alpha": 0.03, "l1_ratio": 0.8},
               "core": {"alpha": 0.01, "l1_ratio": 0.5}}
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


def corr_backtest(panel, feats, tcol, base_params, corr_kind, corr_feats=None):
    """連続パスで土台予測 + 過去残差だけからの補正を返す (DEV/OOS 分割前)。"""
    usable = panel[feats + [tcol]].dropna()
    y_all = panel[tcol]
    origins = [t for t in usable.index
               if pd.Timestamp("2008-01-01") <= t <= pd.Timestamp("2026-10-01")]
    rows = []
    hist_X, hist_y, hist_pb = [], [], []  # 履歴: 補正特徴量行, 実績, 土台予測
    for o in origins:
        train = usable[usable.index < o]
        if len(train) < MIN_TRAIN:
            continue
        ages = (o - train.index).days / 30.4375
        w = 0.5 ** (ages / 60.0)
        model = Pipeline([("sc", StandardScaler()),
                          ("m", ElasticNet(alpha=base_params["alpha"],
                                           l1_ratio=base_params["l1_ratio"], max_iter=8000))])
        model.fit(train[feats].values, train[tcol].values, m__sample_weight=w)
        pred_base = float(model.predict(usable.loc[[o], feats].values)[0])
        corr = 0.0
        if len(hist_y) >= 24:
            resid = np.array(hist_y) - np.array(hist_pb)
            if corr_kind == "bias24":
                corr = float(np.mean(resid[-24:]))
            else:
                Xh = np.array(hist_X, dtype=float)
                rh = resid
                rm = Pipeline([("sc", StandardScaler()), ("m", Ridge(alpha=1.0))])
                rm.fit(Xh, rh)
                corr = float(rm.predict(usable.loc[[o], corr_feats].values.astype(float))[0])
        y = float(usable.loc[o, tcol])
        rows.append({"origin": o, "y": y, "pred": pred_base + corr, "pred_base": pred_base,
                     "corr": corr, "y_prev": float(y_all.shift(1).loc[o])})
        hist_X.append(usable.loc[o, corr_feats].values.astype(float) if corr_feats else np.zeros(1))
        hist_y.append(y)
        hist_pb.append(pred_base)
    return pd.DataFrame(rows)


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

    w1 = json.load(open(os.path.join(BASE, "results_p2_wave1.json")))["results"]
    arms = {"W15_corr_ridge_all": ("ridge", BASE_FEATS),
            "W15_corr_ridge_fast": ("ridge", FAST_FEATS),
            "W15_corr_bias24": ("bias24", None)}
    series = {}
    results = {}
    for cname, (kind, cfeats) in arms.items():
        results[cname] = {}
        for tname, tcol in TARGETS.items():
            full = corr_backtest(FP, BASE_FEATS, tcol, BASE_PARAMS[tname], kind, cfeats)
            dev_df = full[full["origin"] < pd.Timestamp("2020-01-01")].reset_index(drop=True)
            oos_df = add_intervals(full[full["origin"] >= pd.Timestamp("2020-01-01")].reset_index(drop=True))
            series[(cname, tname)] = (dev_df, oos_df)
            dm, om = metrics(dev_df), metrics(oos_df)
            om["onset_sse_share"] = onset_sse_share(oos_df)
            params = dict(BASE_PARAMS[tname]); params["corr"] = f"{kind}_alpha1.0" if kind == "ridge" else "bias24"
            results[cname][tname] = {"params": params, "dev": dm, "oos": om,
                                     "candidate": bool(dm["rmse"] < dm["naive_rmse"] and om["rmse"] < om["naive_rmse"])}
            print(cname, tname, "DEV", round(dm["rmse"], 4), "OOS", round(om["rmse"], 4),
                  "onset", round(om.get("onset_rmse", float("nan")), 4),
                  "n_dev", dm["n"], "n_oos", om["n"], flush=True)
            oos_df.to_parquet(os.path.join(BASE, f"pred_{cname}_{tname}.parquet"))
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
        p48 = loadp("W15_corr_ridge_all", tname)
        p49 = loadp("W15_corr_ridge_fast", tname)
        p50 = loadp("W15_corr_bias24", tname)
        for pname, pdf in (("ridge_all", p48), ("ridge_fast", p49), ("bias24", p50)):
            paired_all.update(paired(pdf, e27, f"{pname}_vs_0027_{tname}"))
            paired_all.update(paired(pdf, b20, f"{pname}_vs_0020_{tname}"))
            paired_all.update(paired(pdf, s3o, f"{pname}_vs_S3_{tname}"))
        paired_all.update(paired(p49, p48, f"ridge_fast_vs_ridge_all_{tname}"))
        paired_all.update(paired(p50, p48, f"bias24_vs_ridge_all_{tname}"))

    json.dump({"results": results, "paired": paired_all},
              open(os.path.join(BASE, "results_p2_wave15.json"), "w"), indent=1, default=str)
    print("SAVED results_p2_wave15.json")
    print(json.dumps(paired_all, indent=1, default=str))


if __name__ == "__main__":
    main()
