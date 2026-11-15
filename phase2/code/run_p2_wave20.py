"""フェーズ2 第20弾 (PHASE2.md の事前固定どおり)。
打開フロンティア項目2(a): Zillow ZORI 賃貸指数 (入手可能ラグ M-1)。
  EXP2-0062 W20_zori        : S3 + ZORI 3列、GRID 選定 (DEV、MIN_TRAIN=36)
  EXP2-0063 W20_zori_claims : EXP2-0027 (S3+claims) + ZORI 3列、GRID 選定 (DEV、MIN_TRAIN=36)
  EXP2-0064 W20_zori_fixed  : S3 + ZORI 3列、S3 の DEV 選定パラメータを固定 (選定なし)
MIN_TRAIN=36 は本弾のみの事前固定の逸脱 (ZORI 開始 2015-01 のため MIN_TRAIN=60 では
DEV 起源が0件になる)。DEV 実効起源は 2018-04〜2019-12 (n=21)、OOS は 78か月。
対照として S3 を同一 backtest (MIN_TRAIN=36) で再生成し、OOS RMSE が公表値と
完全一致することを確認する (S3 の起源はすべて訓練月数 60 超のため MIN_TRAIN の
違いは結果を変えないはず)。
診断 (候補外): ZORI mom と shelter CPI 前月比 (現行ビンテージ、診断専用) および
コア y との相関を OOS 月で表示するだけ。
"""
import json, os
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import ElasticNet
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from run_p2 import add_intervals, metrics, SETS, GRID, DEV, OOS, TARGETS

BASE = os.path.dirname(os.path.abspath(__file__))
MIN_TRAIN = 36
CLAIMS_V = ["icsa__chg1_v", "icsa__peakdrop12_v", "icsa__dev36_v"]
ZORI = ["zori__mom", "zori__mom_l1", "zori__avg3"]
S3 = SETS["S3_mh0"]
S3_PARAMS = {"headline": {"alpha": 0.03, "l1_ratio": 0.8},
             "core": {"alpha": 0.01, "l1_ratio": 0.8}}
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


def backtest(panel, feats, tcol, params, start, end, min_train=MIN_TRAIN):
    usable = panel[feats + [tcol]].dropna()
    origins = [t for t in usable.index if pd.Timestamp(start) <= t <= pd.Timestamp(end)]
    y_all = panel[tcol]
    rows = []
    for o in origins:
        train = usable[usable.index < o]
        if len(train) < min_train:
            continue
        ages = (o - train.index).days / 30.4375
        w = 0.5 ** (ages / 60.0)
        model = Pipeline([("sc", StandardScaler()),
                          ("m", ElasticNet(alpha=params["alpha"], l1_ratio=params["l1_ratio"],
                                           max_iter=8000))])
        model.fit(train[feats].values, train[tcol].values, m__sample_weight=w)
        pred = float(model.predict(usable.loc[[o], feats].values)[0])
        rows.append({"origin": o, "y": float(usable.loc[o, tcol]), "pred": pred,
                     "y_prev": float(y_all.shift(1).loc[o])})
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


def select_dev(panel, feats, tcol):
    best = None
    for params in GRID:
        df = backtest(panel, feats, tcol, params, *DEV)
        m = metrics(df)
        if best is None or m["rmse"] < best[0]["rmse"]:
            best = (m, params, df)
    return best


def main():
    panel = pd.read_parquet(os.path.join(BASE, "panel_p2.parquet"))
    zori = pd.read_parquet(os.path.join(BASE, "zori_features.parquet"))
    vint = pd.read_parquet(os.path.join(BASE, "panel_vint_mich_icsa.parquet"))
    FP = panel.copy()
    for c in ZORI:
        FP[c] = zori[c].reindex(FP.index)
    for c in CLAIMS_V:
        FP[c] = vint[c].reindex(FP.index)

    # ---- 対照: S3 を同一 backtest で再生成し公表値と一致することを確認 ----
    for tname, tcol in TARGETS.items():
        oos_df = backtest(FP, S3, tcol, S3_PARAMS[tname], *OOS)
        got = metrics(oos_df)["rmse"]
        ref = REF_OOS["S3"][tname]
        print("control S3", tname, "OOS", round(got, 6), "vs published", ref,
              "OK" if abs(got - ref) < 1e-9 else "MISMATCH", flush=True)
        assert abs(got - ref) < 1e-9, f"S3 {tname} reproduction failed"

    arms = {
        "W20_zori": (S3 + ZORI, "grid"),
        "W20_zori_claims": (S3 + CLAIMS_V + ZORI, "grid"),
        "W20_zori_fixed": (S3 + ZORI, "fixed"),
    }
    ref_s3 = {t: pd.read_parquet(os.path.join(BASE, f"pred_S3_mh0_{t}.parquet")) for t in TARGETS}
    ref_0027 = {t: pd.read_parquet(os.path.join(BASE, f"pred_W8_claims_v_{t}.parquet")) for t in TARGETS}
    ref_0020 = {t: pd.read_parquet(os.path.join(BASE, f"pred_W6_bu_goodsalpha_{t}.parquet")) for t in TARGETS}
    results, paired_all = {}, {}

    for cname, (feats, mode) in arms.items():
        results[cname] = {}
        for tname, tcol in TARGETS.items():
            if mode == "grid":
                dev_m, bp, dev_df = select_dev(FP, feats, tcol)
            else:
                bp = S3_PARAMS[tname]
                dev_df = backtest(FP, feats, tcol, bp, *DEV)
                dev_m = metrics(dev_df)
            assert metrics(dev_df)["n"] == 21, f"{cname} {tname} DEV n={metrics(dev_df)['n']}, expected 21"
            oos_df = add_intervals(backtest(FP, feats, tcol, bp, *OOS))
            om = metrics(oos_df)
            assert om["n"] == 78, f"{cname} {tname} OOS n={om['n']}, expected 78"
            om["onset_sse_share"] = onset_sse_share(oos_df)
            results[cname][tname] = {
                "params": dict(bp, features=feats, min_train=MIN_TRAIN),
                "dev": dev_m, "oos": om,
                "candidate": bool(dev_m["rmse"] < dev_m["naive_rmse"]
                                  and om["rmse"] < om["naive_rmse"])}
            print(cname, tname, "params", bp, "DEV n", dev_m["n"], "DEV", round(dev_m["rmse"], 4),
                  "(naive", round(dev_m["naive_rmse"], 4), ")",
                  "OOS n", om["n"], "OOS", round(om["rmse"], 4),
                  "(naive", round(om["naive_rmse"], 4), ")",
                  "onset", round(om.get("onset_rmse", float("nan")), 4),
                  "candidate", results[cname][tname]["candidate"], flush=True)
            oos_df.to_parquet(os.path.join(BASE, f"pred_{cname}_{tname}.parquet"))
            paired_all.update(paired(oos_df, ref_s3[tname], f"{cname}_vs_S3_{tname}"))
            paired_all.update(paired(oos_df, ref_0027[tname], f"{cname}_vs_0027_{tname}"))
            paired_all.update(paired(oos_df, ref_0020[tname], f"{cname}_vs_0020_{tname}"))
    # 腕間の paired t (同一対象)
    for tname in TARGETS:
        a = pd.read_parquet(os.path.join(BASE, f"pred_W20_zori_{tname}.parquet"))
        b = pd.read_parquet(os.path.join(BASE, f"pred_W20_zori_claims_{tname}.parquet"))
        c = pd.read_parquet(os.path.join(BASE, f"pred_W20_zori_fixed_{tname}.parquet"))
        paired_all.update(paired(a, b, f"zori_vs_zori_claims_{tname}"))
        paired_all.update(paired(a, c, f"zori_vs_zori_fixed_{tname}"))

    # ---- 診断 (候補外): ZORI mom と shelter / コア y との相関 (OOS 月のみ) ----
    try:
        sh = pd.read_csv(os.path.join(BASE, "..", "data", "raw", "CUSR0000SAH1.csv"),
                         parse_dates=["observation_date"]).set_index("observation_date")["CUSR0000SAH1"]
        sh_mom = sh.pct_change(1, fill_method=None) * 100
        oos_idx = pd.date_range("2020-01-01", "2026-10-01", freq="MS")
        zj = pd.DataFrame({"zori_mom_avail": zori["zori__mom"], "y_core": panel["y_p2_core"],
                           "y_head": panel["y_p2"], "shelter_mom": sh_mom}).loc[oos_idx].dropna()
        print("diagnostic (OOS months, current-vintage shelter, NOT a feature):")
        print("  n =", len(zj))
        print("  corr zori_mom_avail vs shelter_mom:", round(float(zj["zori_mom_avail"].corr(zj["shelter_mom"])), 3))
        print("  corr zori_mom_avail vs y_core:", round(float(zj["zori_mom_avail"].corr(zj["y_core"])), 3))
        print("  corr zori_mom_avail vs y_head:", round(float(zj["zori_mom_avail"].corr(zj["y_head"])), 3))
        print("  corr shelter_mom vs y_core:", round(float(zj["shelter_mom"].corr(zj["y_core"])), 3))
    except Exception as e:
        print("diagnostic shelter correlation skipped:", e)

    json.dump({"results": results, "paired": paired_all},
              open(os.path.join(BASE, "results_p2_wave20.json"), "w"), indent=1, default=str)
    print("SAVED results_p2_wave20.json")
    print(json.dumps(paired_all, indent=1, default=str))


if __name__ == "__main__":
    main()
