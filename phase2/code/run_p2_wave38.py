"""フェーズ2 第38弾 (PHASE2.md の事前固定どおり)。残差分離フロンティア R5
  モデルクラス転換・市場日次データの締切日ブロックの第2波。
  EXP2-0116 W38_ss_direct: 直接モデルを状態空間 (ローカルレベル + 外生変数)
    に置き換える。特徴量は EXP2-0027 と同一 (S3_mh0 + claims_v 3本)。
    statsmodels UnobservedComponents、level="llevel"、trend・seasonal なし、
    maxiter=200、method="lbfgs"、disp=False。外生変数は訓練窓で標準化。
    ew60 の sample_weight は状態空間モデルに非対応のため使わない (事前固定
    に逸脱を明記)。起源ごとに < o の有限行のみで再学習し1期先を予測、
    MIN_TRAIN=60、DEV2/OOS2。
  EXP2-0117 W38_fut_cut: 直接モデル (ElasticNet、0027 と同一パラメータ w8)
    に、日次 WTI の締切日ブロック特徴量 wti_cut__mom / wti_cut__mom3 を追加。
    データは FRED DCOILWTICO 日次 (alt_data/DCOILWTICO.csv、2026-11-14 取得)。
    P(d) は d 以下の直近公表済み値。origin 時点値は origin 日より前の直近値
    (当日の値は締切時点で未公表のため)。DCOILWTICO は先物決済値ではなく
    WTI スポット価格 (フロント限月の原資産) であり、日次原油価格の締切日ブ
    ロックの検証として扱う。
  EXP2-0118 W38_diag: 診断。(i) 集約予測の MZ 回帰 (対照・0116・0117、OOS、
    ddof=0)。(ii) 状態空間腕のフィット失敗件数と失敗起源。(iii) wti_cut 2本
    と y・dcoilbrenteu__mom との相関 (OOS)。(iv) 状態空間予測と ElasticNet
    対照予測の相関 (OOS) および二乗誤差差の月別符号。
対照: EXP2-0020 を同一条件で再生成し、OOS RMSE が公表値 (総合 0.173196 /
  コア 0.174479、n=78) と 1e-9 以内で一致することを確認する。EXP2-0027 の
  直接モデルも第24・36・37弾と同一方法で再フィットし、保存済みと 1e-9 以内
  で一致することを確認する。
評価は DEV2/OOS2、metrics + add_intervals、paired t vs 0020/S3/0027 (共通起源)。
"""
import json, os, warnings
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import ElasticNet
from statsmodels.tsa.statespace.structural import UnobservedComponents
from run_p2 import add_intervals, metrics, SETS
from run_p2_wave2 import DEV as DEV2, OOS as OOS2, LAGS, MH_LAG, GAS, load_frame, fit_pred, MIN_TRAIN
from run_p2_wave3 import aggregate2
from run_p2_wave6 import run_arm_ga
from run_p2_wave28 import paired, onset_sse_share
from run_p2_wave36 import mz_diag, refit_direct_0027, PARAMS_0020

warnings.filterwarnings("ignore")

BASE = os.path.dirname(os.path.abspath(__file__))
YCOL = {"headline": "y_p2", "core": "y_p2_core"}
TARGETS = ("headline", "core")
CLAIMS_V = ["icsa__chg1_v", "icsa__peakdrop12_v", "icsa__dev36_v"]
WTI_FEATS = ["wti_cut__mom", "wti_cut__mom3"]
SS_PARAMS = {"level": "llevel", "maxiter": 200, "method": "lbfgs", "disp": False}


def build_wti_cut_features(months):
    """日次 WTI (FRED DCOILWTICO) から締切日ブロック特徴量を作る。
    P(d) = d 以下の直近公表済み日次値。origin 時点値は origin 日より前の
    直近値 (当日の値は締切 16:00 ET 時点で未公表のため)。
    wti_cut__mom  = 100*ln(P(origin) / P(m-1月末))
    wti_cut__mom3 = 100*ln(P(origin) / P(m-3月末))
    """
    w = pd.read_csv(os.path.join(BASE, "alt_data", "DCOILWTICO.csv"),
                    parse_dates=["observation_date"])
    w = w.rename(columns={"observation_date": "date", "DCOILWTICO": "wti"})
    w = w.dropna(subset=["wti"]).sort_values("date").reset_index(drop=True)
    dates = w["date"].values.astype("datetime64[D]")
    vals = w["wti"].values.astype(float)

    def last_le(d):
        """日付 d 以下の直近値。なければ NaN。"""
        i = np.searchsorted(dates, np.datetime64(d), side="right") - 1
        return float(vals[i]) if i >= 0 else np.nan

    def last_lt(d):
        """日付 d より前の直近値。なければ NaN。"""
        i = np.searchsorted(dates, np.datetime64(d), side="left") - 1
        return float(vals[i]) if i >= 0 else np.nan

    rd = pd.read_csv(os.path.join(BASE, "release_dates2.csv"))
    rd["month"] = pd.to_datetime(rd["month"])
    rd["origin_date"] = pd.to_datetime(rd["origin_date"])
    origin_map = dict(zip(rd["month"], rd["origin_date"]))
    rows = {}
    for m in months:
        odate = origin_map.get(pd.Timestamp(m))
        if odate is None or pd.isna(odate):
            rows[m] = {"wti_cut__mom": np.nan, "wti_cut__mom3": np.nan}
            continue
        p_origin = last_lt(odate.date())
        m1_end = (pd.Timestamp(m) - pd.Timedelta(days=1)).date()
        m3_end = (pd.Timestamp(m) - pd.DateOffset(months=3) - pd.Timedelta(days=1)).date()
        p_m1 = last_le(m1_end)
        p_m3 = last_le(m3_end)
        rows[m] = {
            "wti_cut__mom": 100.0 * np.log(p_origin / p_m1) if np.isfinite([p_origin, p_m1]).all() else np.nan,
            "wti_cut__mom3": 100.0 * np.log(p_origin / p_m3) if np.isfinite([p_origin, p_m3]).all() else np.nan,
        }
    return pd.DataFrame(rows).T


def fit_pred_ss(FP, feats, tcol, o, min_train=MIN_TRAIN):
    """origin o の状態空間予測。失敗時は np.nan を返す。"""
    d = FP[feats + [tcol]].loc[:o].iloc[:-1].dropna()
    if len(d) < min_train or not np.isfinite(FP.loc[o, feats]).all():
        return np.nan
    try:
        sc = StandardScaler().fit(d[feats].values)
        X = sc.transform(d[feats].values)
        xo = sc.transform(FP.loc[[o], feats].values)
        mod = UnobservedComponents(d[tcol].values, level=SS_PARAMS["level"], exog=X)
        res = mod.fit(maxiter=SS_PARAMS["maxiter"], method=SS_PARAMS["method"],
                      disp=SS_PARAMS["disp"])
        fc = res.get_forecast(steps=1, exog=xo)
        p = float(fc.predicted_mean[0])
        return p if np.isfinite(p) else np.nan
    except Exception:
        return np.nan


def run_direct_ss(FP, feats, tcol, origins):
    """直接モデルの状態空間版。backtest() と同一の行形式を返す。"""
    usable = FP[feats + [tcol]].dropna()
    rows, n_fail, fail_origins = [], 0, []
    for o in origins:
        if o not in usable.index:
            rows.append({"origin": o, "y": float(FP.loc[o, tcol]) if o in FP.index else np.nan,
                         "pred": np.nan, "y_prev": float(FP[tcol].shift(1).loc[o])})
            n_fail += 1
            fail_origins.append(str(o.date()))
            continue
        p = fit_pred_ss(usable, feats, tcol, o)
        if not np.isfinite(p):
            n_fail += 1
            fail_origins.append(str(o.date()))
        rows.append({"origin": o, "y": float(usable.loc[o, tcol]), "pred": p,
                     "y_prev": float(FP[tcol].shift(1).loc[o])})
    return pd.DataFrame(rows), n_fail, fail_origins


def run_direct_en(FP, feats, tcol, params, origins):
    """直接モデルの ElasticNet 版 (fit_pred を使用)。"""
    rows, n_fail = [], 0
    for o in origins:
        p = fit_pred(FP, feats, tcol, o, params)
        if not np.isfinite(p):
            n_fail += 1
        rows.append({"origin": o,
                     "y": float(FP.loc[o, tcol]) if o in FP.index else np.nan,
                     "pred": p, "y_prev": float(FP[tcol].shift(1).loc[o])})
    return pd.DataFrame(rows), n_fail


def main():
    F = load_frame()
    months = F.index
    dev_o = [t for t in months if DEV2[0] <= t <= DEV2[1]]
    oos_o = [t for t in months if OOS2[0] <= t <= OOS2[1]]

    # ---------- 日次 WTI 締切日ブロック特徴量の構築 ----------
    wti = build_wti_cut_features(months)
    for c in WTI_FEATS:
        n_dev = int(wti.loc[dev_o, c].notna().sum())
        n_oos = int(wti.loc[oos_o, c].notna().sum())
        print(f"feature {c}: DEV {n_dev}/{len(dev_o)} OOS {n_oos}/{len(oos_o)}", flush=True)
    # 2025-10・2025-11 は y が NaN のため評価対象外。欠落はその2か月に限ること。
    missing_oos = [str(t.date()) for t in oos_o
                   if not np.isfinite(wti.loc[t, "wti_cut__mom"]) and np.isfinite(F.loc[t, "y_p2"])]
    print(f"wti missing in OOS with finite y: {missing_oos}", flush=True)
    assert missing_oos == [], f"unexpected wti gaps in OOS: {missing_oos}"

    # 健全性チェック: 状態空間が1起源でフィットすること (本ループの前)
    panel = pd.read_parquet(os.path.join(BASE, "panel_p2.parquet"))
    vint = pd.read_parquet(os.path.join(BASE, "panel_vint_mich_icsa.parquet"))
    FP = panel.copy()
    for c in CLAIMS_V:
        FP[c] = vint[c].reindex(FP.index)
    o0 = dev_o[10]
    chk = fit_pred_ss(FP, SETS["S3_mh0"] + CLAIMS_V, "y_p2", o0)
    assert np.isfinite(chk), "state-space sanity fit failed"
    print(f"SS sanity fit OK: {o0.date()} pred={chk:.4f}", flush=True)

    w6 = json.load(open(os.path.join(BASE, "results_p2_wave6.json")))["results"]["W6_bu_goodsalpha"]
    w8 = json.load(open(os.path.join(BASE, "results_p2_wave8.json")))["results"]["W8_claims_v"]

    # ---------- 対照: EXP2-0020 の再現 ----------
    control = {}
    for target in TARGETS:
        p = PARAMS_0020[target]
        assert w6[target]["params"] == p, f"params mismatch {target}"
        preds = run_arm_ga(F, p, dev_o + oos_o)
        dev_df = aggregate2(F, preds.loc[dev_o], target, YCOL[target])
        oos_df = add_intervals(aggregate2(F, preds.loc[oos_o], target, YCOL[target]))
        dm, om = metrics(dev_df), metrics(oos_df)
        pub = w6[target]["oos"]["rmse"]
        print(f"control 0020 {target}: DEV {dm['rmse']:.6f} OOS {om['rmse']:.6f} "
              f"(published {pub:.6f}) n={om['n']} "
              f"{'OK' if abs(om['rmse'] - pub) < 1e-9 and om['n'] == 78 else 'MISMATCH'}", flush=True)
        assert abs(om["rmse"] - pub) < 1e-9 and om["n"] == 78, f"EXP2-0020 {target} reproduction failed"
        control[target] = {"preds": preds, "dev_df": dev_df, "oos_df": oos_df,
                           "dev": dm, "oos": om}

    ref_s3 = {t: pd.read_parquet(os.path.join(BASE, f"pred_S3_mh0_{t}.parquet")) for t in TARGETS}
    ref_0027 = {t: pd.read_parquet(os.path.join(BASE, f"pred_W8_claims_v_{t}.parquet")) for t in TARGETS}
    ref_0020 = {t: pd.read_parquet(os.path.join(BASE, f"pred_W6_bu_goodsalpha_{t}.parquet")) for t in TARGETS}

    # ---------- 0027 直接モデルの再フィット (比較用・第36・37弾と同一) ----------
    direct_refit = {}
    for target in TARGETS:
        feats = SETS["S3_mh0"] + CLAIMS_V
        bp = w8[target]["params"]
        preds = refit_direct_0027(FP, feats, YCOL[target], bp, dev_o + oos_o)
        saved = ref_0027[target].set_index("origin")
        common = [o for o in preds if o in saved.index and np.isfinite(saved.loc[o, "pred"])]
        maxdiff = float(np.max([abs(preds[o] - float(saved.loc[o, "pred"])) for o in common])) if common else None
        print(f"direct 0027 refit {target}: fits={len(preds)} OOS repro maxdiff={maxdiff}", flush=True)
        assert maxdiff is not None and maxdiff < 1e-9, f"direct 0027 {target} reproduction failed"
        direct_refit[target] = preds

    results, paired_all = {}, {}
    arm_frames = {}

    # ---------- 実験1: 直接モデルの状態空間化 ----------
    results["W38_ss_direct"] = {}
    for target in TARGETS:
        feats = SETS["S3_mh0"] + CLAIMS_V
        df_all, n_fail, fail_origins = run_direct_ss(FP, feats, YCOL[target], dev_o + oos_o)
        dev_df = df_all[df_all["origin"].isin(dev_o)].reset_index(drop=True)
        oos_df = add_intervals(df_all[df_all["origin"].isin(oos_o)].reset_index(drop=True))
        dm, om = metrics(dev_df), metrics(oos_df)
        assert om["n"] == 78, f"W38_ss_direct {target} OOS n={om['n']}, expected 78"
        om["onset_sse_share"] = onset_sse_share(oos_df)
        cand = bool(dm["rmse"] < dm["naive_rmse"] and om["rmse"] < om["naive_rmse"])
        results["W38_ss_direct"][target] = {
            "params": dict(SS_PARAMS, features=feats, min_train=MIN_TRAIN,
                           sample_weight="none (state-space has no weights)"),
            "dev": dm, "oos": om, "candidate": cand,
            "n_fail_origins": int(n_fail), "fail_origins": fail_origins}
        print(f"W38_ss_direct {target}: DEV n {dm['n']} DEV {dm['rmse']:.4f} "
              f"OOS n {om['n']} OOS {om['rmse']:.4f} (naive {om['naive_rmse']:.4f}) "
              f"onset {om.get('onset_rmse', float('nan')):.4f} candidate {cand} n_fail {n_fail}", flush=True)
        oos_df.to_parquet(os.path.join(BASE, f"pred_W38_ss_direct_{target}.parquet"))
        arm_frames[("W38_ss_direct", target)] = (None, dev_df, oos_df)
        paired_all.update(paired(oos_df, ref_0020[target], f"W38_ss_direct_vs_0020_{target}"))
        paired_all.update(paired(oos_df, ref_s3[target], f"W38_ss_direct_vs_S3_{target}"))
        paired_all.update(paired(oos_df, ref_0027[target], f"W38_ss_direct_vs_0027_{target}"))

    # ---------- 実験2: 日次 WTI 締切日ブロック特徴量の追加 ----------
    FP2 = FP.copy()
    for c in WTI_FEATS:
        FP2[c] = wti[c].reindex(FP2.index)
    results["W38_fut_cut"] = {}
    for target in TARGETS:
        feats = SETS["S3_mh0"] + CLAIMS_V + WTI_FEATS
        bp = w8[target]["params"]
        df_all, n_fail = run_direct_en(FP2, feats, YCOL[target], bp, dev_o + oos_o)
        dev_df = df_all[df_all["origin"].isin(dev_o)].reset_index(drop=True)
        oos_df = add_intervals(df_all[df_all["origin"].isin(oos_o)].reset_index(drop=True))
        dm, om = metrics(dev_df), metrics(oos_df)
        assert om["n"] == 78, f"W38_fut_cut {target} OOS n={om['n']}, expected 78"
        om["onset_sse_share"] = onset_sse_share(oos_df)
        cand = bool(dm["rmse"] < dm["naive_rmse"] and om["rmse"] < om["naive_rmse"])
        results["W38_fut_cut"][target] = {
            "params": dict(bp, features=feats, min_train=MIN_TRAIN),
            "dev": dm, "oos": om, "candidate": cand, "n_fail_origins": int(n_fail)}
        print(f"W38_fut_cut {target}: DEV n {dm['n']} DEV {dm['rmse']:.4f} "
              f"OOS n {om['n']} OOS {om['rmse']:.4f} (naive {om['naive_rmse']:.4f}) "
              f"onset {om.get('onset_rmse', float('nan')):.4f} candidate {cand} n_fail {n_fail}", flush=True)
        oos_df.to_parquet(os.path.join(BASE, f"pred_W38_fut_cut_{target}.parquet"))
        arm_frames[("W38_fut_cut", target)] = (None, dev_df, oos_df)
        paired_all.update(paired(oos_df, ref_0020[target], f"W38_fut_cut_vs_0020_{target}"))
        paired_all.update(paired(oos_df, ref_s3[target], f"W38_fut_cut_vs_S3_{target}"))
        paired_all.update(paired(oos_df, ref_0027[target], f"W38_fut_cut_vs_0027_{target}"))
        paired_all.update(paired(oos_df, arm_frames[("W38_ss_direct", target)][2],
                                 f"W38_fut_cut_vs_ss_direct_{target}"))

    # ---------- 診断 EXP2-0118 ----------
    diag = {"mz": {}, "wti_corr": {}, "ss_vs_en": {}}
    sources = {"control_0020": control}
    for cname in ("W38_ss_direct", "W38_fut_cut"):
        sources[cname] = {t: {"dev_df": arm_frames[(cname, t)][1],
                              "oos_df": arm_frames[(cname, t)][2]} for t in TARGETS}
    for name, src in sources.items():
        diag["mz"][name] = {}
        for target in TARGETS:
            for seg in ("dev", "oos"):
                df = src[target][f"{seg}_df"]
                diag["mz"][name][f"{target}_{seg}"] = mz_diag(df["y"], df["pred"])
        print(f"MZ {name}: headline OOS b={diag['mz'][name]['headline_oos']['b']:.3f} "
              f"corr={diag['mz'][name]['headline_oos']['corr']:.3f} "
              f"core OOS b={diag['mz'][name]['core_oos']['b']:.3f} "
              f"corr={diag['mz'][name]['core_oos']['corr']:.3f}", flush=True)

    # wti_cut と y・月次 Brent との相関 (OOS 起源、n=78)
    for target in TARGETS:
        j = pd.DataFrame({"y": F.loc[oos_o, YCOL[target]],
                          "wti_mom": wti.loc[oos_o, "wti_cut__mom"],
                          "wti_mom3": wti.loc[oos_o, "wti_cut__mom3"],
                          "brent_mom": F.loc[oos_o, "dcoilbrenteu__mom"]}).dropna()
        diag["wti_corr"][target] = {
            "n": int(len(j)),
            "corr_wti_mom_y": float(j["wti_mom"].corr(j["y"])),
            "corr_wti_mom3_y": float(j["wti_mom3"].corr(j["y"])),
            "corr_wti_mom_brent_mom": float(j["wti_mom"].corr(j["brent_mom"])),
            "corr_wti_mom3_brent_mom": float(j["wti_mom3"].corr(j["brent_mom"])),
        }
        print(f"wti_corr {target}: n={len(j)} "
              f"wti_mom~y {diag['wti_corr'][target]['corr_wti_mom_y']:.3f} "
              f"wti_mom3~y {diag['wti_corr'][target]['corr_wti_mom3_y']:.3f} "
              f"wti_mom~brent {diag['wti_corr'][target]['corr_wti_mom_brent_mom']:.3f}", flush=True)

    # 状態空間予測と ElasticNet 対照予測の比較 (OOS)
    for target in TARGETS:
        ss = arm_frames[("W38_ss_direct", target)][2].set_index("origin")
        en = ref_0027[target].set_index("origin")
        j = pd.concat([ss["pred"].rename("ss"), en["pred"].rename("en"),
                       ss["y"].rename("y")], axis=1).dropna()
        se_ss = (j["ss"] - j["y"]) ** 2
        se_en = (j["en"] - j["y"]) ** 2
        diag["ss_vs_en"][target] = {
            "n": int(len(j)),
            "pred_corr": float(j["ss"].corr(j["en"])),
            "ss_win_share": float((se_ss < se_en).mean()),
            "mean_se_diff_ss_minus_en": float((se_ss - se_en).mean()),
        }
        print(f"ss_vs_en {target}: n={len(j)} corr={diag['ss_vs_en'][target]['pred_corr']:.3f} "
              f"ss_win={diag['ss_vs_en'][target]['ss_win_share']:.3f} "
              f"mean_se_diff={diag['ss_vs_en'][target]['mean_se_diff_ss_minus_en']:.5f}", flush=True)

    out = {"results": results, "paired": paired_all, "diagnostic": diag}
    with open(os.path.join(BASE, "results_p2_wave38.json"), "w") as f:
        json.dump(out, f, ensure_ascii=False, indent=1, default=str)
    print("saved results_p2_wave38.json", flush=True)


if __name__ == "__main__":
    main()
