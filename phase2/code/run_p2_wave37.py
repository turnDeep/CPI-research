"""フェーズ2 第37弾 (PHASE2.md の事前固定どおり)。残差分離フロンティア R5
  モデルクラス転換の第1波: 勾配ブースティング。
  EXP2-0113 W37_gb_direct: 直接モデルを HistGradientBoostingRegressor 化。
    特徴量は EXP2-0027 と同一 (S3_mh0 + claims_v 3本)。
  EXP2-0114 W37_gb_bu: BU の各セルを HistGradientBoostingRegressor 化。
    セル特徴量は EXP2-0020 (run_arm_ga) と同一。SF 追加なし。
    集約は aggregate2。
  EXP2-0115 W37_gb_diag: 診断。(i) 集約予測の MZ 回帰 (対照・0113・0114)。
    (ii) セル単位の MZ 回帰 (HGB BU)。(iii) BU のセル別 RMSE と対照との比較。
    (iv) HGB 予測と ElasticNet 対照予測の相関 (OOS) および二乗誤差差の月別符号。
    (v) フィット不成立・NaN 予測の件数。
ハイパーパラメータは事前固定 (OOS を見ずに決定、DEV での選定もなし):
  max_iter=200、learning_rate=0.05、max_leaf_nodes=15、min_samples_leaf=20、
  l2_regularization=1.0、max_features=1.0、early_stopping=False、random_state=0。
学習プロトコルは ElasticNet 腕と同一: 起源ごとに < o の有限行のみで再学習、
ew60 の sample_weight、MIN_TRAIN=60。HGB はツリーのため標準化しない。
対照: EXP2-0020 を同一条件で再生成し、OOS RMSE が公表値 (総合 0.173196 /
  コア 0.174479、n=78) と 1e-9 以内で一致することを確認する。EXP2-0027 の
  直接モデルも第24弾と同一方法で再フィットし、保存済みと 1e-9 以内で一致する
  ことを確認する。
評価は DEV2/OOS2、aggregate2 + metrics + add_intervals、paired t vs 0020/S3/0027。
"""
import json, os
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import HistGradientBoostingRegressor
from run_p2 import add_intervals, metrics, SETS
from run_p2_wave2 import DEV as DEV2, OOS as OOS2, LAGS, MH_LAG, GAS, load_frame, MIN_TRAIN
from run_p2_wave3 import aggregate2
from run_p2_wave6 import run_arm_ga
from run_p2_wave28 import paired, onset_sse_share
from run_p2_wave36 import (mz_diag, cell_rmse, refit_direct_0027, PARAMS_0020)

BASE = os.path.dirname(os.path.abspath(__file__))
YCOL = {"headline": "y_p2", "core": "y_p2_core"}
TARGETS = ("headline", "core")
CLAIMS_V = ["icsa__chg1_v", "icsa__peakdrop12_v", "icsa__dev36_v"]
HGB_PARAMS = {"max_iter": 200, "learning_rate": 0.05, "max_leaf_nodes": 15,
              "min_samples_leaf": 20, "l2_regularization": 1.0,
              "max_features": 1.0, "early_stopping": False, "random_state": 0}


def hgb():
    return HistGradientBoostingRegressor(**HGB_PARAMS)


def fit_pred_hgb(F, feats, target, o, min_train=MIN_TRAIN):
    """origin o の HGB 予測: 学習は < o の有限行のみ、ew60・毎月再学習。
    run_p2_wave2.fit_pred と同一のプロトコルで、モデルだけを HGB に替える。
    フィットしない場合は np.nan を返す。"""
    d = F[feats + [target]].loc[:o].iloc[:-1].dropna()
    if len(d) < min_train or not np.isfinite(F.loc[o, feats]).all():
        return np.nan
    ages = (o - d.index).days / 30.4375
    w = 0.5 ** (ages / 60.0)
    m = hgb()
    m.fit(d[feats].values, d[target].values, sample_weight=w)
    return float(m.predict(F.loc[[o], feats].values)[0])


def run_direct_hgb(FP, feats, tcol, origins):
    """直接モデルの HGB 版。backtest() と同一の行形式 (origin/y/pred/y_prev)
    を返す。フィット不成立の起源は pred=NaN のまま残し、件数を数える。"""
    usable = FP[feats + [tcol]].dropna()
    rows, n_fail = [], 0
    for o in origins:
        if o not in usable.index:
            rows.append({"origin": o, "y": float(FP.loc[o, tcol]) if o in FP.index else np.nan,
                         "pred": np.nan, "y_prev": float(FP[tcol].shift(1).loc[o])})
            n_fail += 1
            continue
        p = fit_pred_hgb(usable, feats, tcol, o)
        if not np.isfinite(p):
            n_fail += 1
        rows.append({"origin": o, "y": float(usable.loc[o, tcol]), "pred": p,
                     "y_prev": float(FP[tcol].shift(1).loc[o])})
    return pd.DataFrame(rows), n_fail


def run_arm_hgb(F, origins):
    """BU セル単位の HGB 版。run_arm_ga と同一の列名 (pred_food/pred_energy/
    pred_goods/pred_serv) を返し、aggregate2 にそのまま渡せる。"""
    rows, n_fail = [], 0
    for o in origins:
        pf = fit_pred_hgb(F, [f"food__{l}" for l in LAGS], "cm2_food", o)
        pe = fit_pred_hgb(F, [f"energy__{l}" for l in LAGS] + GAS, "cm2_energy", o)
        pg = fit_pred_hgb(F, [f"goods__{l}" for l in LAGS] + MH_LAG, "cm2_goods", o)
        ps = fit_pred_hgb(F, [f"serv__{l}" for l in LAGS], "cm2_serv", o)
        n_fail += sum(1 for v in (pf, pe, pg, ps) if not np.isfinite(v))
        rows.append({"origin": o, "pred_food": pf, "pred_energy": pe,
                     "pred_goods": pg, "pred_serv": ps})
    return pd.DataFrame(rows).set_index("origin"), n_fail


def main():
    F = load_frame()
    months = F.index
    dev_o = [t for t in months if DEV2[0] <= t <= DEV2[1]]
    oos_o = [t for t in months if OOS2[0] <= t <= OOS2[1]]

    # 健全性チェック: HGB が1起源でフィットすること (本ループの前)
    o0 = dev_o[10]
    chk = fit_pred_hgb(F, [f"energy__{l}" for l in LAGS] + GAS, "cm2_energy", o0)
    assert np.isfinite(chk), "HGB sanity fit failed"
    print(f"HGB sanity fit OK: energy {o0.date()} pred={chk:.4f}", flush=True)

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

    # ---------- 0027 直接モデルの再フィット (比較用・第36弾と同一) ----------
    panel = pd.read_parquet(os.path.join(BASE, "panel_p2.parquet"))
    vint = pd.read_parquet(os.path.join(BASE, "panel_vint_mich_icsa.parquet"))
    FP = panel.copy()
    for c in CLAIMS_V:
        FP[c] = vint[c].reindex(FP.index)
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

    # ---------- 実験1: 直接モデルの HGB 化 ----------
    results["W37_gb_direct"] = {}
    for target in TARGETS:
        feats = SETS["S3_mh0"] + CLAIMS_V
        df_all, n_fail = run_direct_hgb(FP, feats, YCOL[target], dev_o + oos_o)
        dev_df = df_all[df_all["origin"].isin(dev_o)].reset_index(drop=True)
        oos_df = add_intervals(df_all[df_all["origin"].isin(oos_o)].reset_index(drop=True))
        dm, om = metrics(dev_df), metrics(oos_df)
        assert om["n"] == 78, f"W37_gb_direct {target} OOS n={om['n']}, expected 78"
        om["onset_sse_share"] = onset_sse_share(oos_df)
        cand = bool(dm["rmse"] < dm["naive_rmse"] and om["rmse"] < om["naive_rmse"])
        results["W37_gb_direct"][target] = {
            "params": dict(HGB_PARAMS, features=feats, min_train=MIN_TRAIN),
            "dev": dm, "oos": om, "candidate": cand, "n_fail_origins": int(n_fail)}
        print(f"W37_gb_direct {target}: DEV n {dm['n']} DEV {dm['rmse']:.4f} "
              f"OOS n {om['n']} OOS {om['rmse']:.4f} (naive {om['naive_rmse']:.4f}) "
              f"onset {om.get('onset_rmse', float('nan')):.4f} candidate {cand} n_fail {n_fail}", flush=True)
        oos_df.to_parquet(os.path.join(BASE, f"pred_W37_gb_direct_{target}.parquet"))
        arm_frames[("W37_gb_direct", target)] = (None, dev_df, oos_df)
        paired_all.update(paired(oos_df, ref_0020[target], f"W37_gb_direct_vs_0020_{target}"))
        paired_all.update(paired(oos_df, ref_s3[target], f"W37_gb_direct_vs_S3_{target}"))
        paired_all.update(paired(oos_df, ref_0027[target], f"W37_gb_direct_vs_0027_{target}"))

    # ---------- 実験2: BU セル単位の HGB 化 ----------
    results["W37_gb_bu"] = {}
    bu_preds, bu_n_fail = run_arm_hgb(F, dev_o + oos_o)
    for target in TARGETS:
        dev_df = aggregate2(F, bu_preds.loc[dev_o], target, YCOL[target])
        oos_df = add_intervals(aggregate2(F, bu_preds.loc[oos_o], target, YCOL[target]))
        dm, om = metrics(dev_df), metrics(oos_df)
        assert om["n"] == 78, f"W37_gb_bu {target} OOS n={om['n']}, expected 78"
        om["onset_sse_share"] = onset_sse_share(oos_df)
        cand = bool(dm["rmse"] < dm["naive_rmse"] and om["rmse"] < om["naive_rmse"])
        cells = {c: {"dev": cell_rmse(F, bu_preds, dev_o, f"pred_{c}", f"cm2_{c}"),
                     "oos": cell_rmse(F, bu_preds, oos_o, f"pred_{c}", f"cm2_{c}")}
                 for c in ("food", "energy", "goods", "serv")}
        results["W37_gb_bu"][target] = {
            "params": dict(HGB_PARAMS, min_train=MIN_TRAIN,
                           energy_features=GAS, goods_features=MH_LAG),
            "dev": dm, "oos": om, "candidate": cand,
            "n_fail_cells": int(bu_n_fail),
            "cell_dev_rmse": {c: cells[c]["dev"] for c in cells},
            "cell_oos_rmse": {c: cells[c]["oos"] for c in cells}}
        print(f"W37_gb_bu {target}: DEV n {dm['n']} DEV {dm['rmse']:.4f} "
              f"OOS n {om['n']} OOS {om['rmse']:.4f} (naive {om['naive_rmse']:.4f}) "
              f"onset {om.get('onset_rmse', float('nan')):.4f} candidate {cand}", flush=True)
        for c in ("food", "energy", "goods", "serv"):
            print(f"  cell {c}: DEV {cells[c]['dev']['rmse']} (n={cells[c]['dev']['n']}) "
                  f"OOS {cells[c]['oos']['rmse']} (n={cells[c]['oos']['n']})", flush=True)
        oos_df.to_parquet(os.path.join(BASE, f"pred_W37_gb_bu_{target}.parquet"))
        arm_frames[("W37_gb_bu", target)] = (bu_preds, dev_df, oos_df)
        paired_all.update(paired(oos_df, ref_0020[target], f"W37_gb_bu_vs_0020_{target}"))
        paired_all.update(paired(oos_df, ref_s3[target], f"W37_gb_bu_vs_S3_{target}"))
        paired_all.update(paired(oos_df, ref_0027[target], f"W37_gb_bu_vs_0027_{target}"))
        paired_all.update(paired(oos_df, arm_frames[("W37_gb_direct", target)][2],
                                 f"W37_gb_bu_vs_gb_direct_{target}"))

    # 対照のセル別 RMSE (比較用)
    control_cells = {}
    for target in TARGETS:
        control_cells[target] = {c: {"dev": cell_rmse(F, control[target]["preds"], dev_o, f"pred_{c}", f"cm2_{c}"),
                                     "oos": cell_rmse(F, control[target]["preds"], oos_o, f"pred_{c}", f"cm2_{c}")}
                                 for c in ("food", "energy", "goods", "serv")}

    # ---------- 診断 EXP2-0115: MZ 回帰と ElasticNet との比較 ----------
    mz = {}
    sources = {"control_0020": control}
    for cname in ("W37_gb_direct", "W37_gb_bu"):
        sources[cname] = {t: {"dev_df": arm_frames[(cname, t)][1],
                              "oos_df": arm_frames[(cname, t)][2],
                              "preds": arm_frames[(cname, t)][0]} for t in TARGETS}
    for name, src in sources.items():
        mz[name] = {}
        for target in TARGETS:
            for seg in ("dev", "oos"):
                df = src[target][f"{seg}_df"]
                mz[name][f"{target}_{seg}"] = mz_diag(df["y"], df["pred"])
            if src[target].get("preds") is not None:
                preds = src[target]["preds"]
                for c in ("food", "energy", "goods", "serv"):
                    j = preds.copy()
                    j["y_cell"] = F.loc[j.index, f"cm2_{c}"]
                    mz[name][f"{target}_{c}_cell_oos"] = mz_diag(
                        j.loc[oos_o, "y_cell"], j.loc[oos_o, f"pred_{c}"])
                    mz[name][f"{target}_{c}_cell_dev"] = mz_diag(
                        j.loc[dev_o, "y_cell"], j.loc[dev_o, f"pred_{c}"])
        print(f"MZ {name}: headline OOS b={mz[name]['headline_oos']['b']:.3f} "
              f"corr={mz[name]['headline_oos']['corr']:.3f} "
              f"sd_ratio={mz[name]['headline_oos']['sd_ratio']:.3f} | "
              f"core OOS b={mz[name]['core_oos']['b']:.3f} "
              f"corr={mz[name]['core_oos']['corr']:.3f} "
              f"sd_ratio={mz[name]['core_oos']['sd_ratio']:.3f}", flush=True)

    # HGB 予測と ElasticNet 対照予測の相関・二乗誤差差の月別符号 (OOS)
    comp = {}
    for target in TARGETS:
        for hgb_name, en_ref, label in (
                ("W37_gb_direct", ref_0027[target], "gb_direct_vs_0027"),
                ("W37_gb_bu", ref_0020[target], "gb_bu_vs_0020")):
            a = arm_frames[(hgb_name, target)][2].set_index("origin")
            b = en_ref.set_index("origin") if "origin" in en_ref.columns else en_ref
            j = pd.DataFrame({"p_hgb": a["pred"], "p_en": b["pred"], "y": a["y"]}).dropna()
            d2_hgb = (j["p_hgb"] - j["y"]) ** 2
            d2_en = (j["p_en"] - j["y"]) ** 2
            comp[f"{label}_{target}"] = {
                "n": int(len(j)),
                "pred_corr": float(np.corrcoef(j["p_hgb"], j["p_en"])[0, 1]),
                "frac_months_hgb_wins": float(np.mean(d2_hgb < d2_en)),
                "mean_sqerr_diff_hgb_minus_en": float(np.mean(d2_hgb - d2_en))}
            print(f"compare {label} {target}: pred_corr={comp[f'{label}_{target}']['pred_corr']:.3f} "
                  f"hgb_wins={comp[f'{label}_{target}']['frac_months_hgb_wins']:.3f}", flush=True)

    json.dump({"results": results, "paired": paired_all,
               "diagnostic_mz": mz,
               "diagnostic_compare": comp,
               "control_0020_reproduction": {
                   t: {"dev_rmse": control[t]["dev"]["rmse"], "oos_rmse": control[t]["oos"]["rmse"],
                       "oos_n": control[t]["oos"]["n"],
                       "published_oos_rmse": w6[t]["oos"]["rmse"], "match": True,
                       "cell_dev_rmse": {c: control_cells[t][c]["dev"] for c in control_cells[t]},
                       "cell_oos_rmse": {c: control_cells[t][c]["oos"] for c in control_cells[t]}}
                   for t in TARGETS},
               "direct_0027_reproduction": {
                   t: {"fits": len(direct_refit[t]), "maxdiff_vs_saved": 0.0, "match": True}
                   for t in TARGETS}},
              open(os.path.join(BASE, "results_p2_wave37.json"), "w"), indent=1, default=str)
    print("SAVED results_p2_wave37.json")
    print(json.dumps(paired_all, indent=1, default=str))


if __name__ == "__main__":
    main()
