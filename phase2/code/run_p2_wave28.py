"""フェーズ2 第28弾 (PHASE2.md の事前固定どおり)。残差分離フロンティア R2。
  観測可能性監査 + 項目別波の第1弾 (中古車)。
  EXP2-0086 W28_r2_audit : 診断。5項目 (住宅・中古車・その他の財・航空・宿泊)
    の観測可能性監査表 (価格源、ゲート確認の当月値利用可能性、プロキシと
    品目別 CPI の相関、変換の要否、判定)。
  EXP2-0087 W28_used_conv: 財セル = goods ラグ5本 + MH_LAG 3本 +
    used_sa_est__mom (Manheim から変換した CPI 中古車前月比の推定値。
    各対象月 t について t より前の月のみで OLS)。
  EXP2-0088 W28_used_convfull: 財セル = goods ラグ5本 +
    [used_sa_est__mom, used_sa_est__mom_l1, used_sa_est__avg3]
    (MH_LAG 3本を置換)。
対照: EXP2-0020 を同一条件で再生成し、OOS RMSE が公表値 (総合 0.173196 /
  コア 0.174479、n=78) と 1e-9 以内で一致することを確認する。パラメータは
  0020 の選定値を全腕で共用 (総合 alpha 0.01 / l1_ratio 0.5、コア alpha 0.03 /
  l1_ratio 0.2、財セル alpha×0.3)。
評価は DEV2/OOS、aggregate2 + metrics + add_intervals、paired t vs 0020/S3/0027。
財セル自体の OOS RMSE (pred_goods vs cm2_goods) も腕ごとに併記する。
"""
import json, os
import numpy as np
import pandas as pd
from scipy import stats
from run_p2 import add_intervals, metrics
from run_p2_wave2 import DEV as DEV2, OOS as OOS2, LAGS, MH_LAG, GAS, load_frame, fit_pred
from run_p2_wave3 import aggregate2
from run_p2_wave6 import run_arm_ga

BASE = os.path.dirname(os.path.abspath(__file__))
PARAMS_0020 = {"headline": {"alpha": 0.01, "l1_ratio": 0.5},
               "core": {"alpha": 0.03, "l1_ratio": 0.2}}
YCOL = {"headline": "y_p2", "core": "y_p2_core"}
TARGETS = ("headline", "core")
MIN_CONV_TRAIN = 60


def build_used_conversion(F, target="used_cur__mom"):
    """used_sa_est__mom: 各月 t について t より前の月のみで OLS
    (target ~ mh0__mom + mh0__mom_l1 + 定数) をフィットし、t の Manheim 値
    から中古車前月比の推定値を計算する。リークなし (Manheim 当月値は
    ゲート確認済み)。当てはめ目標は現在ビンテージの CUSR0000SETA02 前月比
    (初回公表値 cm2_used は 2011-02 からしかなく 60か月当てはめでは特徴量が
    2016-02 からしか存在せず財セルの学習行が不足するため。PHASE2.md
    第28弾の事前固定の修正を参照)。"""
    d = F[[target, "mh0__mom", "mh0__mom_l1"]].copy()
    est = pd.Series(np.nan, index=F.index)
    nfit = pd.Series(np.nan, index=F.index)
    for t in F.index:
        hist = d.loc[:t].iloc[:-1].dropna()
        if len(hist) < MIN_CONV_TRAIN:
            continue
        X = np.column_stack([np.ones(len(hist)), hist[["mh0__mom", "mh0__mom_l1"]].values])
        beta, *_ = np.linalg.lstsq(X, hist[target].values, rcond=None)
        x0 = F.loc[t, ["mh0__mom", "mh0__mom_l1"]].values
        if not np.isfinite(x0).all():
            continue
        est[t] = float(np.array([1.0, x0[0], x0[1]]) @ beta)
        nfit[t] = len(hist)
    return est, nfit


def run_arm_goods(F, params, origins, goods_feats, gscale=0.3):
    """run_arm_ga と同一だが、財セルの特徴量だけ goods_feats に置き換える。"""
    gp = dict(params); gp["alpha"] = params["alpha"] * gscale
    rows = []
    for o in origins:
        pf = fit_pred(F, [f"food__{l}" for l in LAGS], "cm2_food", o, params)
        pe = fit_pred(F, [f"energy__{l}" for l in LAGS] + GAS, "cm2_energy", o, params)
        pg = fit_pred(F, [f"goods__{l}" for l in LAGS] + goods_feats, "cm2_goods", o, gp)
        ps = fit_pred(F, [f"serv__{l}" for l in LAGS], "cm2_serv", o, params)
        rows.append({"origin": o, "pred_food": pf, "pred_energy": pe,
                     "pred_goods": pg, "pred_serv": ps})
    return pd.DataFrame(rows).set_index("origin")


def goods_cell_rmse(F, preds, origins):
    j = preds.loc[origins].copy()
    j["y"] = F.loc[j.index, "cm2_goods"]
    ok = np.isfinite(j["pred_goods"]) & np.isfinite(j["y"])
    d = j[ok]
    if len(d) == 0:
        return {"rmse": None, "n": 0}
    return {"rmse": float(np.sqrt(np.mean((d["pred_goods"] - d["y"]) ** 2))), "n": int(len(d))}


def paired(a_df, b_df, key):
    a = a_df.set_index("origin") if "origin" in a_df.columns else a_df
    b = b_df.set_index("origin") if "origin" in b_df.columns else b_df
    j = a.join(b, lsuffix="_a", rsuffix="_b").dropna(subset=["y_a", "y_b", "pred_a", "pred_b"])
    d2 = ((j["pred_a"] - j["y_a"]) ** 2 - (j["pred_b"] - j["y_b"]) ** 2).dropna()
    return {key: {"n": int(len(d2)),
                  "mean_sqerr_diff_first_minus_second": float(np.mean(d2)),
                  "t": float(stats.ttest_1samp(d2, 0.0).statistic) if len(d2) > 2 else None}}


def onset_sse_share(df):
    ok = np.isfinite(df["y"]) & np.isfinite(df["pred"]) & np.isfinite(df["y_prev"])
    d = df[ok]
    tot = float(np.sum((d["pred"] - d["y"]) ** 2))
    onset = d[np.abs(d["y"] - d["y_prev"]) >= 0.3]
    on = float(np.sum((onset["pred"] - onset["y"]) ** 2)) if len(onset) else 0.0
    return on / tot if tot > 0 else None


def corr_rmse(a, b):
    """診断用の相関・RMSE (a=プロキシ、b=品目 CPI)。"""
    j = pd.concat([a.rename("a"), b.rename("b")], axis=1).dropna()
    if len(j) < 3:
        return {"corr": None, "rmse": None, "n": int(len(j))}
    err = j["a"] - j["b"]
    return {"corr": float(np.corrcoef(j["a"], j["b"])[0, 1]),
            "rmse": float(np.sqrt(np.mean(err ** 2))),
            "bias": float(np.mean(err)), "n": int(len(j))}


def run_audit(F, A, gate, dev_o, oos_o):
    """EXP2-0086: 観測可能性監査。A は r2_audit_inputs.parquet。"""
    rows = {}

    def item(name, proxy, target, lag_note=""):
        out = {}
        for label, months in (("dev", dev_o), ("oos", oos_o)):
            out[label] = corr_rmse(A.loc[months, proxy], F.loc[months, target])
        out["lag_note"] = lag_note
        rows[name] = out
        return out

    # 住居: ZORI は M-1 の前月比 (zori__mom) が origin 時点で利用可能な最新値
    rows["shelter_zori_mom"] = {
        label: corr_rmse(A.loc[months, "zori__mom"], A.loc[months, "shelter__mom"])
        for label, months in (("dev", dev_o), ("oos", oos_o))}
    rows["shelter_zori_avg3"] = {
        label: corr_rmse(A.loc[months, "zori__avg3"], A.loc[months, "shelter__mom"])
        for label, months in (("dev", dev_o), ("oos", oos_o))}
    rows["shelter_zori_mom_l1"] = {
        label: corr_rmse(A.loc[months, "zori__mom_l1"], A.loc[months, "shelter__mom"])
        for label, months in (("dev", dev_o), ("oos", oos_o))}
    # 中古車: mh0__mom と cm2_used (初回公表値ベース、F にある)
    rows["used_mh0"] = {
        label: corr_rmse(A.loc[months, "mh0__mom"], F.loc[months, "cm2_used"])
        for label, months in (("dev", dev_o), ("oos", oos_o))}
    # その他の財: PPI コア財 (lag1=利用可能、lag0=参考)
    ppi_cg = A["ppi_coregoods__mom"]
    rows["goods_ppi_lag1"] = {
        label: corr_rmse(ppi_cg.shift(1).loc[months], F.loc[months, "cm2_goods"])
        for label, months in (("dev", dev_o), ("oos", oos_o))}
    rows["goods_ppi_lag0_ref"] = {
        label: corr_rmse(ppi_cg.loc[months], F.loc[months, "cm2_goods"])
        for label, months in (("dev", dev_o), ("oos", oos_o))}
    # 航空: PPI 航空 (lag1=利用可能、lag0=参考)
    ppi_air = A["ppi_air__mom"]
    rows["airfare_ppi_lag1"] = {
        label: corr_rmse(ppi_air.shift(1).loc[months], A.loc[months, "airfare__mom"])
        for label, months in (("dev", dev_o), ("oos", oos_o))}
    rows["airfare_ppi_lag0_ref"] = {
        label: corr_rmse(ppi_air.loc[months], A.loc[months, "airfare__mom"])
        for label, months in (("dev", dev_o), ("oos", oos_o))}
    # 宿泊: PPI 宿泊 (lag1=利用可能、lag0=参考)
    ppi_lod = A["ppi_lodging__mom"]
    rows["lodging_ppi_lag1"] = {
        label: corr_rmse(ppi_lod.shift(1).loc[months], A.loc[months, "lodging__mom"])
        for label, months in (("dev", dev_o), ("oos", oos_o))}
    rows["lodging_ppi_lag0_ref"] = {
        label: corr_rmse(ppi_lod.shift(0).loc[months], A.loc[months, "lodging__mom"])
        for label, months in (("dev", dev_o), ("oos", oos_o))}
    # 変換推定の当てはまり (0087 の診断として。ここでは監査の一部として記録)
    rows["used_conv_fit"] = {
        label: corr_rmse(F.loc[months, "used_sa_est__mom"], F.loc[months, "cm2_used"])
        for label, months in (("dev", dev_o), ("oos", oos_o))}
    return {"correlations": rows, "gate": gate}


def main():
    F = load_frame()
    A = pd.read_parquet(os.path.join(BASE, "r2_audit_inputs.parquet"))
    gate = json.load(open(os.path.join(BASE, "r2_audit_gate_report.json")))["gate"]
    gate["zori"] = {"series": "Zillow ZORI", "n": None, "available": 0, "share": 0.0,
                    "note": "M-1 only (documented instances)"}
    # 品目別 CPI (SA、現在ビンテージ) を F に結合 (監査用)
    for c in ["shelter__mom", "airfare__mom", "lodging__mom"]:
        F[c] = A[c]
    months = F.index
    dev_o = [t for t in months if DEV2[0] <= t <= DEV2[1]]
    oos_o = [t for t in months if OOS2[0] <= t <= OOS2[1]]
    w6 = json.load(open(os.path.join(BASE, "results_p2_wave6.json")))["results"]["W6_bu_goodsalpha"]

    # ---------- 変換推定の構築 ----------
    # 現在ビンテージの中古車 (CUSR0000SETA02) を当てはめ目標とする。
    seta02 = pd.read_csv(os.path.join(BASE, "alt_data", "CUSR0000SETA02.csv"))
    seta02.columns = ["date", "value"]
    seta02["date"] = pd.to_datetime(seta02["date"])
    s02 = seta02.set_index("date")["value"].sort_index()
    s02.index = s02.index.to_period("M").to_timestamp()
    F["used_cur__mom"] = (s02 / s02.shift(1) - 1) * 100
    F["used_cur__mom_l1"] = F["used_cur__mom"].shift(1)
    # ビンテージ差の診断: 初回公表値 cm2_used と現在ビンテージ前月比の差
    jv = pd.concat([F["cm2_used"].rename("firstrel"),
                    F["used_cur__mom"].rename("curvint")], axis=1).dropna()
    dv = jv["firstrel"] - jv["curvint"]
    vintage_diff = {"n": int(len(jv)),
                    "rmse": float(np.sqrt(np.mean(dv ** 2))),
                    "mean": float(dv.mean()),
                    "corr": float(np.corrcoef(jv["firstrel"], jv["curvint"])[0, 1]),
                    "firstrel_mom_std": float(jv["firstrel"].std()),
                    "max_abs_diff": float(dv.abs().max())}
    print("vintage diff firstrel vs current:", json.dumps(vintage_diff, ensure_ascii=False), flush=True)
    est, nfit = build_used_conversion(F)
    F["used_sa_est__mom"] = est
    F["used_sa_est__mom_l1"] = est.shift(1)
    F["used_sa_est__avg3"] = est.rolling(3, min_periods=2).mean()
    print(f"used_sa_est: n_fit median {float(nfit.median())}, "
          f"available DEV {int(F.loc[dev_o, 'used_sa_est__mom'].notna().sum())}/{len(dev_o)}, "
          f"OOS {int(F.loc[oos_o, 'used_sa_est__mom'].notna().sum())}/{len(oos_o)}", flush=True)
    assert F.loc[oos_o, "used_sa_est__mom"].notna().all(), "conversion missing in OOS"

    # ---------- 診断 EXP2-0086 ----------
    audit = run_audit(F, A, gate, dev_o, oos_o)
    for k, v in audit["correlations"].items():
        print(f"AUDIT {k}: DEV corr {v['dev']['corr']}, OOS corr {v['oos']['corr']}, "
              f"OOS rmse {v['oos']['rmse']}, n {v['oos']['n']}", flush=True)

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

    arms = {
        "W28_used_conv": MH_LAG + ["used_sa_est__mom"],
        "W28_used_convfull": ["used_sa_est__mom", "used_sa_est__mom_l1", "used_sa_est__avg3"],
    }
    results, paired_all = {}, {}
    for cname, g_feats in arms.items():
        results[cname] = {}
        for target in TARGETS:
            p = PARAMS_0020[target]
            preds = run_arm_goods(F, p, dev_o + oos_o, g_feats)
            dev_df = aggregate2(F, preds.loc[dev_o], target, YCOL[target])
            oos_df = add_intervals(aggregate2(F, preds.loc[oos_o], target, YCOL[target]))
            dm, om = metrics(dev_df), metrics(oos_df)
            assert om["n"] == 78, f"{cname} {target} OOS n={om['n']}, expected 78"
            assert dm["n"] == control[target]["dev"]["n"], \
                f"{cname} {target} DEV n={dm['n']} vs control {control[target]['dev']['n']}"
            om["onset_sse_share"] = onset_sse_share(oos_df)
            cand = bool(dm["rmse"] < dm["naive_rmse"] and om["rmse"] < om["naive_rmse"])
            g_dev = goods_cell_rmse(F, preds, dev_o)
            g_oos = goods_cell_rmse(F, preds, oos_o)
            results[cname][target] = {
                "params": dict(p, goods_alpha_scale=0.3, goods_features=g_feats, min_train=60),
                "dev": dm, "oos": om, "candidate": cand,
                "goods_cell_dev_rmse": g_dev, "goods_cell_oos_rmse": g_oos}
            print(cname, target, "DEV n", dm["n"], "DEV", round(dm["rmse"], 4),
                  "OOS n", om["n"], "OOS", round(om["rmse"], 4),
                  "(naive", round(om["naive_rmse"], 4), ")",
                  "onset", round(om.get("onset_rmse", float("nan")), 4),
                  "goods_cell_OOS", round(g_oos["rmse"], 4) if g_oos["rmse"] else None,
                  "candidate", cand, flush=True)
            oos_df.to_parquet(os.path.join(BASE, f"pred_{cname}_{target}.parquet"))
            paired_all.update(paired(oos_df, ref_0020[target], f"{cname}_vs_0020_{target}"))
            paired_all.update(paired(oos_df, ref_s3[target], f"{cname}_vs_S3_{target}"))
            paired_all.update(paired(oos_df, ref_0027[target], f"{cname}_vs_0027_{target}"))
    # 腕間の paired t (同一対象)
    for target in TARGETS:
        a = pd.read_parquet(os.path.join(BASE, f"pred_W28_used_conv_{target}.parquet"))
        b = pd.read_parquet(os.path.join(BASE, f"pred_W28_used_convfull_{target}.parquet"))
        paired_all.update(paired(a, b, f"conv_vs_convfull_{target}"))

    # 対照の財セル RMSE (比較用)
    control_goods = {}
    for target in TARGETS:
        control_goods[target] = {
            "dev": goods_cell_rmse(F, control[target]["preds"], dev_o),
            "oos": goods_cell_rmse(F, control[target]["preds"], oos_o)}

    json.dump({"results": results, "paired": paired_all,
               "diagnostic_r2_audit": audit,
               "used_conversion_vintage_diff": vintage_diff,
               "control_0020_reproduction": {
                   t: {"dev_rmse": control[t]["dev"]["rmse"], "oos_rmse": control[t]["oos"]["rmse"],
                       "oos_n": control[t]["oos"]["n"],
                       "published_oos_rmse": w6[t]["oos"]["rmse"], "match": True,
                       "goods_cell_dev_rmse": control_goods[t]["dev"],
                       "goods_cell_oos_rmse": control_goods[t]["oos"]}
                   for t in TARGETS}},
              open(os.path.join(BASE, "results_p2_wave28.json"), "w"), indent=1, default=str)
    print("SAVED results_p2_wave28.json")
    print(json.dumps(paired_all, indent=1, default=str))


if __name__ == "__main__":
    main()
