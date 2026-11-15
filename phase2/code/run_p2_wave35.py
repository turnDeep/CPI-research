"""フェーズ2 第35弾 (PHASE2.md の事前固定どおり)。残差分離フロンティア R3。
  同じ入力での比較の第2弾。第34弾で留保した2候補を1波で切り分ける。
  EXP2-0107 W35_cellmz: セル単位の MZ 再キャリブレーション (過去起源の MZ 回帰、
    min 24 起源) を対照 0020 のセル別予測に適用し、aggregate2 で集約。
    事前診断 (保存済み cell_bu0020、集約 pred は保存済みと最大差 0.0 で一致) では
    OOS セル MZ b は food 0.888 / energy 0.980 / goods 0.728 / serv 0.779
    (総合)、goods 0.744 / serv 0.799 (コア) で、全 OOS で当てはめた静的
    再キャリブレーションの上限は総合 0.1742・コア 0.1744 と改善しなかった。
    不発の可能性が高いことを事前に記録したうえで、rolling 版を正式に測る。
  EXP2-0108 W35_noavg12: avg12 除外の構造変更。総合は BU のセルモデルから
    avg12 列を外す (LAGS を lag1/lag2/avg3/avg6 に)。コアは直接モデル 0027 の
    特徴量から cpiaucsl__avg12・cpilfesl__avg12 を外す (17列→15列)。
  EXP2-0109 W35_cellmz_diag: 診断。事前診断の記録、rolling セル MZ の b・a の
    OOS 軌跡、noavg12 コア直接モデルの係数棚卸しと 0027 との比較、
    0107・0108 の集約予測の MZ 回帰 (ddof=0)。
対照: EXP2-0020 を同一条件で再生成し、OOS RMSE が公表値 (総合 0.173196 /
  コア 0.174479、n=78) と 1e-9 以内で一致することを確認する。コアの基底予測
  EXP2-0027 は第24弾と同一方法で DEV2+OOS2 起源に再フィットし、OOS 部分が
  保存済み pred_W8_claims_v_core.parquet と 1e-9 以内で一致し、OOS RMSE が
  公表値 0.149723 (n=78) と一致することを確認する。
補正は過去起源のみから計算し、未来の情報は使わない。履歴が不足する起源
  (cellmz: 過去起源が24未満) では補正なし。
評価は DEV2/OOS、metrics + add_intervals、paired t vs 0020/S3/0027 + 腕間。
"""
import json, os
import numpy as np
import pandas as pd
from run_p2 import add_intervals, metrics, SETS, TARGETS
from run_p2_wave2 import DEV as DEV2, OOS as OOS2, MIN_TRAIN, load_frame, fit_pred, LAGS, GAS, MH_LAG
from run_p2_wave3 import aggregate2
from run_p2_wave6 import run_arm_ga
from run_p2_wave24 import CLAIMS_V
from run_p2_wave28 import paired, onset_sse_share
from run_p2_wave34 import refit_direct, mz_diag

BASE = os.path.dirname(os.path.abspath(__file__))
PARAMS_0020 = {"headline": {"alpha": 0.01, "l1_ratio": 0.5},
               "core": {"alpha": 0.03, "l1_ratio": 0.2}}
YCOL = {"headline": "y_p2", "core": "y_p2_core"}
TARGETS2 = ("headline", "core")
LAGS4 = ["lag1", "lag2", "avg3", "avg6"]
CELLMZ_MIN = 24
CELLS = {"headline": ["food", "energy", "goods", "serv"],
         "core": ["goods", "serv"]}
# 事前診断 (第35弾の事前固定に記録した値。保存済み cell_bu0020_* から計算、
# 集約 pred は保存済み pred_W6_bu_goodsalpha と最大差 0.0 で一致を確認済み)
PREDIAG = {
    "headline": {
        "food": {"b": 0.888, "a": 0.072, "corr": 0.620, "sd_ratio": 0.699, "cell_rmse": 0.2689, "weight_mean": 0.162, "n": 78},
        "energy": {"b": 0.980, "a": -0.031, "corr": 0.919, "sd_ratio": 0.937, "cell_rmse": 1.3300, "weight_mean": 0.077, "n": 78},
        "goods": {"b": 0.728, "a": 0.073, "corr": 0.652, "sd_ratio": 0.895, "cell_rmse": 0.4143, "weight_mean": 0.200, "n": 78},
        "serv": {"b": 0.779, "a": 0.081, "corr": 0.555, "sd_ratio": 0.712, "cell_rmse": 0.1660, "weight_mean": 0.561, "n": 78}},
    "core": {
        "goods": {"b": 0.744, "a": 0.071, "corr": 0.657, "sd_ratio": 0.883, "cell_rmse": 0.4097, "weight_mean": 0.253, "n": 78},
        "serv": {"b": 0.799, "a": 0.074, "corr": 0.552, "sd_ratio": 0.691, "cell_rmse": 0.1658, "weight_mean": 0.747, "n": 78}},
    "static_recalibrated_aggregate_oos_rmse": {"headline": 0.1742, "core": 0.1744},
    "note": "静的再キャリブレーションは全 OOS で当てはめた b・a を使う in-sample の上限 (診断のみ、候補ではない)。"
}


def run_arm_ga_noavg12(F, params, origins, gscale=0.3):
    """run_arm_ga (第6弾) の avg12 除外版。LAGS を LAGS4 にした以外は同一。"""
    gp = dict(params); gp["alpha"] = params["alpha"] * gscale
    rows = []
    for o in origins:
        pf = fit_pred(F, [f"food__{l}" for l in LAGS4], "cm2_food", o, params)
        pe = fit_pred(F, [f"energy__{l}" for l in LAGS4] + GAS, "cm2_energy", o, params)
        pg = fit_pred(F, [f"goods__{l}" for l in LAGS4] + MH_LAG, "cm2_goods", o, gp)
        ps = fit_pred(F, [f"serv__{l}" for l in LAGS4], "cm2_serv", o, params)
        rows.append({"origin": o, "pred_food": pf, "pred_energy": pe,
                     "pred_goods": pg, "pred_serv": ps})
    return pd.DataFrame(rows).set_index("origin")


def apply_cellmz(F, preds, target, min_n=CELLMZ_MIN):
    """セル単位の MZ 再キャリブレーション。起源 o ごとにセル c の過去起源
    (o' < o) の (セル実績、セル予測) で MZ 回帰 (ddof=0) を当てはめ、
    pred_c'(o) = a + b・pred_c(o) とする。過去起源が min_n 未満、または
    pred の分散が 0 の場合は補正なし。"""
    cells = CELLS[target]
    idx = preds.index.sort_values()
    out = preds.loc[idx].copy()
    traj = {c: {"a": [], "b": [], "n_past": [], "origin": []} for c in cells}
    for o in idx:
        past_idx = idx[idx < o]
        for c in cells:
            ycol_c, pcol_c = f"cm2_{c}", f"pred_{c}"
            yv = F.loc[past_idx, ycol_c]
            pv = preds.loc[past_idx, pcol_c]
            ok = np.isfinite(yv) & np.isfinite(pv)
            n_past = int(ok.sum())
            a = b = np.nan
            if n_past >= min_n and pv[ok].std() != 0:
                b = float(np.cov(pv[ok], yv[ok], ddof=0)[0, 1] / np.var(pv[ok], ddof=0))
                a = float(yv[ok].mean() - b * pv[ok].mean())
                if np.isfinite(out.loc[o, pcol_c]):
                    out.loc[o, pcol_c] = a + b * out.loc[o, pcol_c]
            traj[c]["a"].append(a); traj[c]["b"].append(b)
            traj[c]["n_past"].append(n_past); traj[c]["origin"].append(o)
    return out, traj


def eval_agg(F, preds, target, dev_o, oos_o):
    """集約予測 (aggregate2) の DEV/OOS 評価。metrics + add_intervals (OOS)
    + onset SSE 寄与。"""
    dev_df = aggregate2(F, preds.loc[[o for o in dev_o if o in preds.index]], target, YCOL[target])
    oos_df = add_intervals(aggregate2(F, preds.loc[[o for o in oos_o if o in preds.index]], target, YCOL[target]))
    dm, om = metrics(dev_df), metrics(oos_df)
    om["onset_sse_share"] = onset_sse_share(oos_df)
    return {"dev": dm, "oos": om, "dev_df": dev_df, "oos_df": oos_df}


def eval_direct_df(df, dev_o, oos_o):
    """直接予測フレーム (origin/y/pred/y_prev) の DEV/OOS 評価。"""
    d = df.set_index("origin")
    dev_df = d.loc[[o for o in dev_o if o in d.index]].reset_index()
    oos_df = add_intervals(d.loc[[o for o in oos_o if o in d.index]].reset_index())
    dm, om = metrics(dev_df), metrics(oos_df)
    om["onset_sse_share"] = onset_sse_share(oos_df)
    return {"dev": dm, "oos": om, "dev_df": dev_df, "oos_df": oos_df}


def main():
    F = load_frame()
    months = F.index
    dev_o = [t for t in months if DEV2[0] <= t <= DEV2[1]]
    oos_o = [t for t in months if OOS2[0] <= t <= OOS2[1]]
    all_o = dev_o + oos_o
    w6 = json.load(open(os.path.join(BASE, "results_p2_wave6.json")))["results"]["W6_bu_goodsalpha"]
    w8 = json.load(open(os.path.join(BASE, "results_p2_wave8.json")))["results"]["W8_claims_v"]
    w1 = json.load(open(os.path.join(BASE, "results_p2_wave1.json")))["results"]["S3_mh0"]

    # ---------- 対照: EXP2-0020 の再現 ----------
    control = {}
    for target in TARGETS2:
        p = PARAMS_0020[target]
        assert w6[target]["params"] == p, f"params mismatch {target}"
        preds = run_arm_ga(F, p, all_o)
        ev = eval_agg(F, preds, target, dev_o, oos_o)
        dm, om = ev["dev"], ev["oos"]
        pub = w6[target]["oos"]["rmse"]
        print(f"control 0020 {target}: DEV {dm['rmse']:.6f} OOS {om['rmse']:.6f} "
              f"(published {pub:.6f}) n={om['n']} "
              f"{'OK' if abs(om['rmse'] - pub) < 1e-9 and om['n'] == 78 else 'MISMATCH'}", flush=True)
        assert abs(om["rmse"] - pub) < 1e-9 and om["n"] == 78, f"EXP2-0020 {target} reproduction failed"
        control[target] = {"preds": preds, "dev_df": ev["dev_df"], "oos_df": ev["oos_df"],
                           "dev": dm, "oos": om}

    # ---------- コアの基底予測: EXP2-0027 / S3 の再フィット (DEV2+OOS2) ----------
    panel = pd.read_parquet(os.path.join(BASE, "panel_p2.parquet"))
    vint = pd.read_parquet(os.path.join(BASE, "panel_vint_mich_icsa.parquet"))
    FP = panel.copy()
    for c in CLAIMS_V:
        FP[c] = vint[c].reindex(FP.index)
    direct_fits = {}
    for mname, (feats, wres) in (("0027", (SETS["S3_mh0"] + CLAIMS_V, w8)),
                                 ("S3", (SETS["S3_mh0"], w1))):
        direct_fits[mname] = {}
        for tname, tcol in TARGETS.items():
            bp = wres[tname]["params"]
            df, coefs = refit_direct(FP, feats, tcol, bp, all_o)
            direct_fits[mname][tname] = {"df": df, "coefs": coefs, "feats": feats}
            print(f"refit {mname} {tname}: origins={len(df)} params={bp}", flush=True)
    saved_0027_core = pd.read_parquet(os.path.join(BASE, "pred_W8_claims_v_core.parquet")).set_index("origin")
    df27c = direct_fits["0027"]["core"]["df"].set_index("origin")
    common = [o for o in df27c.index if o in saved_0027_core.index
              and np.isfinite(saved_0027_core.loc[o, "pred"])]
    maxdiff = float(np.max([abs(df27c.loc[o, "pred"] - float(saved_0027_core.loc[o, "pred"]))
                            for o in common])) if common else None
    oos27 = df27c.loc[[o for o in oos_o if o in df27c.index]]
    ok27 = oos27[np.isfinite(oos27["y"]) & np.isfinite(oos27["pred"]) & np.isfinite(oos27["y_prev"])]
    rmse27 = float(np.sqrt(np.mean((ok27["pred"] - ok27["y"]) ** 2)))
    pub27 = w8["core"]["oos"]["rmse"]
    print(f"repro 0027 core: maxdiff vs saved={maxdiff} OOS {rmse27:.6f} "
          f"(published {pub27:.6f}) n={len(ok27)}", flush=True)
    assert maxdiff is not None and maxdiff < 1e-9, "EXP2-0027 core reproduction failed"
    assert abs(rmse27 - pub27) < 1e-9 and len(ok27) == 78, "EXP2-0027 core OOS mismatch"
    for mname, fname in (("S3", "pred_S3_mh0"), ("0027", "pred_W8_claims_v")):
        for tname in TARGETS2:
            saved = pd.read_parquet(os.path.join(BASE, f"{fname}_{tname}.parquet")).set_index("origin")
            dfm = direct_fits[mname][tname]["df"].set_index("origin")
            common = [o for o in dfm.index if o in saved.index and np.isfinite(saved.loc[o, "pred"])]
            md = float(np.max([abs(dfm.loc[o, "pred"] - float(saved.loc[o, "pred"])) for o in common])) if common else None
            print(f"repro check {mname} {tname}: maxdiff vs saved={md} (n_common={len(common)})", flush=True)
            assert md is not None and md < 1e-9, f"{mname} {tname} reproduction failed"

    ref_s3 = {t: pd.read_parquet(os.path.join(BASE, f"pred_S3_mh0_{t}.parquet")) for t in TARGETS2}
    ref_0027 = {t: pd.read_parquet(os.path.join(BASE, f"pred_W8_claims_v_{t}.parquet")) for t in TARGETS2}
    ref_0020 = {t: pd.read_parquet(os.path.join(BASE, f"pred_W6_bu_goodsalpha_{t}.parquet")) for t in TARGETS2}

    results, paired_all = {}, {}
    arm_frames = {}

    # ---------- 実験1 EXP2-0107: セル単位の MZ 再キャリブレーション ----------
    results["W35_cellmz"] = {}
    cellmz_traj = {}
    for target in TARGETS2:
        rec_preds, traj = apply_cellmz(F, control[target]["preds"], target)
        cellmz_traj[target] = traj
        ev = eval_agg(F, rec_preds, target, dev_o, oos_o)
        dm, om = ev["dev"], ev["oos"]
        assert om["n"] == 78, f"W35_cellmz {target} OOS n={om['n']}, expected 78"
        assert dm["n"] == control[target]["dev"]["n"], \
            f"W35_cellmz {target} DEV n={dm['n']} vs control {control[target]['dev']['n']}"
        cand = bool(dm["rmse"] < dm["naive_rmse"] and om["rmse"] < om["naive_rmse"])
        results["W35_cellmz"][target] = {
            "params": {"method": "W35_cellmz", "cellmz_min": CELLMZ_MIN},
            "dev": dm, "oos": om, "candidate": cand,
            "n_recalibrated_oos": {c: int(np.isfinite(
                [traj[c]["b"][i] for i, o in enumerate(traj[c]["origin"]) if o in oos_o]).sum())
                for c in CELLS[target]},
            "n_recalibrated_dev": {c: int(np.isfinite(
                [traj[c]["b"][i] for i, o in enumerate(traj[c]["origin"]) if o in dev_o]).sum())
                for c in CELLS[target]}}
        print("W35_cellmz", target, "DEV n", dm["n"], "DEV", round(dm["rmse"], 4),
              "OOS n", om["n"], "OOS", round(om["rmse"], 4),
              "(naive", round(om["naive_rmse"], 4), ")",
              "onset", round(om.get("onset_rmse", float("nan")), 4),
              "recal OOS", results["W35_cellmz"][target]["n_recalibrated_oos"],
              "candidate", cand, flush=True)
        ev["oos_df"].to_parquet(os.path.join(BASE, f"pred_W35_cellmz_{target}.parquet"))
        arm_frames[("W35_cellmz", target)] = (ev["dev_df"], ev["oos_df"])
        paired_all.update(paired(ev["oos_df"], ref_0020[target], f"W35_cellmz_vs_0020_{target}"))
        paired_all.update(paired(ev["oos_df"], ref_s3[target], f"W35_cellmz_vs_S3_{target}"))
        paired_all.update(paired(ev["oos_df"], ref_0027[target], f"W35_cellmz_vs_0027_{target}"))

    # ---------- 実験2 EXP2-0108: avg12 除外の構造変更 ----------
    results["W35_noavg12"] = {}
    # 総合: BU のセルモデルから avg12 を外す
    for target in ("headline",):
        p = PARAMS_0020[target]
        preds_na = run_arm_ga_noavg12(F, p, all_o)
        ev = eval_agg(F, preds_na, target, dev_o, oos_o)
        dm, om = ev["dev"], ev["oos"]
        assert om["n"] == 78, f"W35_noavg12 {target} OOS n={om['n']}, expected 78"
        # DEV 有限月数は対照と違う: avg12 を外すとセルモデルに必要な履歴が短くなり、
        # DEV 起源で有限になる月が増える (対照 41 → 本腕 44)。対照との一致ではなく
        # 対照以上の有限月数であることを確認する (OOS は n=78 で同一月集合)。
        assert dm["n"] >= control[target]["dev"]["n"], \
            f"W35_noavg12 {target} DEV n={dm['n']} < control {control[target]['dev']['n']}"
        cand = bool(dm["rmse"] < dm["naive_rmse"] and om["rmse"] < om["naive_rmse"])
        results["W35_noavg12"][target] = {
            "params": {"method": "W35_noavg12", "structure": "BU cells without avg12",
                       "lags": LAGS4, "alpha": p["alpha"], "l1_ratio": p["l1_ratio"]},
            "dev": dm, "oos": om, "candidate": cand}
        print("W35_noavg12", target, "DEV n", dm["n"], "DEV", round(dm["rmse"], 4),
              "OOS n", om["n"], "OOS", round(om["rmse"], 4),
              "(naive", round(om["naive_rmse"], 4), ")",
              "onset", round(om.get("onset_rmse", float("nan")), 4),
              "candidate", cand, flush=True)
        ev["oos_df"].to_parquet(os.path.join(BASE, f"pred_W35_noavg12_{target}.parquet"))
        arm_frames[("W35_noavg12", target)] = (ev["dev_df"], ev["oos_df"])
        paired_all.update(paired(ev["oos_df"], ref_0020[target], f"W35_noavg12_vs_0020_{target}"))
        paired_all.update(paired(ev["oos_df"], ref_s3[target], f"W35_noavg12_vs_S3_{target}"))
        paired_all.update(paired(ev["oos_df"], ref_0027[target], f"W35_noavg12_vs_0027_{target}"))
    # コア: 直接モデル 0027 の特徴量から avg12 2列を外す
    feats_0027 = SETS["S3_mh0"] + CLAIMS_V
    feats_na = [f for f in feats_0027 if not f.endswith("__avg12")]
    assert len(feats_na) == len(feats_0027) - 2, "avg12 removal failed"
    assert set(feats_0027) - set(feats_na) == {"cpiaucsl__avg12", "cpilfesl__avg12"}
    bp27c = w8["core"]["params"]
    print("noavg12 core feats:", len(feats_na), "params:", bp27c, flush=True)
    df_na, coefs_na = refit_direct(FP, feats_na, TARGETS["core"], bp27c, all_o)
    ev = eval_direct_df(df_na, dev_o, oos_o)
    dm, om = ev["dev"], ev["oos"]
    assert om["n"] == 78, f"W35_noavg12 core OOS n={om['n']}, expected 78"
    # DEV 有限月数: 直接モデルは avg12 除外で usable が広がる可能性があるため、
    # 0027 の 48 との一致ではなく 48 以上であることを確認する。
    assert dm["n"] >= 48, f"W35_noavg12 core DEV n={dm['n']}, expected >= 48"
    cand = bool(dm["rmse"] < dm["naive_rmse"] and om["rmse"] < om["naive_rmse"])
    results["W35_noavg12"]["core"] = {
        "params": {"method": "W35_noavg12", "structure": "direct 0027 without avg12 cols",
                   "feats": feats_na, "alpha": bp27c["alpha"], "l1_ratio": bp27c["l1_ratio"]},
        "dev": dm, "oos": om, "candidate": cand}
    print("W35_noavg12 core", "DEV n", dm["n"], "DEV", round(dm["rmse"], 4),
          "OOS n", om["n"], "OOS", round(om["rmse"], 4),
          "(naive", round(om["naive_rmse"], 4), ")",
          "onset", round(om.get("onset_rmse", float("nan")), 4),
          "candidate", cand, flush=True)
    ev["oos_df"].to_parquet(os.path.join(BASE, "pred_W35_noavg12_core.parquet"))
    arm_frames[("W35_noavg12", "core")] = (ev["dev_df"], ev["oos_df"])
    paired_all.update(paired(ev["oos_df"], ref_0020["core"], "W35_noavg12_vs_0020_core"))
    paired_all.update(paired(ev["oos_df"], ref_s3["core"], "W35_noavg12_vs_S3_core"))
    paired_all.update(paired(ev["oos_df"], ref_0027["core"], "W35_noavg12_vs_0027_core"))
    # 腕間の paired t (同一対象): cellmz vs noavg12
    for target in TARGETS2:
        a = pd.read_parquet(os.path.join(BASE, f"pred_W35_cellmz_{target}.parquet"))
        b = pd.read_parquet(os.path.join(BASE, f"pred_W35_noavg12_{target}.parquet"))
        paired_all.update(paired(a, b, f"cellmz_vs_noavg12_{target}"))

    # ---------- 診断 EXP2-0109 ----------
    # (ii) rolling セル MZ の軌跡
    traj_summary = {}
    for target in TARGETS2:
        traj_summary[target] = {}
        for c in CELLS[target]:
            tr = cellmz_traj[target][c]
            b_arr = np.array([v for v, o in zip(tr["b"], tr["origin"]) if o in oos_o], dtype=float)
            b_fin = b_arr[np.isfinite(b_arr)]
            a_arr = np.array([v for v, o in zip(tr["a"], tr["origin"]) if o in oos_o], dtype=float)
            a_fin = a_arr[np.isfinite(a_arr)]
            traj_summary[target][c] = {
                "oos_b_mean": float(np.mean(b_fin)) if len(b_fin) else None,
                "oos_b_min": float(np.min(b_fin)) if len(b_fin) else None,
                "oos_b_max": float(np.max(b_fin)) if len(b_fin) else None,
                "oos_b_sd": float(np.std(b_fin)) if len(b_fin) else None,
                "oos_a_mean": float(np.mean(a_fin)) if len(a_fin) else None,
                "n_recalibrated_oos": int(len(b_fin)),
                "n_origins_oos": int(len(b_arr))}
            print(f"traj {target} {c}: OOS b mean={traj_summary[target][c]['oos_b_mean']:.3f} "
                  f"min={traj_summary[target][c]['oos_b_min']:.3f} "
                  f"max={traj_summary[target][c]['oos_b_max']:.3f} "
                  f"sd={traj_summary[target][c]['oos_b_sd']:.3f} "
                  f"n_recal={traj_summary[target][c]['n_recalibrated_oos']}", flush=True)
    # (iii) noavg12 コア直接モデルの係数棚卸し (0027 との比較)
    inv24 = json.load(open(os.path.join(BASE, "coef_inventory_wave24.json")))
    coef_na = {}
    oos_coefs = [coefs_na[o] for o in sorted(coefs_na) if o in oos_o]
    agg = {}
    for f in feats_na:
        vals = np.array([r[f] for r in oos_coefs], dtype=float)
        last_oct = [coefs_na[o][f] for o in sorted(coefs_na) if o == pd.Timestamp("2026-10-01")]
        agg[f] = {"n_fits": int(len(vals)),
                  "frac_zero": float(np.mean(np.abs(vals) < 1e-10)),
                  "median_abs": float(np.median(np.abs(vals))),
                  "last_coef_2026_10": float(last_oct[0]) if last_oct else None}
    diffs = {}
    old = inv24.get("direct_0027_core", {})
    for f in feats_na:
        o = old.get(f, {})
        diffs[f] = {"frac_zero_w24_0027": o.get("frac_zero"),
                    "frac_zero_w35_noavg12": agg[f]["frac_zero"],
                    "median_abs_w24_0027": o.get("median_abs"),
                    "median_abs_w35_noavg12": agg[f]["median_abs"],
                    "last_w24_0027": o.get("last_coef_2026_10"),
                    "last_w35_noavg12": agg[f]["last_coef_2026_10"]}
    coef_na = {"inventory": agg, "vs_0027_wave24": diffs}
    print("coef noavg12 core: OOS fits=", len(oos_coefs), flush=True)
    for f in feats_na:
        print(f"  {f}: fz={agg[f]['frac_zero']:.2f} (0027: {diffs[f]['frac_zero_w24_0027']}) "
              f"med|.|={agg[f]['median_abs']:.4f} last2026-10={agg[f]['last_coef_2026_10']}", flush=True)
    # (iv) 0107・0108 の集約予測の MZ 回帰
    mz = {}
    sources = {"control_0020": {t: {"dev_df": control[t]["dev_df"], "oos_df": control[t]["oos_df"]}
                                for t in TARGETS2}}
    sources["control_0020"]["core"] = {"dev_df": direct_fits["0027"]["core"]["df"][
        direct_fits["0027"]["core"]["df"]["origin"].isin(dev_o)].reset_index(drop=True),
        "oos_df": direct_fits["0027"]["core"]["df"][
        direct_fits["0027"]["core"]["df"]["origin"].isin(oos_o)].reset_index(drop=True)}
    for cname in ("W35_cellmz", "W35_noavg12"):
        sources[cname] = {t: {"dev_df": arm_frames[(cname, t)][0],
                              "oos_df": arm_frames[(cname, t)][1]} for t in TARGETS2}
    for name, src in sources.items():
        mz[name] = {}
        for target in TARGETS2:
            for seg in ("dev", "oos"):
                df = src[target][f"{seg}_df"]
                mz[name][f"{target}_{seg}"] = mz_diag(df["y"], df["pred"])
        print(f"MZ {name}: headline OOS b={mz[name]['headline_oos']['b']:.3f} "
              f"corr={mz[name]['headline_oos']['corr']:.3f} "
              f"sd_ratio={mz[name]['headline_oos']['sd_ratio']:.3f} | "
              f"core OOS b={mz[name]['core_oos']['b']:.3f} "
              f"corr={mz[name]['core_oos']['corr']:.3f} "
              f"sd_ratio={mz[name]['core_oos']['sd_ratio']:.3f}", flush=True)

    json.dump({"results": results, "paired": paired_all,
               "prediagnosis_cell_mz": PREDIAG,
               "diagnostic_cellmz_traj": traj_summary,
               "coef_inventory_noavg12_core": coef_na,
               "diagnostic_mz": mz,
               "control_0020_reproduction": {
                   t: {"dev_rmse": control[t]["dev"]["rmse"], "oos_rmse": control[t]["oos"]["rmse"],
                       "oos_n": control[t]["oos"]["n"],
                       "published_oos_rmse": w6[t]["oos"]["rmse"], "match": True}
                   for t in TARGETS2},
               "control_0027_reproduction": {
                   "core": {"oos_rmse": rmse27, "oos_n": len(ok27),
                            "published_oos_rmse": pub27, "maxdiff_vs_saved": maxdiff,
                            "match": True}}},
              open(os.path.join(BASE, "results_p2_wave35.json"), "w"), indent=1, default=str)
    print("SAVED results_p2_wave35.json")
    print(json.dumps(paired_all, indent=1, default=str))


if __name__ == "__main__":
    main()
