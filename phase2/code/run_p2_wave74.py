# -*- coding: utf-8 -*-
"""フェーズ2 第74弾 (PHASE2.md 第74弾の事前固定どおり。すべて診断)。
改訂18で置き直した問い「住居の過去だけでは予測できなかった募集家賃の変化が、
その後の住居初回値について追加情報を持つか」を検証する。
  補助モデルA (残差の生成): 各月 s について、ZORI 参照月前月比 ref_mom_s
    (第64弾の構成: zori__mom を参照月へ付け替え) を、住居自身の過去だけから
    予測する。特徴量は B0 と同じ [sh__lag1, sh__avg3, sh__avg12] (s 時点の値)、
    推定は第43弾と同条件 (ElasticNet alpha 0.03・l1_ratio 0.2、ew60、
    拡大起源・毎月再学習、MIN_TRAIN=36、学習行は s より前のみ)。
    resid_s = ref_mom_s − Â_s (全 origin で標本外)。
    特徴量 ures12_t = Σ_{s=t−12}^{t−1} resid_s (12か月そろわない月は欠測)。
  EXP2-0221 (段階1、項目レベル): 正解は fr_shelter。B0 は第73弾と同じ
    (第43弾 EXP2-0135 ベースライン腕、保存予測と完全一致を assert)。
    B1u = B0 + ures12、B0u-common (B1u と同一学習行・ures12 列のみ除外) を
    併置し、追加情報の効果 (B1u vs B0u-common) と学習制限の効果を分離する。
    記述統計として corr(ures12, 住居サプライズ [第64弾定義])、corr(ures12, e27)、
    corr(ures12, gap12) も出す (判定には使わない)。
  EXP2-0222 (段階2、差分形式): 第73弾と同一の手順。主の差分
    d_t = B1u − B0u-common、参考 d_full = B1u − B0。補正 z_t = β_t × d_t、
    β_t は過去の評価月 (d≠0 の月が6か月未満なら z=0) だけから逐次推定。
    判定は ΔMSE = E[z²] − 2E[ez]、補正後 RMSE、0027 との paired t を、
    評価全月 (78か月) と B1u 月の両方で出す。
  留保: resid は生成変数で推定誤差は標準誤差に未反映。ZORI は現在ビンテージ
  (M-1構成) のため診断扱い。比較基準は動かさない。
"""
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

from run_p2_wave2 import DEV as DEV2, OOS as OOS2, load_frame, enet
from run_p2_wave31 import fit_pred_min

BASE = os.path.dirname(os.path.abspath(__file__))
PARAMS = {"alpha": 0.03, "l1_ratio": 0.2}   # 0027 のコア選定値 (第43弾と共用)
MIN_TRAIN = 36
MIN_PAST = 6                                  # β 推定に必要な過去の d≠0 月数 (第68・69弾と同じ)
TARGET = "fr_shelter"
AUX_TARGET = "zori_ref_mom"
B0_FEATS = ["sh__lag1", "sh__avg3", "sh__avg12"]
B1U_FEATS = B0_FEATS + ["ures12"]
E27_OOS_RMSE = 0.1497227502092502             # monthly_error_table の e27 から再計算される値


def lag_avg(m, prefix):
    """項目の前月比 m から lag1 / avg3 / avg12 を作る (第43弾と同一)。"""
    lag1 = m.shift(1)
    return {
        f"{prefix}__lag1": lag1,
        f"{prefix}__avg3": lag1.rolling(3, min_periods=2).mean(),
        f"{prefix}__avg12": lag1.rolling(12, min_periods=6).mean(),
    }


def fit_pred_common(F, feats, common_feats, target, o, params, min_train):
    """fit_pred_min と同一の学習・重み付けだが、学習行の選択は common_feats で行い、
    学習日付集合を返す (第69弾と同一)。B1u と B0u-common で common_feats を
    揃えれば学習行は同一になる。"""
    d = F[common_feats + [target]].loc[:o].iloc[:-1].dropna()
    train_idx = frozenset(d.index)
    if len(d) < min_train or not np.isfinite(F.loc[o, feats]).all():
        return np.nan, train_idx
    ages = (o - d.index).days / 30.4375
    w = 0.5 ** (ages / 60.0)
    m = enet(params["alpha"], params["l1_ratio"])
    m.fit(d[feats].values, d[target].values, m__sample_weight=w)
    return float(m.predict(F.loc[[o], feats].values)[0]), train_idx


def build_frame():
    F = load_frame()
    # firstrel_items.csv は index_label なしで保存されているため月は index にある
    # (第43弾 build_item_frame と同じ読み方)。
    fr = pd.read_csv(os.path.join(BASE, "firstrel_items.csv"), index_col=0, parse_dates=True)
    fr.index = pd.to_datetime(fr.index)
    fr.index.name = "month"
    # 住居: 初回値系列からラグを計算 (第43弾・第73弾と同一)。
    sm = fr["fr_shelter"].reindex(F.index)
    F["fr_shelter"] = sm
    for k, v in lag_avg(sm, "sh").items():
        F[k] = v.reindex(F.index)
    # ZORI 参照月の前月比 (第64弾の構成: zori__mom は対象月 s に参照月 s-1 の
    # mom が入るため index を1か月戻して参照月へ付け替える)。
    zori_f = pd.read_parquet(os.path.join(BASE, "zori_features.parquet"))
    zori_f.index = pd.to_datetime(zori_f.index)
    ref_mom = zori_f["zori__mom"].copy()
    ref_mom.index = ref_mom.index - pd.DateOffset(months=1)
    ref_mom = ref_mom.sort_index()
    F[AUX_TARGET] = ref_mom.reindex(F.index)
    # gap12 (第64弾定義): 記述統計と欠測パターンの照合用。
    diff = (ref_mom - fr["fr_shelter"]).sort_index()
    gap12 = diff.rolling(12).sum().shift(1)
    F["gap12"] = gap12.reindex(F.index)
    return F, fr


def gen_resid(F):
    """補助モデルA: 全月 s について ref_mom_s を住居ラグだけから標本外予測し、
    resid_s = ref_mom_s − Â_s を返す (予測不能な月は NaN)。"""
    aux_pred = pd.Series(np.nan, index=F.index, dtype=float)
    for s in F.index:
        aux_pred.loc[s] = fit_pred_min(F, B0_FEATS, AUX_TARGET, s, PARAMS, MIN_TRAIN)
    resid = F[AUX_TARGET] - aux_pred
    return aux_pred, resid


def rmse_of(y, p):
    return float(np.sqrt(np.mean((y - p) ** 2)))


def item_rmse_block(P, months):
    sub = P.loc[months]
    out = {}
    for arm in ("pred_b0", "pred_b0ucommon", "pred_b1u"):
        d = sub.dropna(subset=[arm, "y"])
        out[arm] = {"rmse": rmse_of(d["y"].values, d[arm].values) if len(d) else None,
                    "n": int(len(d))}
    return out


def paired_item(ref, ch, sub):
    """(y−ref)² − (y−ch)² の paired t (第69弾と同じ向き: 正なら ch が良い)。"""
    d = ((sub["y"] - sub[ref]) ** 2 - (sub["y"] - sub[ch]) ** 2).dropna()
    if len(d) > 2:
        r = stats.ttest_1samp(d, 0)
        return {"t": float(r.statistic), "p": float(r.pvalue), "n": int(len(d)),
                "mean_sqerr_diff": float(np.mean(d))}
    return {"t": None, "p": None, "n": int(len(d)), "mean_sqerr_diff": None}


def corr_pair(a, b, months):
    d = pd.concat([a.rename("a"), b.rename("b")], axis=1).loc[months].dropna()
    if len(d) > 2:
        return {"corr": float(d["a"].corr(d["b"])), "n": int(len(d))}
    return {"corr": None, "n": int(len(d))}


def core_eval(d_src, e, months78, sub_months):
    """差分系列 d_src (B1u 月のみ値、他は NaN) から逐次 β・z を作り、
    全78か月と B1u 月部分集合の両方で ΔMSE・補正後 RMSE・paired t を出す
    (第73弾 core_eval と同一)。"""
    d = pd.Series(0.0, index=months78)
    for t in sub_months:
        d.loc[t] = float(d_src.loc[t])
    beta, z = {}, {}
    past = []
    for t in months78:
        if len(past) >= MIN_PAST:
            num = sum(d.loc[s] * e.loc[s] for s in past)
            den = sum(d.loc[s] ** 2 for s in past)
            beta[t] = float(num / den) if den > 0 else 0.0
        else:
            beta[t] = 0.0
        z[t] = beta[t] * d.loc[t]
        if abs(d.loc[t]) > 1e-12:
            past.append(t)
    beta = pd.Series(beta).reindex(months78)
    z = pd.Series(z).reindex(months78)

    def block(months):
        ee, zz = e.loc[months], z.loc[months]
        dd = ee ** 2 - (ee - zz) ** 2
        r = stats.ttest_1samp(dd, 0) if len(dd) > 2 else None
        return {"n": int(len(months)),
                "base_rmse": rmse_of(ee.values, np.zeros(len(ee))),
                "corrected_rmse": rmse_of(ee.values, zz.values),
                "Ez2": float(np.mean(zz ** 2)),
                "Eez": float(np.mean(ee * zz)),
                "delta_mse": float(np.mean(zz ** 2) - 2 * np.mean(ee * zz)),
                "paired_t": float(r.statistic) if r is not None else None,
                "paired_p": float(r.pvalue) if r is not None else None}

    nz_months = [t for t in months78 if abs(z.loc[t]) > 1e-12]
    total_sse = float(np.sum(e ** 2))
    sse_share = float(np.sum(e.loc[nz_months] ** 2) / total_sse) if nz_months else 0.0
    bvals = beta.values
    return {
        "n_z_nonzero": int(len(nz_months)),
        "z_nonzero_months": [str(t.date())[:7] for t in nz_months],
        "sse_share_z_nonzero_months": sse_share,
        "sse_total_e27": total_sse,
        "all78": block(months78),
        "b1u_months_subset": block(sub_months),
        "beta_summary": {"first": float(bvals[0]), "last": float(bvals[-1]),
                         "min": float(np.min(bvals)), "max": float(np.max(bvals))},
        "beta_series": {str(t.date())[:7]: float(beta.loc[t]) for t in months78},
        "z_series": {str(t.date())[:7]: float(z.loc[t]) for t in months78},
        "d_series": {str(t.date())[:7]: float(d.loc[t]) for t in months78},
    }


def main():
    out = {"wave": 74, "date": "2026-11-16",
           "experiments": ["EXP2-0221", "EXP2-0222"],
           "status": "running",
           "baseline_core": {"exp": "EXP2-0027", "oos_rmse": 0.1497},
           "design": {
               "params": dict(PARAMS, min_train=MIN_TRAIN, ew_halflife_months=60),
               "b0_features": B0_FEATS, "b1u_features": B1U_FEATS,
               "aux_model": "補助モデルA: ref_mom_s (第64弾構成の ZORI 参照月前月比) を特徴量 [sh__lag1, sh__avg3, sh__avg12] (s 時点) から第43弾と同条件で標本外予測。resid_s = ref_mom_s − Â_s。",
               "ures12_definition": "ures12_t = Σ_{s=t−12}^{t−1} resid_s (rolling(12).sum().shift(1)、12か月必須)。第73弾 gap12 と同じ窓。",
               "zori_vintage": "現在ビンテージ (M-1構成) のため診断扱い",
               "generated_regressor_note": "resid は生成変数であり、その推定誤差は段階1・2の標準誤差に織り込まれていない。",
               "beta_rule": "β_t = Σ_{s<t} d_s·e_s / Σ_{s<t} d_s² (過去の評価月のうち d≠0 の月のみ)。d≠0 の過去月が6か月に満たなければ z_t = 0 (第68・69・73弾と同じ)。",
           }}
    try:
        F, fr = build_frame()
        months = F.index
        dev_o = [t for t in months if DEV2[0] <= t <= DEV2[1]]
        oos_o = [t for t in months if OOS2[0] <= t <= OOS2[1]]
        origins = dev_o + oos_o
        print(f"frame: {months.min().date()} .. {months.max().date()} ({len(months)} months)", flush=True)
        print(f"origins: DEV {len(dev_o)} + OOS {len(oos_o)} = {len(origins)}", flush=True)

        # ---------- 補助モデルA: resid 生成 (全 origin で標本外) ----------
        aux_pred, resid = gen_resid(F)
        F["resid"] = resid.reindex(F.index)
        ures12 = resid.rolling(12).sum().shift(1)   # 第73弾 gap12 と同じ窓・欠測規則
        F["ures12"] = ures12.reindex(F.index)
        fin_resid = resid.dropna()
        fin_ures = F["ures12"].dropna()
        fin_gap = F["gap12"].dropna()
        out["resid_generation"] = {
            "aux_target": AUX_TARGET,
            "aux_features": B0_FEATS,
            "n_resid_finite": int(len(fin_resid)),
            "resid_first_finite": str(fin_resid.index.min().date())[:7] if len(fin_resid) else None,
            "resid_last_finite": str(fin_resid.index.max().date())[:7] if len(fin_resid) else None,
            "ures12_first_finite": str(fin_ures.index.min().date())[:7] if len(fin_ures) else None,
            "gap12_first_finite": str(fin_gap.index.min().date())[:7] if len(fin_gap) else None,
            "resid_series": {str(t.date())[:7]: float(resid.loc[t]) for t in fin_resid.index},
            "ures12_series": {str(t.date())[:7]: float(F["ures12"].loc[t]) for t in fin_ures.index},
        }
        print(f"resid finite: {len(fin_resid)} months "
              f"({out['resid_generation']['resid_first_finite']} .. {out['resid_generation']['resid_last_finite']})", flush=True)
        print(f"ures12 first finite: {out['resid_generation']['ures12_first_finite']} | "
              f"gap12 first finite: {out['resid_generation']['gap12_first_finite']}", flush=True)

        # 欠測パターンの照合 (ures12 vs gap12): フレーム全月と origin 集合の両方。
        def mask_diff(idx):
            u = F["ures12"].reindex(idx).notna()
            g = F["gap12"].reindex(idx).notna()
            return {
                "n_months": int(len(idx)),
                "n_ures12_finite": int(u.sum()), "n_gap12_finite": int(g.sum()),
                "n_both_finite": int((u & g).sum()),
                "ures12_only_months": [str(t.date())[:7] for t in idx[u & ~g]],
                "gap12_only_months": [str(t.date())[:7] for t in idx[~u & g]],
            }
        out["availability_ures12_vs_gap12"] = {
            "frame_all_months": mask_diff(months),
            "origins_dev_oos": mask_diff(pd.DatetimeIndex(origins)),
        }
        av = out["availability_ures12_vs_gap12"]["origins_dev_oos"]
        print(f"availability on origins: ures12 finite {av['n_ures12_finite']}, gap12 finite {av['n_gap12_finite']}, "
              f"both {av['n_both_finite']}, ures12-only {len(av['ures12_only_months'])}, "
              f"gap12-only {len(av['gap12_only_months'])}", flush=True)

        # ---------- EXP2-0221: 項目レベル ----------
        rows = []
        for o in origins:
            p0 = fit_pred_min(F, B0_FEATS, TARGET, o, PARAMS, MIN_TRAIN)
            p1, tr1 = fit_pred_common(F, B1U_FEATS, B1U_FEATS, TARGET, o, PARAMS, MIN_TRAIN)
            pc, trc = fit_pred_common(F, B0_FEATS, B1U_FEATS, TARGET, o, PARAMS, MIN_TRAIN)
            assert tr1 == trc, f"training set mismatch at {o.date()}: B1u {len(tr1)} rows vs B0u-common {len(trc)} rows"
            rows.append({"month": o, "y": float(F.loc[o, TARGET]),
                         "pred_b0": p0, "pred_b1u": p1, "pred_b0ucommon": pc,
                         "resid": float(F.loc[o, "resid"]) if np.isfinite(F.loc[o, "resid"]) else np.nan,
                         "ures12": float(F.loc[o, "ures12"]) if np.isfinite(F.loc[o, "ures12"]) else np.nan,
                         "n_train_common": len(tr1)})
        P = pd.DataFrame(rows).set_index("month")
        out["train_sets_identical_all_origins"] = True

        # B0 再現 assert: 保存済み第43弾ベースラインと完全一致 (共通月)。
        saved = pd.read_parquet(os.path.join(BASE, "pred_W43_shelter_base_shelter.parquet"))
        j = pd.concat([P["pred_b0"].rename("new"), saved["pred"].rename("saved")], axis=1).dropna()
        absdiff = (j["new"] - j["saved"]).abs()
        repro = float(absdiff.max()) if len(j) else float("nan")
        out["EXP2-0221"] = {"reproduction_b0_vs_wave43": {
            "max_abs_diff": repro, "n_common_months": int(len(j)),
            "worst_months": [str(t.date())[:7] for t in absdiff.nlargest(5).index] if len(j) else []}}
        print(f"B0 reproduction vs wave43 saved: max abs diff {repro} on {len(j)} common months", flush=True)
        assert repro == 0.0, (f"B0 reproduction FAILED: max abs diff {repro} "
                              f"(worst months {[str(t.date())[:7] for t in absdiff.nlargest(5).index]})")

        # 評価月集合 (monthly_error_table の OOS 78か月が母集合、第73弾と同一)。
        met = pd.read_csv(os.path.join(BASE, "monthly_error_table.csv"))
        met["month"] = pd.to_datetime(met["month"])
        mm = met.set_index("month")
        oos78 = mm.loc[mm["in_oos78"]].index.tolist()
        assert len(oos78) == 78
        e = mm.loc[oos78, "e27"].astype(float)
        rmse_e = rmse_of(e.values, np.zeros(len(e)))
        print(f"e27 from monthly_error_table: n={len(e)} RMSE {rmse_e:.16f}", flush=True)
        assert abs(rmse_e - E27_OOS_RMSE) < 1e-9, f"e27 RMSE mismatch: {rmse_e}"

        Pv = P.reindex(oos78)
        all_eval = [t for t in oos78 if np.isfinite(Pv.loc[t, "pred_b0"]) and np.isfinite(Pv.loc[t, "y"])]
        b1u_months = [t for t in oos78 if np.isfinite(Pv.loc[t, "pred_b1u"]) and np.isfinite(Pv.loc[t, "y"])]
        out["month_sets"] = {
            "oos78": [str(t.date())[:7] for t in oos78],
            "item_all_eval_months": [str(t.date())[:7] for t in all_eval],
            "b1u_months": [str(t.date())[:7] for t in b1u_months],
            "n_oos78": int(len(oos78)), "n_item_all_eval": int(len(all_eval)),
            "n_b1u_months": int(len(b1u_months))}
        sub_b1u = Pv.loc[b1u_months]
        out["EXP2-0221"].update({
            "rmse_all_eval_months": item_rmse_block(Pv, all_eval),
            "rmse_b1u_months": item_rmse_block(Pv, b1u_months),
            "paired_b1u_vs_b0ucommon_on_b1u_months": paired_item("pred_b0ucommon", "pred_b1u", sub_b1u),
            "paired_b0ucommon_vs_b0_on_b1u_months": paired_item("pred_b0", "pred_b0ucommon", sub_b1u),
        })
        r = out["EXP2-0221"]
        print(f"item all-eval (n={len(all_eval)}): B0 {r['rmse_all_eval_months']['pred_b0']} "
              f"B0uc {r['rmse_all_eval_months']['pred_b0ucommon']} B1u {r['rmse_all_eval_months']['pred_b1u']}", flush=True)
        print(f"item B1u months (n={len(b1u_months)}): B0 {r['rmse_b1u_months']['pred_b0']} "
              f"B0uc {r['rmse_b1u_months']['pred_b0ucommon']} B1u {r['rmse_b1u_months']['pred_b1u']}", flush=True)
        print(f"paired B1u vs B0u-common: {r['paired_b1u_vs_b0ucommon_on_b1u_months']}", flush=True)
        print(f"paired B0u-common vs B0: {r['paired_b0ucommon_vs_b0_on_b1u_months']}", flush=True)

        # 記述統計 (判定には使わない): 住居サプライズは第64弾定義
        # (当月値 − 直前12か月平均、過去のみ)。
        shelter_full = fr["fr_shelter"]
        shelter_sx = shelter_full - shelter_full.shift(1).rolling(12).mean()
        ures_full = F["ures12"]
        gap_full = F["gap12"]
        out["EXP2-0221"]["descriptives_not_for_judgement"] = {
            "corr_ures12_shelter_surprise_oos78": corr_pair(ures_full, shelter_sx.reindex(F.index), oos78),
            "corr_ures12_e27_oos78": corr_pair(ures_full, e, oos78),
            "corr_ures12_gap12_oos78": corr_pair(ures_full, gap_full, oos78),
            "corr_ures12_gap12_all_frame_months": corr_pair(ures_full, gap_full, list(months)),
        }
        print(f"descriptives: {out['EXP2-0221']['descriptives_not_for_judgement']}", flush=True)

        # ---------- EXP2-0222: コア差分形式 (第73弾と同一手順) ----------
        d_main = (Pv["pred_b1u"] - Pv["pred_b0ucommon"])
        d_full = (Pv["pred_b1u"] - Pv["pred_b0"])
        core_main = core_eval(d_main, e, oos78, b1u_months)
        core_full = core_eval(d_full, e, oos78, b1u_months)
        out["EXP2-0222"] = {"d_primary_b1u_minus_b0ucommon": core_main,
                            "d_full_reference_b1u_minus_b0": core_full}
        out["coverage"] = {
            "b1u_months_share_of_oos78": len(b1u_months) / len(oos78),
            "primary_z_nonzero_months": core_main["z_nonzero_months"],
            "primary_sse_share_z_nonzero_months": core_main["sse_share_z_nonzero_months"],
            "full_z_nonzero_months": core_full["z_nonzero_months"],
            "full_sse_share_z_nonzero_months": core_full["sse_share_z_nonzero_months"]}
        out["beta"] = {"primary_summary": core_main["beta_summary"],
                       "primary_series": core_main["beta_series"],
                       "full_summary": core_full["beta_summary"],
                       "full_series": core_full["beta_series"]}
        for name, c in (("d = B1u-B0u-common (primary)", core_main), ("d_full = B1u-B0 (reference)", core_full)):
            print(f"core {name}: z!=0 {c['n_z_nonzero']} months, SSE share {c['sse_share_z_nonzero_months']:.4f} | "
                  f"all78 ΔMSE {c['all78']['delta_mse']:+.6f} RMSE {c['all78']['base_rmse']:.4f} -> "
                  f"{c['all78']['corrected_rmse']:.4f} (paired t {c['all78']['paired_t']}) | "
                  f"B1u-months ΔMSE {c['b1u_months_subset']['delta_mse']:+.6f} RMSE "
                  f"{c['b1u_months_subset']['base_rmse']:.4f} -> {c['b1u_months_subset']['corrected_rmse']:.4f} | "
                  f"beta first {c['beta_summary']['first']:.4f} last {c['beta_summary']['last']:.4f} "
                  f"min {c['beta_summary']['min']:.4f} max {c['beta_summary']['max']:.4f}", flush=True)

        # ---------- 保存 ----------
        P.to_parquet(os.path.join(BASE, "pred_W74_shelter_b0b1u.parquet"))
        back = pd.read_parquet(os.path.join(BASE, "pred_W74_shelter_b0b1u.parquet"))
        assert len(back) == len(P)
        out["status"] = "completed"
        with open(os.path.join(BASE, "results_p2_wave74.json"), "w") as f:
            json.dump(out, f, ensure_ascii=False, indent=1, default=str)
        print("SAVED results_p2_wave74.json and pred_W74_shelter_b0b1u.parquet", flush=True)
        print("WAVE74 DONE", flush=True)
    except AssertionError as ex:
        out["status"] = "FAILED"
        out["failure"] = str(ex)
        with open(os.path.join(BASE, "results_p2_wave74.json"), "w") as f:
            json.dump(out, f, ensure_ascii=False, indent=1, default=str)
        print(f"WAVE74 ASSERT FAILED: {ex}", flush=True)
        print("Partial state saved to results_p2_wave74.json; stopping without workaround.", flush=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
