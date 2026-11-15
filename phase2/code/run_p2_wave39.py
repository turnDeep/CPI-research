"""フェーズ2 第39弾 (PHASE2.md の事前固定どおり)。
  項目別サプライズ・フロンティア S1 (家賃・OER) 第1波: 段階1 (住居項目レベル)。
  EXP2-0119 W39_shelter_gap  : ベースライン + gap12
    (募集家賃と計測住居の差の12か月蓄積、M-1まで)。
  EXP2-0120 W39_shelter_dist6: ベースライン + zori_dist6
    (6か月均等重みの募集家賃分布ラグ、6パネル調査構造に対応)。
  ベースライン: 項目自身のラグ [shelter__lag1, shelter__avg3, shelter__avg12]。
  対象は shelter CPI 前月比 (SA、現在ビンテージ CUSR0000SAH1)。
  項目レベルの初回公表値系列は用意がないため、段階1の正解は現在ビンテージ
  であり、段階1はゲート専用。候補判定は段階2 (正解はコア初回公表値) で行う。
  EXP2-0121 W39_shelter_surprise: 段階2、条件付き (段階1のゲート通過時のみ)。
    新コア予測 = 0027 予測 + 0.45 × surprise。
    surprise = 項目モデル予測 − implicit。implicit = a + b × ベースライン予測で、
    (a, b) は起源より前の OOS 月 (0027 予測とベースライン予測が両方ある月) での
    OLS。重なりが24か月未満の起源は調整なし (0027 予測そのまま) とする。
    DEV 起源は事前固定どおり調整なし (0027 の DEV 予測そのまま)。
  EXP2-0122 W39_diag: 診断。項目モデルの MZ 回帰、gap12/dist6 と shelter の
    相関、gap12 の水準、(段階2実施時は) implicit 回帰の R2 と b。
モデル: ElasticNet (alpha 0.03 / l1_ratio 0.2、0027 のコア選定値を共用)、
  拡大起源・毎月再学習・ew60、MIN_TRAIN=36、DEV2/OOS2。
公開上の注意: 段階1の結果は項目レベル (shelter) のため、results_p2_wave39.json
  では "results" (総合/コア) には入れず "item_level" に置く。publish_phase2.py
  は "results" のみを集計するため、項目 RMSE がコアのランキングに混ざらない。
  段階2 (0121) のみ "results" に総合/コアで入れる (総合は 0027 と同一)。
"""
import json, os
import numpy as np
import pandas as pd
from scipy import stats
from run_p2 import add_intervals, metrics, backtest, SETS
from run_p2_wave2 import DEV as DEV2, OOS as OOS2, load_frame, enet
from run_p2_wave28 import paired, onset_sse_share
from run_p2_wave31 import fit_pred_min, mz_diag, corr_rmse

BASE = os.path.dirname(os.path.abspath(__file__))
P1 = os.path.dirname(BASE)
PARAMS = {"alpha": 0.03, "l1_ratio": 0.2}   # 0027 のコア選定値 (項目モデル用に共用)
MIN_TRAIN = 36
W_SURPRISE = 0.45  # 事前固定: コア内の shelter 割合 (BLS 相対重要度の概算)
CLAIMS_V = ["icsa__chg1_v", "icsa__peakdrop12_v", "icsa__dev36_v"]
DEV1 = ("2008-01-01", "2019-12-01")  # 0027 の DEV (第1弾・第8弾と同じ)


def build_item_frame(F):
    A = pd.read_parquet(os.path.join(BASE, "r2_audit_inputs.parquet"))
    Z = pd.read_parquet(os.path.join(BASE, "zori_features.parquet"))
    sm = A["shelter__mom"]
    # zori_features.parquet と r2_audit_inputs.parquet の zori__mom の一致確認
    j = pd.concat([Z["zori__mom"].rename("z"), A["zori__mom"].rename("a")], axis=1).dropna()
    assert np.allclose(j["z"], j["a"], equal_nan=True), "zori__mom mismatch between sources"
    print(f"zori source check OK: {len(j)} overlapping months", flush=True)
    F["shelter__mom"] = sm
    F["shelter__lag1"] = sm.shift(1)
    F["shelter__avg3"] = sm.shift(1).rolling(3, min_periods=2).mean()
    F["shelter__avg12"] = sm.shift(1).rolling(12, min_periods=6).mean()
    z = Z["zori__mom"]
    F["zori__mom"] = z
    F["zori__avg3"] = Z["zori__avg3"]
    F["zori_dist6"] = z.rolling(6, min_periods=3).mean()
    # gap12[M] = sum_{k=1..12} (zm[M-k] - sm[M-k])。g[M] = zm[M-1] - sm[M-1] の12か月和。
    g = z - sm.shift(1)
    F["gap12"] = g.rolling(12, min_periods=6).sum()
    return F


def item_backtest(F, feats, origins):
    """項目モデル (shelter__mom を正解) の拡大起源バックテスト。"""
    rows = []
    for o in origins:
        p = fit_pred_min(F, feats, "shelter__mom", o, PARAMS, MIN_TRAIN)
        rows.append({"origin": o, "y": float(F.loc[o, "shelter__mom"]),
                     "pred": p,
                     "y_prev": float(F.loc[o, "shelter__lag1"]),
                     "naive_avg12": float(F.loc[o, "shelter__avg12"])})
    return pd.DataFrame(rows).set_index("origin")


def item_metrics(df):
    """run_p2.metrics と同じ形だが、ナイーブ参照として avg12 も併記する。"""
    ok = np.isfinite(df["y"]) & np.isfinite(df["pred"]) & np.isfinite(df["y_prev"])
    d = df[ok]
    m = metrics(df)
    ok12 = np.isfinite(df["y"]) & np.isfinite(df["pred"]) & np.isfinite(df["naive_avg12"])
    d12 = df[ok12]
    m["naive_avg12_rmse"] = float(np.sqrt(np.mean((d12["naive_avg12"] - d12["y"]) ** 2))) if len(d12) else None
    m["naive_avg12_n"] = int(len(d12))
    m["onset_sse_share"] = onset_sse_share(df)
    return m


def common_paired(a_df, b_df, key):
    """同一月集合での paired t (a=候補、b=ベースライン)。"""
    return paired(a_df.reset_index(), b_df.reset_index(), key)


def recompute_0027():
    """0027 (W8_claims_v、S3 + claims_v 3本) を DEV1/OOS で再計算し、
    保存済み OOS 予測と一致することを確認する。"""
    w8 = json.load(open(os.path.join(BASE, "results_p2_wave8.json")))["results"]["W8_claims_v"]
    panel = pd.read_parquet(os.path.join(BASE, "panel_p2.parquet"))
    vint = pd.read_parquet(os.path.join(BASE, "panel_vint_mich_icsa.parquet"))
    FP = panel.copy()
    for c in CLAIMS_V:
        FP[c] = vint[c].reindex(FP.index)
    feats = SETS["S3_mh0"] + CLAIMS_V
    out = {}
    for tname, tcol in (("headline", "y_p2"), ("core", "y_p2_core")):
        params = w8[tname]["params"]
        dev_df = backtest(FP, feats, tcol, params, *DEV1)
        oos_df = backtest(FP, feats, tcol, params, *OOS2)
        saved = pd.read_parquet(os.path.join(BASE, f"pred_W8_claims_v_{tname}.parquet"))
        j = oos_df.set_index("origin").join(saved.set_index("origin"), lsuffix="_new", rsuffix="_saved")
        maxdiff = float(np.max(np.abs(j["pred_new"] - j["pred_saved"]))) if len(j) else float("nan")
        om = metrics(add_intervals(oos_df))
        pub = w8[tname]["oos"]["rmse"]
        print(f"0027 reproduction {tname}: DEV {metrics(dev_df)['rmse']:.6f} "
              f"OOS {om['rmse']:.6f} (published {pub:.6f}) maxdiff vs saved {maxdiff:.2e} "
              f"{'OK' if abs(om['rmse'] - pub) < 1e-9 and maxdiff < 1e-9 else 'MISMATCH'}", flush=True)
        assert abs(om["rmse"] - pub) < 1e-9 and maxdiff < 1e-9, f"EXP2-0027 {tname} reproduction failed"
        out[tname] = {"params": params, "dev_df": dev_df, "oos_df": oos_df}
    return out


def main():
    F = load_frame()
    F = build_item_frame(F)
    months = F.index
    dev_o = [t for t in months if DEV2[0] <= t <= DEV2[1]]
    oos_o = [t for t in months if OOS2[0] <= t <= OOS2[1]]
    # 特徴量の最初の有限月と可用性
    for c in ("shelter__lag1", "shelter__avg3", "shelter__avg12", "gap12", "zori_dist6"):
        print(f"feature {c}: first finite {F[c].first_valid_index().date() if F[c].first_valid_index() is not None else None}, "
              f"DEV {int(F.loc[dev_o, c].notna().sum())}/{len(dev_o)} "
              f"OOS {int(F.loc[oos_o, c].notna().sum())}/{len(oos_o)}", flush=True)
    print(f"shelter__mom NaN months: {[str(d.date())[:7] for d in F.index[F['shelter__mom'].isna()]]}", flush=True)

    base_feats = ["shelter__lag1", "shelter__avg3", "shelter__avg12"]
    arms = {
        "W39_shelter_base": base_feats,
        "W39_shelter_gap": base_feats + ["gap12"],
        "W39_shelter_dist6": base_feats + ["zori_dist6"],
    }
    item_res, arm_dfs = {}, {}
    for cname, feats in arms.items():
        df = item_backtest(F, feats, dev_o + oos_o)
        dev_df, oos_df = df.loc[dev_o], df.loc[oos_o]
        dm, om = item_metrics(dev_df), item_metrics(oos_df)
        cand = bool(dm["rmse"] < dm["naive_rmse"] and om["rmse"] < om["naive_rmse"])
        item_res[cname] = {"params": dict(PARAMS, features=feats, min_train=MIN_TRAIN),
                           "dev": dm, "oos": om, "candidate": cand}
        arm_dfs[cname] = df
        print(f"{cname}: DEV n {dm['n']} RMSE {dm['rmse']:.4f} (naive {dm['naive_rmse']:.4f}, "
              f"avg12 {dm['naive_avg12_rmse']:.4f}) | OOS n {om['n']} RMSE {om['rmse']:.4f} "
              f"(naive {om['naive_rmse']:.4f}, avg12 {om['naive_avg12_rmse']:.4f}) "
              f"onset {om.get('onset_rmse')} (n={om.get('onset_n')}) candidate {cand}", flush=True)
        df.to_parquet(os.path.join(BASE, f"pred_{cname}_shelter.parquet"))

    paired_all = {}
    for cname in ("W39_shelter_gap", "W39_shelter_dist6"):
        for seg, df_a, df_b in (("dev", arm_dfs[cname].loc[dev_o], arm_dfs["W39_shelter_base"].loc[dev_o]),
                                ("oos", arm_dfs[cname].loc[oos_o], arm_dfs["W39_shelter_base"].loc[oos_o])):
            paired_all.update(common_paired(df_a, df_b, f"{cname}_vs_base_{seg}"))
    print(json.dumps(paired_all, indent=1, default=str), flush=True)

    # ---------- 段階1のゲート判定 ----------
    gate = {}
    for cname in ("W39_shelter_gap", "W39_shelter_dist6"):
        oos_t = paired_all[f"{cname}_vs_base_oos"]["t"]
        dev_t = paired_all[f"{cname}_vs_base_dev"]["t"]
        oos_better = item_res[cname]["oos"]["rmse"] < item_res["W39_shelter_base"]["oos"]["rmse"]
        dev_better = item_res[cname]["dev"]["rmse"] < item_res["W39_shelter_base"]["dev"]["rmse"]
        passed = bool(oos_better and oos_t is not None and oos_t < -1.96 and dev_better)
        gate[cname] = {"passed": passed, "oos_t": oos_t, "dev_t": dev_t,
                       "oos_better": oos_better, "dev_better": dev_better}
        print(f"GATE {cname}: passed={passed} (oos_t={oos_t}, dev_t={dev_t}, "
              f"oos_better={oos_better}, dev_better={dev_better})", flush=True)
    passing = [c for c, g in gate.items() if g["passed"]]

    # ---------- 診断 EXP2-0122 ----------
    mz = {}
    for cname, df in arm_dfs.items():
        mz[cname] = {"dev": mz_diag(df.loc[dev_o, "y"], df.loc[dev_o, "pred"]),
                     "oos": mz_diag(df.loc[oos_o, "y"], df.loc[oos_o, "pred"])}
    feat_corr = {}
    for col in ("gap12", "zori_dist6", "zori__mom", "zori__avg3"):
        feat_corr[col] = {
            label: corr_rmse(F.loc[ms, col], F.loc[ms, "shelter__mom"])
            for label, ms in (("dev", dev_o), ("oos", oos_o))}
    gap_levels = {}
    for m in ("2021-04-01", "2020-04-01", "2022-06-01", "2026-10-01"):
        t = pd.Timestamp(m)
        gap_levels[m] = {"gap12": float(F.loc[t, "gap12"]) if np.isfinite(F.loc[t, "gap12"]) else None,
                         "zori_dist6": float(F.loc[t, "zori_dist6"]) if np.isfinite(F.loc[t, "zori_dist6"]) else None,
                         "shelter__mom": float(F.loc[t, "shelter__mom"]) if np.isfinite(F.loc[t, "shelter__mom"]) else None,
                         "shelter__avg12": float(F.loc[t, "shelter__avg12"]) if np.isfinite(F.loc[t, "shelter__avg12"]) else None}
    diag = {"mz": mz, "feature_corr_vs_shelter": feat_corr, "gap_levels": gap_levels,
            "gate": gate}

    # ---------- 段階2 (条件付き) ----------
    stage2 = None
    if passing:
        # ゲート通過腕がある場合のみ EXP2-0121 を registry に登録 (実行中) してから実行する。
        reg = json.load(open(os.path.join(BASE, "exp2_registry.json")))
        ids = {e["id"] for e in reg["experiments"]}
        assert "EXP2-0121" not in ids
        reg["experiments"].append({
            "id": "EXP2-0121", "set": "W39_shelter_surprise", "wave": 39, "diagnostic": False,
            "title": "S1段階2: 住居サプライズ (項目予測 − 0027 の織り込み分) ×0.45 をコア 0027 に加算",
            "design": "項目別サプライズ・フロンティア S1 段階2。段階1のゲートを通過した項目モデルの予測から、0027 が既に織り込んでいる部分 (implicit = a + b × ベースライン予測、(a,b) は起源より前の OOS 月での OLS、重なり24か月未満は調整なし) を差し引いたサプライズだけを、w=0.45 (事前固定、BLS 相対重要度の概算) でコア 0027 予測に加える。DEV 起源は調整なし。判定は 0027 との paired t (OOS 同一月) と 2021年4月での照合。",
            "status": "実行中", "verdict": "",
            "limitations": "段階1の正解は現在ビンテージの shelter 系列。w=0.45 は概算の事前固定値。"})
        json.dump(reg, open(os.path.join(BASE, "exp2_registry.json"), "w"), ensure_ascii=False, indent=1)
        print("registered EXP2-0121 (stage 2)", flush=True)

        ref0027 = recompute_0027()
        # 通過した腕が複数ある場合は OOS RMSE が小さい方を1つ選ぶ (事前固定の選択則)。
        best_arm = min(passing, key=lambda c: item_res[c]["oos"]["rmse"])
        print(f"stage2 arm: {best_arm}", flush=True)
        base_oos = arm_dfs["W39_shelter_base"].loc[oos_o]
        item_oos = arm_dfs[best_arm].loc[oos_o]
        ref_oos = ref0027["core"]["oos_df"].set_index("origin")
        rows, n_noadj, implicit_fits = [], 0, []
        for o in oos_o:
            y27 = float(ref_oos.loc[o, "y"]) if o in ref_oos.index else np.nan
            p27 = float(ref_oos.loc[o, "pred"]) if o in ref_oos.index else np.nan
            yp = float(ref_oos.loc[o, "y_prev"]) if o in ref_oos.index else np.nan
            prior = pd.DataFrame({"p27": ref_oos.loc[ref_oos.index < o, "pred"],
                                  "base": base_oos.loc[base_oos.index < o, "pred"]}).dropna()
            p_item = float(item_oos.loc[o, "pred"]) if np.isfinite(item_oos.loc[o, "pred"]) else np.nan
            p_base = float(base_oos.loc[o, "pred"]) if np.isfinite(base_oos.loc[o, "pred"]) else np.nan
            if len(prior) >= 24 and np.isfinite(p_item) and np.isfinite(p_base):
                X = np.column_stack([np.ones(len(prior)), prior["base"].values])
                coef, *_ = np.linalg.lstsq(X, prior["p27"].values, rcond=None)
                a, b = float(coef[0]), float(coef[1])
                pred_fit = X @ coef
                ss_res = float(np.sum((prior["p27"].values - pred_fit) ** 2))
                ss_tot = float(np.sum((prior["p27"].values - prior["p27"].mean()) ** 2))
                implicit_fits.append({"origin": str(o.date()), "a": a, "b": b,
                                      "r2": 1.0 - ss_res / ss_tot if ss_tot > 0 else None,
                                      "n_prior": int(len(prior))})
                implicit = a + b * p_base
                surprise = p_item - implicit
                new_pred = p27 + W_SURPRISE * surprise
            else:
                n_noadj += 1
                new_pred, surprise, implicit = p27, None, None
            rows.append({"origin": o, "y": y27, "pred": new_pred, "y_prev": yp,
                         "pred_0027": p27, "pred_item": p_item, "pred_base": p_base,
                         "surprise": surprise, "implicit": implicit})
        s2_oos = pd.DataFrame(rows).set_index("origin")
        s2_oos_i = add_intervals(s2_oos[["y", "pred", "y_prev"]].reset_index())
        # DEV は調整なし (0027 の DEV 予測そのまま。事前固定どおり)
        s2_dev = ref0027["core"]["dev_df"].copy()
        dm, om = metrics(s2_dev), metrics(s2_oos_i)
        om["onset_sse_share"] = onset_sse_share(s2_oos_i)
        cand = bool(dm["rmse"] < dm["naive_rmse"] and om["rmse"] < om["naive_rmse"])
        # 総合は 0027 と同一 (段階2はコアのみ変更)
        ref_h = ref0027["headline"]
        hm_dev, hm_oos = metrics(ref_h["dev_df"]), metrics(add_intervals(ref_h["oos_df"]))
        s2_oos.to_parquet(os.path.join(BASE, "pred_W39_shelter_surprise_core.parquet"))
        ref_h["oos_df"].to_parquet(os.path.join(BASE, "pred_W39_shelter_surprise_headline.parquet"))
        paired_all.update(paired(s2_oos_i, ref0027["core"]["oos_df"], "surprise_vs_0027_core_oos"))
        m202104 = s2_oos.loc[pd.Timestamp("2021-04-01")] if pd.Timestamp("2021-04-01") in s2_oos.index else None
        stage2 = {
            "arm": best_arm,
            "results": {"W39_shelter_surprise": {
                "headline": {"params": ref_h["params"], "dev": hm_dev, "oos": hm_oos, "candidate": False},
                "core": {"params": dict(ref0027["core"]["params"], surprise_weight=W_SURPRISE, stage1_arm=best_arm),
                         "dev": dm, "oos": om, "candidate": cand}}},
            "n_no_adjustment_origins": n_noadj,
            "implicit_fits_tail": implicit_fits[-3:] if implicit_fits else [],
            "implicit_r2_oos_mean": float(np.mean([f["r2"] for f in implicit_fits if f["r2"] is not None])) if implicit_fits else None,
            "implicit_b_last": implicit_fits[-1]["b"] if implicit_fits else None,
            "2021-04": ({k: (float(v) if v is not None and np.isfinite(v) else None)
                         for k, v in m202104.items()} if m202104 is not None else None),
        }
        print(f"stage2 {best_arm}: core DEV {dm['rmse']:.4f} OOS {om['rmse']:.4f} "
              f"(0027: DEV {metrics(ref0027['core']['dev_df'])['rmse']:.4f} "
              f"OOS {metrics(add_intervals(ref0027['core']['oos_df']))['rmse']:.4f}) "
              f"no-adjustment origins {n_noadj} candidate {cand}", flush=True)
        print(f"2021-04: {stage2['2021-04']}", flush=True)

    out = {"item_level": item_res, "paired": paired_all, "diagnostic": diag,
           "gate": gate, "stage2": stage2}
    if stage2 is not None:
        out["results"] = stage2["results"]
    json.dump(out, open(os.path.join(BASE, "results_p2_wave39.json"), "w"), ensure_ascii=False, indent=1, default=str)
    print("SAVED results_p2_wave39.json")


if __name__ == "__main__":
    main()
