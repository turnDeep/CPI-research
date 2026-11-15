"""フェーズ2 第40弾 (PHASE2.md の事前固定どおり)。
  項目別サプライズ・フロンティア S2 (中古車・新車) 第1波: 段階1 (項目レベル)。
  EXP2-0123 W40_used_early: 中古車項目モデル + 月初観測 Manheim
    (mh0__mom_l1, gd_manheim__mom2, gd_manheim__avg3)。当月 Manheim は使わない。
  EXP2-0124 W40_new_ppi: 新車項目モデル + PPI コア財ラグ
    (ppi_cg__mom_l1, ppi_cg__mom_l2)。当月の ragged 値は使わない。
  正解は cm2_used / cm2_new (初回公表値ベース、cells_p2.parquet)。
  ベースライン: 項目自身のラグ [lag1, avg3, avg12]。
  EXP2-0125 W40_surprise: 段階2、条件付き (段階1のゲート通過項目のみ)。
    新コア予測 = 0027 予測 + Σ w_item × surprise_item。
    surprise = 項目モデル予測 − implicit。implicit = a + b × ベースライン予測で、
    (a, b) は起源より前の OOS 月での OLS。重なり24か月未満の起源は調整なし。
    w_used = 0.02、w_new = 0.045 (事前固定、BLS 相対重要度の概算)。
    DEV 起源は調整なし (0027 の DEV 予測そのまま)。
  EXP2-0126 W40_diag: 診断。項目モデルの MZ 回帰、候補特徴量と項目正解の
    相関、Manheim・PPI コア財の水準、(段階2実施時は) 項目ごとの implicit
    回帰の R2 と b。
モデル: ElasticNet (alpha 0.03 / l1_ratio 0.2、0027 のコア選定値を共用)、
  拡大起源・毎月再学習・ew60、MIN_TRAIN=36、DEV2/OOS2。
公開上の注意: 段階1の結果は項目レベル (中古車・新車) のため、
  results_p2_wave40.json では "results" (総合/コア) には入れず "item_level"
  に置く。publish_phase2.py は "results" のみを集計するため、項目 RMSE が
  コアのランキングに混ざらない。段階2 (0125) のみ "results" に総合/コアで
  入れる (総合は 0027 と同一)。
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
PARAMS = {"alpha": 0.03, "l1_ratio": 0.2}   # 0027 のコア選定値 (項目モデル用に共用)
MIN_TRAIN = 36
W_SURPRISE = {"used": 0.02, "new": 0.045}  # 事前固定: コア内の項目割合 (BLS 相対重要度の概算)
CLAIMS_V = ["icsa__chg1_v", "icsa__peakdrop12_v", "icsa__dev36_v"]
DEV1 = ("2008-01-01", "2019-12-01")  # 0027 の DEV (第1弾・第8弾と同じ)

ITEMS = {
    "used": {"target": "cm2_used",
             "base_feats": ["used__lag1", "used__avg3", "used__avg12"],
             "cand_feats": ["mh0__mom_l1", "gd_manheim__mom2", "gd_manheim__avg3"],
             "arm": "W40_used_early", "exp": "EXP2-0123"},
    "new": {"target": "cm2_new",
            "base_feats": ["new__lag1", "new__avg3", "new__avg12"],
            "cand_feats": ["ppi_cg__mom_l1", "ppi_cg__mom_l2"],
            "arm": "W40_new_ppi", "exp": "EXP2-0124"},
}


def build_item_frame(F):
    C = pd.read_parquet(os.path.join(BASE, "cells_p2.parquet"))
    P = pd.read_parquet(os.path.join(BASE, "panel_p2.parquet"))
    A = pd.read_parquet(os.path.join(BASE, "r2_audit_inputs.parquet"))
    # gd_manheim__avg3 が mh0__mom の shift(1) の3か月平均と一致することを照合
    mh = P["mh0__mom"]
    avg3_lag1 = mh.shift(1).rolling(3, min_periods=2).mean()
    j = pd.concat([P["gd_manheim__avg3"].rename("g"), avg3_lag1.rename("a")], axis=1).dropna()
    assert np.allclose(j["g"], j["a"], equal_nan=True), "gd_manheim__avg3 mismatch"
    print(f"manheim avg3 check OK: {len(j)} overlapping months", flush=True)
    for c in ("cm2_used", "used__lag1", "used__avg3", "used__avg12",
              "cm2_new", "new__lag1", "new__avg3", "new__avg12"):
        F[c] = C[c]
    for c in ("mh0__mom_l1", "gd_manheim__mom2", "gd_manheim__avg3"):
        F[c] = P[c]
    ppi = A["ppi_coregoods__mom"]
    F["ppi_cg__mom_l1"] = ppi.shift(1)
    F["ppi_cg__mom_l2"] = ppi.shift(2)
    return F


def item_backtest(F, feats, target, origins):
    """項目モデルの拡大起源バックテスト。"""
    rows = []
    lag1_col = {"cm2_used": "used__lag1", "cm2_new": "new__lag1"}[target]
    avg12_col = {"cm2_used": "used__avg12", "cm2_new": "new__avg12"}[target]
    for o in origins:
        p = fit_pred_min(F, feats, target, o, PARAMS, MIN_TRAIN)
        rows.append({"origin": o, "y": float(F.loc[o, target]),
                     "pred": p,
                     "y_prev": float(F.loc[o, lag1_col]),
                     "naive_avg12": float(F.loc[o, avg12_col])})
    return pd.DataFrame(rows).set_index("origin")


def item_metrics(df):
    """run_p2.metrics と同じ形だが、ナイーブ参照として avg12 も併記する。"""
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
    for c in ("used__lag1", "used__avg3", "used__avg12", "mh0__mom_l1",
              "gd_manheim__mom2", "gd_manheim__avg3",
              "new__lag1", "new__avg3", "new__avg12",
              "ppi_cg__mom_l1", "ppi_cg__mom_l2"):
        print(f"feature {c}: first finite {F[c].first_valid_index().date() if F[c].first_valid_index() is not None else None}, "
              f"DEV {int(F.loc[dev_o, c].notna().sum())}/{len(dev_o)} "
              f"OOS {int(F.loc[oos_o, c].notna().sum())}/{len(oos_o)}", flush=True)
    for t in ("cm2_used", "cm2_new"):
        print(f"{t} NaN months: {[str(d.date())[:7] for d in F.index[F[t].isna()] if d >= pd.Timestamp('2016-01-01')]}", flush=True)

    item_res, arm_dfs = {}, {}
    for item, spec in ITEMS.items():
        target = spec["target"]
        arms = {
            f"W40_{item}_base": spec["base_feats"],
            spec["arm"]: spec["base_feats"] + spec["cand_feats"],
        }
        for cname, feats in arms.items():
            df = item_backtest(F, feats, target, dev_o + oos_o)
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
            df.to_parquet(os.path.join(BASE, f"pred_{cname}_{item}.parquet"))

    paired_all = {}
    for item, spec in ITEMS.items():
        cname = spec["arm"]
        for seg, df_a, df_b in (("dev", arm_dfs[cname].loc[dev_o], arm_dfs[f"W40_{item}_base"].loc[dev_o]),
                                ("oos", arm_dfs[cname].loc[oos_o], arm_dfs[f"W40_{item}_base"].loc[oos_o])):
            paired_all.update(common_paired(df_a, df_b, f"{cname}_vs_base_{seg}"))
    print(json.dumps(paired_all, indent=1, default=str), flush=True)

    # ---------- 段階1のゲート判定 ----------
    gate = {}
    for item, spec in ITEMS.items():
        cname = spec["arm"]
        oos_t = paired_all[f"{cname}_vs_base_oos"]["t"]
        dev_t = paired_all[f"{cname}_vs_base_dev"]["t"]
        oos_better = item_res[cname]["oos"]["rmse"] < item_res[f"W40_{item}_base"]["oos"]["rmse"]
        dev_better = item_res[cname]["dev"]["rmse"] < item_res[f"W40_{item}_base"]["dev"]["rmse"]
        passed = bool(oos_better and oos_t is not None and oos_t < -1.96 and dev_better)
        gate[cname] = {"passed": passed, "oos_t": oos_t, "dev_t": dev_t,
                       "oos_better": oos_better, "dev_better": dev_better}
        print(f"GATE {cname}: passed={passed} (oos_t={oos_t}, dev_t={dev_t}, "
              f"oos_better={oos_better}, dev_better={dev_better})", flush=True)
    passing = [item for item, spec in ITEMS.items() if gate[spec["arm"]]["passed"]]

    # ---------- 診断 EXP2-0126 ----------
    mz = {}
    for cname, df in arm_dfs.items():
        mz[cname] = {"dev": mz_diag(df.loc[dev_o, "y"], df.loc[dev_o, "pred"]),
                     "oos": mz_diag(df.loc[oos_o, "y"], df.loc[oos_o, "pred"])}
    feat_corr = {}
    for col, target in (("mh0__mom_l1", "cm2_used"), ("gd_manheim__mom2", "cm2_used"),
                        ("gd_manheim__avg3", "cm2_used"),
                        ("ppi_cg__mom_l1", "cm2_new"), ("ppi_cg__mom_l2", "cm2_new")):
        feat_corr[col] = {
            label: corr_rmse(F.loc[ms, col], F.loc[ms, target])
            for label, ms in (("dev", dev_o), ("oos", oos_o))}
    levels = {}
    for m in ("2021-04-01", "2021-06-01", "2022-06-01", "2026-10-01"):
        t = pd.Timestamp(m)
        levels[m] = {c: (float(F.loc[t, c]) if np.isfinite(F.loc[t, c]) else None)
                     for c in ("cm2_used", "cm2_new", "mh0__mom_l1", "gd_manheim__mom2",
                               "gd_manheim__avg3", "ppi_cg__mom_l1", "ppi_cg__mom_l2",
                               "used__avg12", "new__avg12")}
    diag = {"mz": mz, "feature_corr_vs_item": feat_corr, "levels": levels,
            "gate": gate}

    # ---------- 段階2 (条件付き) ----------
    stage2 = None
    if passing:
        reg = json.load(open(os.path.join(BASE, "exp2_registry.json")))
        ids = {e["id"] for e in reg["experiments"]}
        assert "EXP2-0125" in ids  # 事前登録済み (実行中)
        ref0027 = recompute_0027()
        ref_oos = ref0027["core"]["oos_df"].set_index("origin")
        rows, n_noadj, implicit_fits = [], 0, {}
        for o in oos_o:
            y27 = float(ref_oos.loc[o, "y"]) if o in ref_oos.index else np.nan
            p27 = float(ref_oos.loc[o, "pred"]) if o in ref_oos.index else np.nan
            yp = float(ref_oos.loc[o, "y_prev"]) if o in ref_oos.index else np.nan
            row = {"origin": o, "y": y27, "pred": p27, "y_prev": yp, "pred_0027": p27}
            new_pred = p27
            for item in passing:
                spec = ITEMS[item]
                base_oos = arm_dfs[f"W40_{item}_base"].loc[oos_o]
                item_oos = arm_dfs[spec["arm"]].loc[oos_o]
                prior = pd.DataFrame({"p27": ref_oos.loc[ref_oos.index < o, "pred"],
                                      "base": base_oos.loc[base_oos.index < o, "pred"]}).dropna()
                p_item = float(item_oos.loc[o, "pred"]) if np.isfinite(item_oos.loc[o, "pred"]) else np.nan
                p_base = float(base_oos.loc[o, "pred"]) if np.isfinite(base_oos.loc[o, "pred"]) else np.nan
                row[f"pred_item_{item}"] = p_item
                row[f"pred_base_{item}"] = p_base
                if len(prior) >= 24 and np.isfinite(p_item) and np.isfinite(p_base):
                    X = np.column_stack([np.ones(len(prior)), prior["base"].values])
                    coef, *_ = np.linalg.lstsq(X, prior["p27"].values, rcond=None)
                    a, b = float(coef[0]), float(coef[1])
                    pred_fit = X @ coef
                    ss_res = float(np.sum((prior["p27"].values - pred_fit) ** 2))
                    ss_tot = float(np.sum((prior["p27"].values - prior["p27"].mean()) ** 2))
                    implicit_fits.setdefault(item, []).append(
                        {"origin": str(o.date()), "a": a, "b": b,
                         "r2": 1.0 - ss_res / ss_tot if ss_tot > 0 else None,
                         "n_prior": int(len(prior))})
                    implicit = a + b * p_base
                    surprise = p_item - implicit
                    row[f"surprise_{item}"] = surprise
                    row[f"implicit_{item}"] = implicit
                    new_pred = new_pred + W_SURPRISE[item] * surprise
                else:
                    n_noadj += 1
                    row[f"surprise_{item}"] = None
                    row[f"implicit_{item}"] = None
            row["pred"] = new_pred
            rows.append(row)
        s2_oos = pd.DataFrame(rows).set_index("origin")
        s2_oos_i = add_intervals(s2_oos[["y", "pred", "y_prev"]].reset_index())
        s2_dev = ref0027["core"]["dev_df"].copy()  # DEV は調整なし (0027 の DEV 予測そのまま)
        dm, om = metrics(s2_dev), metrics(s2_oos_i)
        om["onset_sse_share"] = onset_sse_share(s2_oos_i)
        cand = bool(dm["rmse"] < dm["naive_rmse"] and om["rmse"] < om["naive_rmse"])
        ref_h = ref0027["headline"]
        hm_dev, hm_oos = metrics(ref_h["dev_df"]), metrics(add_intervals(ref_h["oos_df"]))
        s2_oos.to_parquet(os.path.join(BASE, "pred_W40_surprise_core.parquet"))
        ref_h["oos_df"].to_parquet(os.path.join(BASE, "pred_W40_surprise_headline.parquet"))
        paired_all.update(paired(s2_oos_i, ref0027["core"]["oos_df"], "surprise_vs_0027_core_oos"))
        m202104 = s2_oos.loc[pd.Timestamp("2021-04-01")] if pd.Timestamp("2021-04-01") in s2_oos.index else None
        stage2 = {
            "items": passing,
            "results": {"W40_surprise": {
                "headline": {"params": ref_h["params"], "dev": hm_dev, "oos": hm_oos, "candidate": False},
                "core": {"params": dict(ref0027["core"]["params"],
                                        surprise_weights={i: W_SURPRISE[i] for i in passing},
                                        stage1_arms=[ITEMS[i]["arm"] for i in passing]),
                         "dev": dm, "oos": om, "candidate": cand}}},
            "n_no_adjustment_origins": n_noadj,
            "implicit_fits_tail": {i: (implicit_fits[i][-3:] if i in implicit_fits else []) for i in passing},
            "implicit_r2_oos_mean": {i: float(np.mean([f["r2"] for f in implicit_fits[i] if f["r2"] is not None])) if i in implicit_fits and implicit_fits[i] else None for i in passing},
            "implicit_b_last": {i: (implicit_fits[i][-1]["b"] if i in implicit_fits and implicit_fits[i] else None) for i in passing},
            "2021-04": ({k: (float(v) if v is not None and np.isfinite(v) else None)
                         for k, v in m202104.items()} if m202104 is not None else None),
        }
        print(f"stage2 {passing}: core DEV {dm['rmse']:.4f} OOS {om['rmse']:.4f} "
              f"(0027: DEV {metrics(ref0027['core']['dev_df'])['rmse']:.4f} "
              f"OOS {metrics(add_intervals(ref0027['core']['oos_df']))['rmse']:.4f}) "
              f"no-adjustment origins {n_noadj} candidate {cand}", flush=True)
        print(f"2021-04: {stage2['2021-04']}", flush=True)

    out = {"item_level": item_res, "paired": paired_all, "diagnostic": diag,
           "gate": gate, "stage2": stage2}
    if stage2 is not None:
        out["results"] = stage2["results"]
    json.dump(out, open(os.path.join(BASE, "results_p2_wave40.json"), "w"), ensure_ascii=False, indent=1, default=str)
    print("SAVED results_p2_wave40.json")


if __name__ == "__main__":
    main()
