"""フェーズ2 第45弾 (PHASE2.md の事前固定どおり)。
  測定対応フロンティア P1 の第2波: 自動車保険の段階1再測定 (初回値正解)。
  EXP2-0142 W45_auto_base (ベースライン): 項目モデル =
    [auto__lag1, auto__avg3, auto__avg12]。正解は第44弾で再構成した
    自動車保険の初回値 SA 前月比 (firstrel_auto.csv の
    sa_mom_firstrel_series)。
  EXP2-0143 W45_auto_ppi (候補): ベースライン + 締切時点ビンテージの
    PPI 損害保険ラグ [ppi_cas__mom_l1, ppi_cas__mom_l2]
    (ppi_deadline_vint_auto.parquet、第43弾と同じ方法)。
  EXP2-0144 W45_surprise (候補): 段階2。自動車保険のサプライズを 0027
    コアに加算。段階1の結果にかかわらず実行する (改訂3 §5、第43弾と同じ)。
    w_auto = 0.034 (事前固定)。
  EXP2-0145 W45_diag (診断): MZ 回帰、相関、PPI 水準、初回値と現在
    ビンテージ正解の比較 (第44弾の報告値)、ALFRED カバレッジ。
  第42弾との違い: 正解が現在ビンテージ SA から初回値 SA へ、PPI 入力が
  現行ビンテージから締切時点ビンテージへ。両者の分離は本波では行わない。
モデル: ElasticNet (alpha 0.03 / l1_ratio 0.2、0027 のコア選定値を共用)、
  拡大起源・毎月再学習・ew60、MIN_TRAIN=36、DEV2/OOS2。
公開上の注意: 段階1の結果は項目レベルのため、results_p2_wave45.json では
  "results" (総合/コア) には入れず "item_level" に置く。段階2 (0144)
  のみ "results" に総合/コアで入れる (総合は 0027 と同一)。
"""
import json
import os

import numpy as np
import pandas as pd

from run_p2 import add_intervals, metrics, backtest, SETS
from run_p2_wave2 import DEV as DEV2, OOS as OOS2, load_frame, enet
from run_p2_wave28 import paired, onset_sse_share
from run_p2_wave31 import fit_pred_min, mz_diag, corr_rmse

BASE = os.path.dirname(os.path.abspath(__file__))
PARAMS = {"alpha": 0.03, "l1_ratio": 0.2}   # 0027 のコア選定値 (項目モデル用に共用)
MIN_TRAIN = 36
W_SURPRISE = {"auto": 0.034}  # 事前固定: コア内の項目割合
CLAIMS_V = ["icsa__chg1_v", "icsa__peakdrop12_v", "icsa__dev36_v"]
DEV1 = ("2008-01-01", "2019-12-01")  # 0027 の DEV (第1弾・第8弾と同じ)
TARGET = "fr_auto"
BASE_FEATS = ["auto__lag1", "auto__avg3", "auto__avg12"]
CAND_FEATS = ["ppi_cas__mom_l1", "ppi_cas__mom_l2"]


def lag_avg(m, prefix):
    """項目の前月比 m から lag1 / avg3 / avg12 を作る (第39〜43弾と同じ定義)。"""
    lag1 = m.shift(1)
    return {
        f"{prefix}__lag1": lag1,
        f"{prefix}__avg3": lag1.rolling(3, min_periods=2).mean(),
        f"{prefix}__avg12": lag1.rolling(12, min_periods=6).mean(),
    }


def build_item_frame(F):
    # firstrel_auto.csv は run_p2_wave44.py が index 付きで保存したため、
    # 月は 'month' 列ではなく index (Unnamed: 0) にある。I/O のみの扱い。
    fa = pd.read_csv(os.path.join(BASE, "firstrel_auto.csv"), index_col=0, parse_dates=True)
    fa.index = pd.to_datetime(fa.index)
    fa.index.name = "month"
    fr = fa["sa_mom_firstrel_series"]
    ppi = pd.read_parquet(os.path.join(BASE, "ppi_deadline_vint_auto.parquet"))
    F[TARGET] = fr.reindex(F.index)
    for k, v in lag_avg(fr, "auto").items():
        F[k] = v.reindex(F.index)
    for c in CAND_FEATS:
        F[c] = ppi[c].reindex(F.index)
    return F, fa


def item_backtest(F, feats, target, origins):
    rows = []
    for o in origins:
        p = fit_pred_min(F, feats, target, o, PARAMS, MIN_TRAIN)
        rows.append({"origin": o, "y": float(F.loc[o, target]),
                     "pred": p,
                     "y_prev": float(F.loc[o, "auto__lag1"]),
                     "naive_avg12": float(F.loc[o, "auto__avg12"])})
    return pd.DataFrame(rows).set_index("origin")


def item_metrics(df):
    m = metrics(df)
    ok12 = np.isfinite(df["y"]) & np.isfinite(df["pred"]) & np.isfinite(df["naive_avg12"])
    d12 = df[ok12]
    m["naive_avg12_rmse"] = float(np.sqrt(np.mean((d12["naive_avg12"] - d12["y"]) ** 2))) if len(d12) else None
    m["naive_avg12_n"] = int(len(d12))
    m["onset_sse_share"] = onset_sse_share(df)
    return m


def common_paired(a_df, b_df, key):
    return paired(a_df.reset_index(), b_df.reset_index(), key)


def recompute_0027():
    """0027 (W8_claims_v、S3 + claims_v 3本) を DEV1/OOS で再計算し、
    保存済み OOS 予測と一致することを確認する (第41・43弾と同じ)。"""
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
    F, fa = build_item_frame(F)
    months = F.index
    dev_o = [t for t in months if DEV2[0] <= t <= DEV2[1]]
    oos_o = [t for t in months if OOS2[0] <= t <= OOS2[1]]
    for c in BASE_FEATS + CAND_FEATS:
        print(f"feature {c}: first finite {F[c].first_valid_index().date() if F[c].first_valid_index() is not None else None}, "
              f"DEV {int(F.loc[dev_o, c].notna().sum())}/{len(dev_o)} "
              f"OOS {int(F.loc[oos_o, c].notna().sum())}/{len(oos_o)}", flush=True)
    print(f"{TARGET} NaN months (>=2016): {[str(d.date())[:7] for d in F.index[F[TARGET].isna()] if d >= pd.Timestamp('2016-01-01')]}", flush=True)

    item_res, arm_dfs = {}, {}
    # ---------- 段階1 ----------
    arms = {"W45_auto_base": BASE_FEATS,
            "W45_auto_ppi": BASE_FEATS + CAND_FEATS}
    for cname, feats in arms.items():
        df = item_backtest(F, feats, TARGET, dev_o + oos_o)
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
        df.to_parquet(os.path.join(BASE, f"pred_{cname}_auto.parquet"))

    paired_all = {}
    for seg, df_a, df_b in (("dev", arm_dfs["W45_auto_ppi"].loc[dev_o], arm_dfs["W45_auto_base"].loc[dev_o]),
                            ("oos", arm_dfs["W45_auto_ppi"].loc[oos_o], arm_dfs["W45_auto_base"].loc[oos_o])):
        paired_all.update(common_paired(df_a, df_b, f"W45_auto_ppi_vs_base_{seg}"))
    print(json.dumps(paired_all, indent=1, default=str), flush=True)

    # ---------- 診断 EXP2-0145 ----------
    rep44 = json.load(open(os.path.join(BASE, "auto_firstrel_report.json")))
    rep_ppi = json.load(open(os.path.join(BASE, "ppi_deadline_auto_report.json")))
    mz = {}
    for cname, df in arm_dfs.items():
        mz[cname] = {"dev": mz_diag(df.loc[dev_o, "y"], df.loc[dev_o, "pred"]),
                     "oos": mz_diag(df.loc[oos_o, "y"], df.loc[oos_o, "pred"])}
    feat_corr = {}
    for col in CAND_FEATS:
        feat_corr[col] = {
            label: corr_rmse(F.loc[ms, col], F.loc[ms, TARGET])
            for label, ms in (("dev", dev_o), ("oos", oos_o))}
    levels = {}
    for m in ("2021-04-01", "2021-06-01", "2022-06-01", "2026-10-01"):
        t = pd.Timestamp(m)
        levels[m] = {c: (float(F.loc[t, c]) if np.isfinite(F.loc[t, c]) else None)
                     for c in (TARGET, "ppi_cas__mom_l1", "ppi_cas__mom_l2",
                               "auto__avg12")}
    diag = {"mz": mz, "feature_corr_vs_item": feat_corr, "levels": levels,
            "firstrel_vs_current": rep44.get("vs_current_vintage"),
            "firstrel_coverage": rep44.get("coverage"),
            "ppi_deadline": rep_ppi}

    # ---------- 段階2 (自動車保険、段階1ゲートなし・事前固定の判定基準) ----------
    reg = json.load(open(os.path.join(BASE, "exp2_registry.json")))
    ids = {e["id"] for e in reg["experiments"]}
    assert "EXP2-0144" in ids  # 事前登録済み (実行中)
    ref0027 = recompute_0027()
    ref_oos = ref0027["core"]["oos_df"].set_index("origin")
    rows, n_noadj, implicit_fits = [], 0, {}
    for o in oos_o:
        y27 = float(ref_oos.loc[o, "y"]) if o in ref_oos.index else np.nan
        p27 = float(ref_oos.loc[o, "pred"]) if o in ref_oos.index else np.nan
        yp = float(ref_oos.loc[o, "y_prev"]) if o in ref_oos.index else np.nan
        row = {"origin": o, "y": y27, "pred": p27, "y_prev": yp, "pred_0027": p27}
        new_pred = p27
        base_oos = arm_dfs["W45_auto_base"].loc[oos_o]
        item_oos = arm_dfs["W45_auto_ppi"].loc[oos_o]
        prior = pd.DataFrame({"p27": ref_oos.loc[ref_oos.index < o, "pred"],
                              "base": base_oos.loc[base_oos.index < o, "pred"]}).dropna()
        p_item = float(item_oos.loc[o, "pred"]) if np.isfinite(item_oos.loc[o, "pred"]) else np.nan
        p_base = float(base_oos.loc[o, "pred"]) if np.isfinite(base_oos.loc[o, "pred"]) else np.nan
        row["pred_item_auto"] = p_item
        row["pred_base_auto"] = p_base
        if len(prior) >= 24 and np.isfinite(p_item) and np.isfinite(p_base):
            X = np.column_stack([np.ones(len(prior)), prior["base"].values])
            coef, *_ = np.linalg.lstsq(X, prior["p27"].values, rcond=None)
            a, b = float(coef[0]), float(coef[1])
            pred_fit = X @ coef
            ss_res = float(np.sum((prior["p27"].values - pred_fit) ** 2))
            ss_tot = float(np.sum((prior["p27"].values - prior["p27"].mean()) ** 2))
            implicit_fits.setdefault("auto", []).append(
                {"origin": str(o.date()), "a": a, "b": b,
                 "r2": 1.0 - ss_res / ss_tot if ss_tot > 0 else None,
                 "n_prior": int(len(prior))})
            implicit = a + b * p_base
            surprise = p_item - implicit
            row["surprise_auto"] = surprise
            row["implicit_auto"] = implicit
            new_pred = new_pred + W_SURPRISE["auto"] * surprise
        else:
            n_noadj += 1
            row["surprise_auto"] = None
            row["implicit_auto"] = None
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
    s2_oos.to_parquet(os.path.join(BASE, "pred_W45_surprise_core.parquet"))
    ref_h["oos_df"].to_parquet(os.path.join(BASE, "pred_W45_surprise_headline.parquet"))
    paired_all.update(paired(s2_oos_i, ref0027["core"]["oos_df"], "surprise_vs_0027_core_oos"))
    m202104 = s2_oos.loc[pd.Timestamp("2021-04-01")] if pd.Timestamp("2021-04-01") in s2_oos.index else None
    # E[z²]−2E[ez] の分解 (サプライズが定義された OOS 月)。
    ez_decomp = {}
    e = (s2_oos["y"] - s2_oos["pred_0027"])
    z = W_SURPRISE["auto"] * s2_oos["surprise_auto"]
    j = pd.concat([e.rename("e"), z.rename("z")], axis=1).dropna()
    if len(j):
        ez_decomp["auto"] = {
            "n": int(len(j)),
            "E_z2": float(np.mean(j["z"] ** 2)),
            "E_ez": float(np.mean(j["e"] * j["z"])),
            "E_z2_minus_2E_ez": float(np.mean(j["z"] ** 2) - 2 * np.mean(j["e"] * j["z"])),
        }
    else:
        ez_decomp["auto"] = {"n": 0, "E_z2": None, "E_ez": None, "E_z2_minus_2E_ez": None}
    stage2 = {
        "items": ["auto"],
        "results": {"W45_surprise": {
            "headline": {"params": ref_h["params"], "dev": hm_dev, "oos": hm_oos, "candidate": False},
            "core": {"params": dict(ref0027["core"]["params"],
                                    surprise_weights={"auto": W_SURPRISE["auto"]},
                                    stage1_arms=["W45_auto_ppi"]),
                     "dev": dm, "oos": om, "candidate": cand}}},
        "n_no_adjustment_origins": n_noadj,
        "implicit_fits_tail": {"auto": (implicit_fits["auto"][-3:] if "auto" in implicit_fits else [])},
        "implicit_r2_oos_mean": {"auto": float(np.mean([f["r2"] for f in implicit_fits["auto"] if f["r2"] is not None])) if "auto" in implicit_fits and implicit_fits["auto"] else None},
        "implicit_b_last": {"auto": (implicit_fits["auto"][-1]["b"] if "auto" in implicit_fits and implicit_fits["auto"] else None)},
        "ez_decomposition": ez_decomp,
        "2021-04": ({k: (float(v) if v is not None and np.isfinite(v) else None)
                     for k, v in m202104.items()} if m202104 is not None else None),
    }
    print(f"stage2 auto: core DEV {dm['rmse']:.4f} OOS {om['rmse']:.4f} "
          f"(0027: DEV {metrics(ref0027['core']['dev_df'])['rmse']:.4f} "
          f"OOS {metrics(add_intervals(ref0027['core']['oos_df']))['rmse']:.4f}) "
          f"no-adjustment origins {n_noadj} candidate {cand}", flush=True)
    print(f"2021-04: {stage2['2021-04']}", flush=True)
    print(f"E[z2]-2E[ez]: {json.dumps(ez_decomp, ensure_ascii=False)}", flush=True)

    out = {"item_level": item_res, "paired": paired_all, "diagnostic": diag,
           "stage2": stage2, "results": stage2["results"]}
    json.dump(out, open(os.path.join(BASE, "results_p2_wave45.json"), "w"), ensure_ascii=False, indent=1, default=str)
    print("SAVED results_p2_wave45.json")


if __name__ == "__main__":
    main()
