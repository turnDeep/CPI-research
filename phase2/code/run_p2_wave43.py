"""フェーズ2 第43弾 (PHASE2.md の事前固定どおり)。
  測定対応フロンティア P1 の第1波: 段階1を初回値正解で測り直す。
  EXP2-0135 W43_shelter_diag (診断): 住居。ベースライン + gap12 / dist6
    (ZORI は現行ビンテージのため診断専用、段階2には進めない)。
  EXP2-0136 W43_air_ppi (候補): 航空。ベースライン + PPI 定期航空ラグ
    (締切時点ビンテージ)。
  EXP2-0137 W43_lodg_ppi (候補): 宿泊。ベースライン + PPI ホテルラグ
    (締切時点ビンテージ)。
  EXP2-0138 W43_health_ppi (候補): 医療保険。ベースライン + PPI 健康保険
    業者ラグ (締切時点ビンテージ)。正解は NSA 現行 = 初回値とみなす。
  EXP2-0139 W43_surprise (候補): 段階2。候補項目 (航空・宿泊・医療保険)
    のサプライズを 0027 コアに加算。段階1の結果にかかわらず実行する
    (改訂3 §5・§6)。判定は 0027 との paired t + E[z²]−2E[ez] 分解 +
    2021年4月での照合。
  EXP2-0140 W43_diag (診断): MZ 回帰、相関、PPI 水準、初回値と現在
    ビンテージ正解の比較、ALFRED カバレッジ、自動車保険の欠落。
  自動車保険は ALFRED にビンテージが存在しないため本波では対象外
  (P1 の欠落として診断に記録)。
モデル: ElasticNet (alpha 0.03 / l1_ratio 0.2、0027 のコア選定値を共用)、
  拡大起源・毎月再学習・ew60、MIN_TRAIN=36、DEV2/OOS2。
公開上の注意: 段階1の結果は項目レベルのため、results_p2_wave43.json では
  "results" (総合/コア) には入れず "item_level" に置く。段階2 (0139)
  のみ "results" に総合/コアで入れる (総合は 0027 と同一)。
"""
import glob
import json
import os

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
W_SURPRISE = {"air": 0.006, "lodg": 0.013, "health": 0.011}  # 事前固定: コア内の項目割合
CLAIMS_V = ["icsa__chg1_v", "icsa__peakdrop12_v", "icsa__dev36_v"]
DEV1 = ("2008-01-01", "2019-12-01")  # 0027 の DEV (第1弾・第8弾と同じ)

ITEMS = {
    "shelter": {"target": "fr_shelter",
                "base_feats": ["sh__lag1", "sh__avg3", "sh__avg12"],
                "cand_feats": None,  # 診断腕は別扱い (gap12 / dist6)
                "arm": "W43_shelter_diag", "exp": "EXP2-0135"},
    "air": {"target": "fr_air",
            "base_feats": ["air__lag1", "air__avg3", "air__avg12"],
            "cand_feats": ["ppi_air__mom_l1", "ppi_air__mom_l2"],
            "arm": "W43_air_ppi", "exp": "EXP2-0136"},
    "lodg": {"target": "fr_lodg",
             "base_feats": ["lodg__lag1", "lodg__avg3", "lodg__avg12"],
             "cand_feats": ["ppi_hot__mom_l1", "ppi_hot__mom_l2"],
             "arm": "W43_lodg_ppi", "exp": "EXP2-0137"},
    "health": {"target": "fr_health",
               "base_feats": ["health__lag1", "health__avg3", "health__avg12"],
               "cand_feats": ["ppi_health__mom_l1", "ppi_health__mom_l2"],
               "arm": "W43_health_ppi", "exp": "EXP2-0138"},
}
CANDIDATE_ITEMS = ["air", "lodg", "health"]  # 段階2の対象 (住居は診断専用のため除外)
LAG1_COL = {"fr_shelter": "sh__lag1", "fr_air": "air__lag1",
            "fr_lodg": "lodg__lag1", "fr_health": "health__lag1"}
AVG12_COL = {"fr_shelter": "sh__avg12", "fr_air": "air__avg12",
             "fr_lodg": "lodg__avg12", "fr_health": "health__avg12"}


def lag_avg(m, prefix):
    """項目の前月比 m から lag1 / avg3 / avg12 を作る (第39〜42弾と同じ定義)。"""
    lag1 = m.shift(1)
    return {
        f"{prefix}__lag1": lag1,
        f"{prefix}__avg3": lag1.rolling(3, min_periods=2).mean(),
        f"{prefix}__avg12": lag1.rolling(12, min_periods=6).mean(),
    }


def read_fred_level(path, col):
    df = pd.read_csv(path)
    dcol = "date" if "date" in df.columns else "observation_date"
    df[dcol] = pd.to_datetime(df[dcol])
    return df.set_index(dcol)[col].astype(float).sort_index()


def build_item_frame(F):
    # firstrel_items.csv は build_p1_firstrel.py が index_label なしで保存した
    # ため、月は 'month' 列ではなく index (Unnamed: 0) にある。I/O のみの修正。
    fr = pd.read_csv(os.path.join(BASE, "firstrel_items.csv"), index_col=0, parse_dates=True)
    fr.index = pd.to_datetime(fr.index)
    fr.index.name = "month"
    ppi = pd.read_parquet(os.path.join(BASE, "ppi_deadline_vint.parquet"))
    A = pd.read_parquet(os.path.join(BASE, "r2_audit_inputs.parquet"))
    Z = pd.read_parquet(os.path.join(BASE, "zori_features.parquet"))
    # 住居: 初回値系列からラグを計算。ZORI は現行ビンテージ (診断専用)。
    sm = fr["fr_shelter"].reindex(F.index)
    F["fr_shelter"] = sm
    for k, v in lag_avg(sm, "sh").items():
        F[k] = v.reindex(F.index)
    z = Z["zori__mom"]
    F["zori__mom"] = z.reindex(F.index)
    F["zori_dist6"] = z.rolling(6, min_periods=3).mean().reindex(F.index)
    g = z - sm.shift(1)
    F["gap12"] = g.rolling(12, min_periods=6).sum().reindex(F.index)
    # 航空・宿泊: 初回値系列 + 締切時点ビンテージ PPI。
    for name, prefix in (("air", "air"), ("lodg", "lodg")):
        m = fr[f"fr_{name}"].reindex(F.index)
        F[f"fr_{name}"] = m
        for k, v in lag_avg(m, prefix).items():
            F[k] = v.reindex(F.index)
    for c in ("ppi_air__mom_l1", "ppi_air__mom_l2",
              "ppi_hot__mom_l1", "ppi_hot__mom_l2"):
        F[c] = ppi[c].reindex(F.index)
    # 医療保険: NSA 現行 = 初回値とみなす。第42弾の BLS API 応答から再計算し、
    # firstrel_items.csv の値と一致することを照合する。
    health_lv = read_bls_health_level()
    health = health_lv.pct_change(1, fill_method=None) * 100
    health = health.reindex(F.index)
    j = pd.concat([health.rename("h"), fr["fr_health"].reindex(F.index).rename("f")],
                  axis=1).dropna()
    assert np.allclose(j["h"], j["f"], equal_nan=True), "fr_health mismatch vs BLS API recompute"
    print(f"fr_health check OK: {len(j)} overlapping months", flush=True)
    F["fr_health"] = fr["fr_health"].reindex(F.index)
    for k, v in lag_avg(F["fr_health"], "health").items():
        F[k] = v.reindex(F.index)
    for c in ("ppi_health__mom_l1", "ppi_health__mom_l2"):
        F[c] = ppi[c].reindex(F.index)
    return F


def read_bls_health_level():
    rows = []
    for f in sorted(glob.glob(os.path.join(BASE, "alt_data", "blsapi_v1_CUUR0000SEME_*.json"))):
        d = json.load(open(f))
        for s in d["Results"]["series"]:
            for r in s["data"]:
                if not r["period"].startswith("M"):
                    continue
                v = r["value"]
                rows.append((pd.Timestamp(f"{r['year']}-{r['period'][1:]}-01"),
                             float(v) if v not in ("-", "") else np.nan))
    s = pd.Series(dict(rows)).sort_index()
    full = pd.date_range(s.index.min(), s.index.max(), freq="MS")
    return s.reindex(full)


def item_backtest(F, feats, target, origins):
    rows = []
    lag1_col = LAG1_COL[target]
    avg12_col = AVG12_COL[target]
    for o in origins:
        p = fit_pred_min(F, feats, target, o, PARAMS, MIN_TRAIN)
        rows.append({"origin": o, "y": float(F.loc[o, target]),
                     "pred": p,
                     "y_prev": float(F.loc[o, lag1_col]),
                     "naive_avg12": float(F.loc[o, avg12_col])})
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
    保存済み OOS 予測と一致することを確認する (第41弾と同じ)。"""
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


def firstrel_vs_current(F):
    """初回値正解と現在ビンテージ正解の比較 (診断 iv)。"""
    A = pd.read_parquet(os.path.join(BASE, "r2_audit_inputs.parquet"))
    cur = {}
    cur["shelter"] = A["shelter__mom"].reindex(F.index)
    cur["air"] = (read_fred_level(os.path.join(BASE, "alt_data", "CUSR0000SETG01.csv"),
                                  "CUSR0000SETG01").pct_change(1, fill_method=None) * 100).reindex(F.index)
    cur["lodg"] = (read_fred_level(os.path.join(BASE, "alt_data", "CUSR0000SEHB.csv"),
                                   "CUSR0000SEHB").pct_change(1, fill_method=None) * 100).reindex(F.index)
    # 医療保険は NSA 現行 = 初回値とみなすため、比較対象は同一系列 (差は 0)。
    out = {}
    for item, target in (("shelter", "fr_shelter"), ("air", "fr_air"), ("lodg", "fr_lodg")):
        j = pd.concat([F[target].rename("fr"), cur[item].rename("cur")], axis=1).dropna()
        j = j.loc["2016-01-01":]
        diff = (j["fr"] - j["cur"]).abs()
        out[item] = {
            "n": int(len(j)),
            "mean_abs_diff": float(diff.mean()) if len(j) else None,
            "max_abs_diff": float(diff.max()) if len(j) else None,
            "corr": float(np.corrcoef(j["fr"], j["cur"])[0, 1]) if len(j) > 2 else None,
            "largest_diff_months": [str(d.date())[:7] for d in diff.nlargest(5).index] if len(j) else [],
            "largest_diff_values": [float(diff.loc[d]) for d in diff.nlargest(5).index] if len(j) else [],
        }
    out["health"] = {"n": None,
                     "note": "NSA 現行 = 初回値とみなすため差は定義上 0 (第42弾の正解と同一)。"}
    return out


def main():
    F = load_frame()
    F = build_item_frame(F)
    months = F.index
    dev_o = [t for t in months if DEV2[0] <= t <= DEV2[1]]
    oos_o = [t for t in months if OOS2[0] <= t <= OOS2[1]]
    feat_list = ["sh__lag1", "sh__avg3", "sh__avg12", "gap12", "zori_dist6",
                 "air__lag1", "air__avg3", "air__avg12", "ppi_air__mom_l1", "ppi_air__mom_l2",
                 "lodg__lag1", "lodg__avg3", "lodg__avg12", "ppi_hot__mom_l1", "ppi_hot__mom_l2",
                 "health__lag1", "health__avg3", "health__avg12",
                 "ppi_health__mom_l1", "ppi_health__mom_l2"]
    for c in feat_list:
        print(f"feature {c}: first finite {F[c].first_valid_index().date() if F[c].first_valid_index() is not None else None}, "
              f"DEV {int(F.loc[dev_o, c].notna().sum())}/{len(dev_o)} "
              f"OOS {int(F.loc[oos_o, c].notna().sum())}/{len(oos_o)}", flush=True)
    for t in ("fr_shelter", "fr_air", "fr_lodg", "fr_health"):
        print(f"{t} NaN months: {[str(d.date())[:7] for d in F.index[F[t].isna()] if d >= pd.Timestamp('2016-01-01')]}", flush=True)

    item_res, arm_dfs = {}, {}
    # ---------- 段階1 ----------
    # 住居 (診断): ベースライン + gap12 + dist6。
    spec = ITEMS["shelter"]
    arms = {"W43_shelter_base": spec["base_feats"],
            "W43_shelter_gap": spec["base_feats"] + ["gap12"],
            "W43_shelter_dist6": spec["base_feats"] + ["zori_dist6"]}
    for cname, feats in arms.items():
        df = item_backtest(F, feats, spec["target"], dev_o + oos_o)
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
    # 航空・宿泊・医療保険 (候補): ベースライン + PPI 腕。
    for item in CANDIDATE_ITEMS:
        spec = ITEMS[item]
        arms = {f"W43_{item}_base": spec["base_feats"],
                spec["arm"]: spec["base_feats"] + spec["cand_feats"]}
        for cname, feats in arms.items():
            df = item_backtest(F, feats, spec["target"], dev_o + oos_o)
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
        if item == "shelter":
            pairs = [("W43_shelter_gap", "W43_shelter_base"),
                     ("W43_shelter_dist6", "W43_shelter_base")]
        else:
            pairs = [(spec["arm"], f"W43_{item}_base")]
        for cname, bname in pairs:
            for seg, df_a, df_b in (("dev", arm_dfs[cname].loc[dev_o], arm_dfs[bname].loc[dev_o]),
                                    ("oos", arm_dfs[cname].loc[oos_o], arm_dfs[bname].loc[oos_o])):
                paired_all.update(common_paired(df_a, df_b, f"{cname}_vs_base_{seg}"))
    print(json.dumps(paired_all, indent=1, default=str), flush=True)

    # ---------- 診断 EXP2-0140 ----------
    mz = {}
    for cname, df in arm_dfs.items():
        mz[cname] = {"dev": mz_diag(df.loc[dev_o, "y"], df.loc[dev_o, "pred"]),
                     "oos": mz_diag(df.loc[oos_o, "y"], df.loc[oos_o, "pred"])}
    feat_corr = {}
    for col, target in (("ppi_air__mom_l1", "fr_air"), ("ppi_air__mom_l2", "fr_air"),
                        ("ppi_hot__mom_l1", "fr_lodg"), ("ppi_hot__mom_l2", "fr_lodg"),
                        ("ppi_health__mom_l1", "fr_health"), ("ppi_health__mom_l2", "fr_health"),
                        ("gap12", "fr_shelter"), ("zori_dist6", "fr_shelter")):
        feat_corr[col] = {
            label: corr_rmse(F.loc[ms, col], F.loc[ms, target])
            for label, ms in (("dev", dev_o), ("oos", oos_o))}
    levels = {}
    for m in ("2021-04-01", "2021-06-01", "2022-06-01", "2026-10-01"):
        t = pd.Timestamp(m)
        levels[m] = {c: (float(F.loc[t, c]) if np.isfinite(F.loc[t, c]) else None)
                     for c in ("fr_shelter", "fr_air", "fr_lodg", "fr_health",
                               "ppi_air__mom_l1", "ppi_air__mom_l2",
                               "ppi_hot__mom_l1", "ppi_hot__mom_l2",
                               "ppi_health__mom_l1", "ppi_health__mom_l2",
                               "sh__avg12", "air__avg12", "lodg__avg12", "health__avg12")}
    p1_report = json.load(open(os.path.join(BASE, "firstrel_items_report.json")))
    diag = {"mz": mz, "feature_corr_vs_item": feat_corr, "levels": levels,
            "firstrel_vs_current": firstrel_vs_current(F),
            "p1_build_report": {k: p1_report[k] for k in ("coverage", "ppi_deadline", "fetch_counts") if k in p1_report},
            "auto_gap": p1_report.get("auto_gap"),
            "health_note": p1_report.get("health_note")}

    # ---------- 段階2 (候補項目、段階1ゲートなし・事前固定の判定基準) ----------
    reg = json.load(open(os.path.join(BASE, "exp2_registry.json")))
    ids = {e["id"] for e in reg["experiments"]}
    assert "EXP2-0139" in ids  # 事前登録済み (実行中)
    ref0027 = recompute_0027()
    ref_oos = ref0027["core"]["oos_df"].set_index("origin")
    rows, n_noadj, implicit_fits = [], 0, {}
    for o in oos_o:
        y27 = float(ref_oos.loc[o, "y"]) if o in ref_oos.index else np.nan
        p27 = float(ref_oos.loc[o, "pred"]) if o in ref_oos.index else np.nan
        yp = float(ref_oos.loc[o, "y_prev"]) if o in ref_oos.index else np.nan
        row = {"origin": o, "y": y27, "pred": p27, "y_prev": yp, "pred_0027": p27}
        new_pred = p27
        for item in CANDIDATE_ITEMS:
            spec = ITEMS[item]
            base_oos = arm_dfs[f"W43_{item}_base"].loc[oos_o]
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
    s2_oos.to_parquet(os.path.join(BASE, "pred_W43_surprise_core.parquet"))
    ref_h["oos_df"].to_parquet(os.path.join(BASE, "pred_W43_surprise_headline.parquet"))
    paired_all.update(paired(s2_oos_i, ref0027["core"]["oos_df"], "surprise_vs_0027_core_oos"))
    m202104 = s2_oos.loc[pd.Timestamp("2021-04-01")] if pd.Timestamp("2021-04-01") in s2_oos.index else None
    # E[z²]−2E[ez] の分解 (項目ごと、サプライズが定義された OOS 月)。
    ez_decomp = {}
    for item in CANDIDATE_ITEMS:
        e = (s2_oos["y"] - s2_oos["pred_0027"])
        z = W_SURPRISE[item] * s2_oos[f"surprise_{item}"]
        j = pd.concat([e.rename("e"), z.rename("z")], axis=1).dropna()
        if len(j):
            ez_decomp[item] = {
                "n": int(len(j)),
                "E_z2": float(np.mean(j["z"] ** 2)),
                "E_ez": float(np.mean(j["e"] * j["z"])),
                "E_z2_minus_2E_ez": float(np.mean(j["z"] ** 2) - 2 * np.mean(j["e"] * j["z"])),
            }
        else:
            ez_decomp[item] = {"n": 0, "E_z2": None, "E_ez": None, "E_z2_minus_2E_ez": None}
    stage2 = {
        "items": CANDIDATE_ITEMS,
        "results": {"W43_surprise": {
            "headline": {"params": ref_h["params"], "dev": hm_dev, "oos": hm_oos, "candidate": False},
            "core": {"params": dict(ref0027["core"]["params"],
                                    surprise_weights={i: W_SURPRISE[i] for i in CANDIDATE_ITEMS},
                                    stage1_arms=[ITEMS[i]["arm"] for i in CANDIDATE_ITEMS]),
                     "dev": dm, "oos": om, "candidate": cand}}},
        "n_no_adjustment_origins": n_noadj,
        "implicit_fits_tail": {i: (implicit_fits[i][-3:] if i in implicit_fits else []) for i in CANDIDATE_ITEMS},
        "implicit_r2_oos_mean": {i: float(np.mean([f["r2"] for f in implicit_fits[i] if f["r2"] is not None])) if i in implicit_fits and implicit_fits[i] else None for i in CANDIDATE_ITEMS},
        "implicit_b_last": {i: (implicit_fits[i][-1]["b"] if i in implicit_fits and implicit_fits[i] else None) for i in CANDIDATE_ITEMS},
        "ez_decomposition": ez_decomp,
        "2021-04": ({k: (float(v) if v is not None and np.isfinite(v) else None)
                     for k, v in m202104.items()} if m202104 is not None else None),
    }
    print(f"stage2 {CANDIDATE_ITEMS}: core DEV {dm['rmse']:.4f} OOS {om['rmse']:.4f} "
          f"(0027: DEV {metrics(ref0027['core']['dev_df'])['rmse']:.4f} "
          f"OOS {metrics(add_intervals(ref0027['core']['oos_df']))['rmse']:.4f}) "
          f"no-adjustment origins {n_noadj} candidate {cand}", flush=True)
    print(f"2021-04: {stage2['2021-04']}", flush=True)
    print(f"E[z2]-2E[ez]: {json.dumps(ez_decomp, ensure_ascii=False)}", flush=True)

    out = {"item_level": item_res, "paired": paired_all, "diagnostic": diag,
           "stage2": stage2, "results": stage2["results"]}
    json.dump(out, open(os.path.join(BASE, "results_p2_wave43.json"), "w"), ensure_ascii=False, indent=1, default=str)
    print("SAVED results_p2_wave43.json")


if __name__ == "__main__":
    main()
