"""フェーズ2 第68弾 (PHASE2.md 改訂13・第68弾の事前固定どおり)。
  EXP2-0200 (診断): 段階1。航空・ホテル PPI の締切時点ビンテージ水準の復元。
  EXP2-0201 (診断): 段階2。航空 B0 (第43弾 EXP2-0136 の腕) / B1 (B0 + 当月 PPI 当時版)。
  EXP2-0202 (診断): 段階3。差分 d_t の 0027 残差への追加情報の評価。
段階の進む条件は事前固定どおり。条件を満たさなければ次へ進まず理由を記録する。
"""
import glob
import json
import os

import numpy as np
import pandas as pd
from scipy import stats

from run_p2_wave31 import fit_pred_min

BASE = os.path.dirname(os.path.abspath(__file__))
PARAMS = {"alpha": 0.03, "l1_ratio": 0.2}
MIN_TRAIN = 36
MIN_PAST_ON = 6
ON15 = ["2020-03", "2020-06", "2020-07", "2020-08", "2021-03", "2021-08",
        "2021-10", "2022-09", "2022-11", "2023-09", "2024-04", "2024-07",
        "2024-12", "2025-08", "2026-08"]
SERIES = {"air": "PCU481111481111", "hotel": "PCU721110721110"}
out = {"wave": 68, "stage1": {}, "stage2": {}, "stage3": {}}


def load_snapshots(sid):
    snaps = {}
    for f in sorted(glob.glob(os.path.join(BASE, "vintages", sid, "*.csv"))):
        vd = pd.Timestamp(os.path.basename(f)[:-4])
        df = pd.read_csv(f)
        col = [c for c in df.columns if c != "observation_date"][0]
        s = df.set_index("observation_date")[col].astype(float)
        s.index = pd.to_datetime(s.index)
        snaps[vd] = s.sort_index()
    return snaps


def stage1():
    rd = pd.read_csv(os.path.join(BASE, "release_dates2.csv"))
    rd["month"] = pd.to_datetime(rd["month"])
    rd["origin_date"] = pd.to_datetime(rd["origin_date"])
    rd = rd.set_index("month")
    months = pd.date_range("2016-01-01", "2026-10-01", freq="MS")
    rows = []
    snaps = {k: load_snapshots(v) for k, v in SERIES.items()}
    for M in months:
        o = rd.loc[M, "origin_date"]
        row = {"month": M, "origin_date": o}
        if pd.isna(o):
            for name in SERIES:
                row[f"{name}_vintage_date"] = pd.NaT
                row[f"{name}_level_m"] = np.nan
                row[f"{name}_level_m1"] = np.nan
                row[f"{name}_level_m2"] = np.nan
                row[f"{name}_gate_on"] = False
                row[f"{name}_mom0_asof"] = np.nan
                row[f"{name}_mom_l1_recomputed"] = np.nan
            rows.append(row)
            continue
        for name, sid in SERIES.items():
            cand = [vd for vd in snaps[name] if vd <= o]
            vd = max(cand)
            s = snaps[name][vd]
            lm = s.get(M, np.nan)
            lm1 = s.get(M - pd.DateOffset(months=1), np.nan)
            lm2 = s.get(M - pd.DateOffset(months=2), np.nan)
            row[f"{name}_vintage_date"] = vd
            row[f"{name}_level_m"] = lm
            row[f"{name}_level_m1"] = lm1
            row[f"{name}_level_m2"] = lm2
            row[f"{name}_gate_on"] = bool(np.isfinite(lm))
            row[f"{name}_mom0_asof"] = (lm / lm1 - 1) * 100 if np.isfinite(lm) and np.isfinite(lm1) else np.nan
            row[f"{name}_mom_l1_recomputed"] = (lm1 / lm2 - 1) * 100 if np.isfinite(lm1) and np.isfinite(lm2) else np.nan
        rows.append(row)
    df = pd.DataFrame(rows).set_index("month")
    path = os.path.join(BASE, "ppi_current_asof.parquet")
    df.to_parquet(path)
    back = pd.read_parquet(path)  # 書き出し直後の読み直し確認
    assert len(back) == len(df) == 130
    # --- checks ---
    chk = {}
    # OOS78 = monthly_error_table の in_oos78 を正とする
    met = pd.read_csv(os.path.join(BASE, "monthly_error_table.csv"))
    met["month"] = pd.to_datetime(met["month"])
    oos78 = met.loc[met["in_oos78"], "month"].tolist()
    on_oos = [m.strftime("%Y-%m") for m in oos78 if df.loc[m, "air_gate_on"]]
    chk["gate_oos_air_matches_15"] = (on_oos == ON15)
    chk["gate_oos_air_months"] = on_oos
    on_oos_h = [m.strftime("%Y-%m") for m in oos78 if df.loc[m, "hotel_gate_on"]]
    chk["gate_oos_hotel_matches_15"] = (on_oos_h == ON15)
    r2 = json.load(open(os.path.join(BASE, "r2_audit_gate_report.json")))
    on_all = [m.strftime("%Y-%m") for m in df.index if df.loc[m, "air_gate_on"]]
    m52 = r2["gate"]["ppi_air"]["available_months"]
    chk["gate_all_air_vs_r2"] = {"r2_n": len(m52), "ours_n": len(on_all),
                                 "equal": sorted(map(str, m52)) == on_all}
    on_all_h = [m.strftime("%Y-%m") for m in df.index if df.loc[m, "hotel_gate_on"]]
    m52h = r2["gate"]["ppi_lodging"]["available_months"]
    chk["gate_all_hotel_vs_r2_equal"] = (sorted(map(str, m52h)) == on_all_h)
    ppi = pd.read_parquet(os.path.join(BASE, "ppi_deadline_vint.parquet"))
    for name, col in (("air", "ppi_air__mom_l1"), ("hotel", "ppi_hot__mom_l1")):
        j = pd.concat([df[f"{name}_mom_l1_recomputed"].rename("re"),
                       ppi[col].rename("saved")], axis=1).dropna()
        chk[f"mom_l1_maxdiff_{name}"] = float(np.max(np.abs(j["re"] - j["saved"])))
        chk[f"mom_l1_n_{name}"] = int(len(j))
    chk["pass"] = bool(chk["gate_oos_air_matches_15"] and chk["gate_oos_hotel_matches_15"]
                       and chk.get("gate_all_air_vs_r2", {}).get("equal", False)
                       and chk["mom_l1_maxdiff_air"] < 1e-6 and chk["mom_l1_maxdiff_hotel"] < 1e-6)
    out["stage1"] = {"checks": chk, "n_months": int(len(df)),
                     "gate_on_total_air": int(df["air_gate_on"].sum()),
                     "gate_on_total_hotel": int(df["hotel_gate_on"].sum())}
    return df, chk["pass"]


def lag_avg(m, prefix):
    lag1 = m.shift(1)
    return {f"{prefix}__lag1": lag1,
            f"{prefix}__avg3": lag1.rolling(3, min_periods=2).mean(),
            f"{prefix}__avg12": lag1.rolling(12, min_periods=6).mean()}


def stage2(df_asof):
    fr = pd.read_csv(os.path.join(BASE, "firstrel_items.csv"), index_col=0, parse_dates=True)
    fr.index = pd.to_datetime(fr.index)
    ppi = pd.read_parquet(os.path.join(BASE, "ppi_deadline_vint.parquet"))
    idx = pd.date_range("2013-01-01", "2026-10-01", freq="MS")
    F = pd.DataFrame(index=idx)
    m = fr["fr_air"].reindex(idx)
    F["fr_air"] = m
    for k, v in lag_avg(m, "air").items():
        F[k] = v.reindex(idx)
    for c in ("ppi_air__mom_l1", "ppi_air__mom_l2"):
        F[c] = ppi[c].reindex(idx)
    F["ppi_air__mom0_asof"] = df_asof["air_mom0_asof"].reindex(idx)
    gate = df_asof["air_gate_on"].reindex(idx).fillna(False)
    met = pd.read_csv(os.path.join(BASE, "monthly_error_table.csv"))
    met["month"] = pd.to_datetime(met["month"])
    oos78 = met.loc[met["in_oos78"], "month"].tolist()
    B0 = ["air__lag1", "air__avg3", "air__avg12", "ppi_air__mom_l1", "ppi_air__mom_l2"]
    B1 = B0 + ["ppi_air__mom0_asof"]
    rows = []
    for o in oos78:
        p0 = fit_pred_min(F, B0, "fr_air", o, PARAMS, MIN_TRAIN)
        p1 = fit_pred_min(F, B1, "fr_air", o, PARAMS, MIN_TRAIN)
        if not np.isfinite(p1):
            p1 = p0
        rows.append({"month": o, "y": float(F.loc[o, "fr_air"]), "pred_b0": p0,
                     "pred_b1": p1, "gate_on": bool(gate.loc[o])})
    P = pd.DataFrame(rows).set_index("month")
    P.to_parquet(os.path.join(BASE, "pred_W68_air_b0b1.parquet"))
    back = pd.read_parquet(os.path.join(BASE, "pred_W68_air_b0b1.parquet"))
    assert len(back) == len(P)
    # B0 reproduction vs wave 43 saved predictions in monthly_error_table
    mm = met.set_index("month").loc[P.index]
    j = pd.concat([P["pred_b0"].rename("new"), mm["w43_air_ppi_pred"].rename("saved")], axis=1).dropna()
    repro = float(np.max(np.abs(j["new"] - j["saved"]))) if len(j) else None
    def rmse(a, b):
        return float(np.sqrt(np.mean((a - b) ** 2)))
    res = {"b0_repro_maxdiff_vs_wave43": repro, "b0_repro_n": int(len(j))}
    Pval = P.dropna(subset=["pred_b0", "y"])
    res["n_eval"] = int(len(Pval))
    res["item_rmse_all"] = {"b0": rmse(Pval["y"], Pval["pred_b0"]), "b1": rmse(Pval["y"], Pval["pred_b1"])}
    on = Pval[Pval["gate_on"]]
    res["n_on"] = int(len(on))
    res["item_rmse_on15"] = {"b0": rmse(on["y"], on["pred_b0"]), "b1": rmse(on["y"], on["pred_b1"])}
    d = (on["y"] - on["pred_b0"]) ** 2 - (on["y"] - on["pred_b1"]) ** 2
    res["item_paired_t_on15"] = float(stats.ttest_1samp(d, 0).statistic) if len(on) > 2 else None
    res["b1_differs_months"] = int((np.abs(Pval["pred_b1"] - Pval["pred_b0"]) > 1e-12).sum())
    res["pass"] = bool(res["b1_differs_months"] > 0)
    out["stage2"] = res
    return P, res["pass"]


def stage3(P):
    met = pd.read_csv(os.path.join(BASE, "monthly_error_table.csv"))
    met["month"] = pd.to_datetime(met["month"])
    mm = met.set_index("month").loc[P.index]
    d = (P["pred_b1"] - P["pred_b0"]).copy()
    e = mm["e27"]
    p27 = mm["pred_0027_core"]
    y = mm["y_core_first"]
    months = [m for m in P.index if np.isfinite(d.loc[m]) and np.isfinite(e.loc[m])]
    d = d.loc[months]; e = e.loc[months]; p27 = p27.loc[months]; y = y.loc[months]
    beta, z = {}, {}
    past = []
    for t in months:
        if len(past) >= MIN_PAST_ON:
            num = sum(d.loc[s] * e.loc[s] for s in past)
            den = sum(d.loc[s] ** 2 for s in past)
            beta[t] = float(num / den) if den > 0 else 0.0
        else:
            beta[t] = 0.0
        z[t] = beta[t] * d.loc[t]
        if abs(d.loc[t]) > 1e-12:
            past.append(t)
    z = pd.Series(z).reindex(months)
    beta = pd.Series(beta).reindex(months)
    def block(mask, name):
        ee, zz = e[mask], z[mask]
        dmse = float(np.mean(zz ** 2) - 2 * np.mean(ee * zz))
        base = float(np.sqrt(np.mean(ee ** 2)))
        corr_rmse = float(np.sqrt(np.mean((ee - zz) ** 2)))
        dd = ee ** 2 - (ee - zz) ** 2
        tstat = float(stats.ttest_1samp(dd, 0).statistic) if len(dd) > 2 else None
        return {"n": int(mask.sum()), "base_rmse": base, "corrected_rmse": corr_rmse,
                "delta_mse": dmse, "paired_t": tstat}
    on_mask = pd.Series([m.strftime("%Y-%m") in ON15 for m in months], index=months)
    out["stage3"] = {"n_months": int(len(months)),
                     "on15": block(on_mask, "on"), "all": block(pd.Series(True, index=months), "all"),
                     "beta_nonzero_months": int((np.abs(beta) > 0).sum()),
                     "beta_last": float(beta.iloc[-1]) if len(beta) else None,
                     "z_nonzero_months": int((np.abs(z) > 1e-12).sum())}
    P2 = P.copy()
    P2["d"] = (P2["pred_b1"] - P2["pred_b0"])
    P2["beta"] = beta.reindex(P2.index)
    P2["z"] = z.reindex(P2.index)
    P2.to_parquet(os.path.join(BASE, "pred_W68_air_b0b1.parquet"))


def main():
    df, ok1 = stage1()
    print(json.dumps(out["stage1"], ensure_ascii=False, indent=1, default=str), flush=True)
    if ok1:
        P, ok2 = stage2(df)
        print(json.dumps(out["stage2"], ensure_ascii=False, indent=1, default=str), flush=True)
        if ok2:
            stage3(P)
            print(json.dumps(out["stage3"], ensure_ascii=False, indent=1, default=str), flush=True)
    with open(os.path.join(BASE, "results_p2_wave68.json"), "w") as f:
        json.dump(out, f, ensure_ascii=False, indent=1, default=str)
    print("WAVE68 DONE", flush=True)


if __name__ == "__main__":
    main()
