"""第61弾 (改訂6 段階4): Manheim体制条件付き差分による統合評価。すべて診断。
- EXP2-0185: 体制月 (|sx|>=2.0pp、実行前に固定) のみ z=α·sx (α=0.02 主・0.01 感度)。
  ΔMSE = E[z^2] - 2E[ez] の内訳、補正後 RMSE、paired t、発火月の表。
- EXP2-0186: (a) 無条件版 z=0.02·sx 全月 (否定的対照)。(b) 標本内参照 α=0.0069
  (第60弾の全体回帰傾き。同じ78か月から求めた値) で体制条件付き。候補ではない。
- EXP2-0187: 体制規則の発火頻度 (全履歴 1995-01〜2026-10 と 2020年以降) と
  フォワード確認プロトコルのための基礎数値。フォワード予測自体は本波では保存しない
  (対象月 2026-11 は origin 12/9 の run で保存する)。
事前固定は PHASE2.md「第61弾の事前固定」参照。サプライズ定義は第59・60弾と同一。
締切後の値・実績は使わない。
"""
import json, os
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
try:
    from scipy import stats as _st
    def paired_t(d):
        d = np.asarray(d, dtype=float)
        d = d[np.isfinite(d)]
        n = len(d)
        if n < 3 or d.std(ddof=1) == 0:
            return None, None, n
        t = float(d.mean() / (d.std(ddof=1) / np.sqrt(n)))
        p = float(2 * _st.t.sf(abs(t), n - 1))
        return t, p, n
except Exception:
    def paired_t(d):
        d = np.asarray(d, dtype=float)
        d = d[np.isfinite(d)]
        n = len(d)
        if n < 3 or d.std(ddof=1) == 0:
            return None, None, n
        t = float(d.mean() / (d.std(ddof=1) / np.sqrt(n)))
        return t, None, n

THRESH = 2.0  # pp、実行前に固定。急変9か月に合わせて調整していない。

p27 = pd.read_parquet(os.path.join(HERE, "pred_W8_claims_v_core.parquet"))
p27["origin"] = pd.to_datetime(p27["origin"])
p27 = p27.sort_values("origin").reset_index(drop=True)
p27["month"] = p27["origin"].dt.strftime("%Y-%m")
p27["e27"] = p27["y"] - p27["pred"]
assert len(p27) == 78, len(p27)

SHARP = ["2020-03", "2020-04", "2020-05", "2020-07", "2021-04",
         "2021-07", "2021-10", "2022-07", "2022-10"]
p27["sharp"] = p27["month"].isin(SHARP)
assert int(p27["sharp"].sum()) == 9

pn = pd.read_parquet(os.path.join(HERE, "panel_p2.parquet"))
pn.index = pd.to_datetime(pn.index)

def surprise(s):
    return s - s.shift(1).rolling(12, min_periods=6).mean()

sx_full = surprise(pn["mh0__mom_l1"])
sx_idx = pd.to_datetime(sx_full.index).strftime("%Y-%m")
sx_map = dict(zip(sx_idx, sx_full.values))
base = p27[["month", "e27", "sharp"]].copy()
base["sx"] = base["month"].map(sx_map)
assert base["sx"].notna().all(), base[base["sx"].isna()]
base["regime"] = base["sx"].abs() >= THRESH

def rmse(e):
    return float(np.sqrt(np.mean(np.asarray(e, dtype=float) ** 2)))

def eval_correction(df, z, label):
    e = df["e27"].to_numpy(dtype=float)
    z = np.asarray(z, dtype=float)
    e_new = e - z
    d = e ** 2 - e_new ** 2  # 正なら改善 (ΔMSE の符号反転分)
    t, p, n = paired_t(d)
    out = {
        "label": label,
        "n": int(len(df)),
        "n_fired": int(np.sum(z != 0)),
        "rmse_base": rmse(e),
        "rmse_corrected": rmse(e_new),
        "delta_mse": float(np.mean(-d)),  # E[z^2]-2E[ez] と同値 (負なら改善)
        "E_z2": float(np.mean(z ** 2)),
        "E_ez": float(np.mean(e * z)),
        "paired_t_sqerr": t,
        "paired_p_two_sided": p,
    }
    for name, sub in [("sharp", df[df["sharp"]]), ("normal", df[~df["sharp"]])]:
        ei, zi = sub["e27"].to_numpy(dtype=float), z[df["sharp"].to_numpy() if name == "sharp" else ~df["sharp"].to_numpy()]
        out[f"delta_mse_{name}"] = float(np.mean(zi ** 2) - 2 * np.mean(ei * zi))
        out[f"E_z2_{name}"] = float(np.mean(zi ** 2))
        out[f"E_ez_{name}"] = float(np.mean(ei * zi))
        out[f"rmse_base_{name}"] = rmse(ei)
        out[f"rmse_corrected_{name}"] = rmse(ei - zi)
        out[f"n_fired_{name}"] = int(np.sum(zi != 0))
    fired = df[z != 0].copy()
    fired["z"] = z[z != 0]
    out["fired_months"] = [
        {"month": r["month"], "sx": round(float(r["sx"]), 4),
         "e": round(float(r["e27"]), 4), "z": round(float(r["z"]), 4),
         "sharp": bool(r["sharp"])}
        for _, r in fired.sort_values("month").iterrows()]
    return out

out = {"wave": 61, "date": "2026-11-15",
       "baseline": {"headline": "EXP2-0020", "headline_oos": 0.1732,
                    "core": "EXP2-0027", "core_oos": 0.1497},
       "note": ("All diagnostic (stage 4 of revision 6). Regime rule |sx|>=2.0pp "
                "fixed before running; not tuned to the 9 sharp months. "
                "sx = mh0__mom_l1 surprise, same definition as waves 59/60. "
                "alpha 0.02 is an assumed correction scale (fixed diagnostic coefficient; "
                "explanation corrected by revision 8: not derived from the used-car share, "
                "whose within-core relative importance is about 3.45% per BLS Dec 2025); "
                "0.01 is a pre-fixed sensitivity. No adoption decision in this wave."),
       "regime_rule": {"threshold_pp": THRESH,
                       "n_fired_oos": int(base["regime"].sum()),
                       "n_fired_sharp": int(base[base["sharp"]]["regime"].sum()),
                       "n_fired_normal": int(base[~base["sharp"]]["regime"].sum())}}

# ---- EXP2-0185: regime-conditional, structural alphas ----
z02 = np.where(base["regime"].to_numpy(), 0.02 * base["sx"].to_numpy(), 0.0)
z01 = np.where(base["regime"].to_numpy(), 0.01 * base["sx"].to_numpy(), 0.0)
out["EXP2-0185"] = {
    "alpha_0.02": eval_correction(base, z02, "regime-conditional alpha=0.02"),
    "alpha_0.01": eval_correction(base, z01, "regime-conditional alpha=0.01"),
}

# ---- EXP2-0186: controls ----
z_unc = 0.02 * base["sx"].to_numpy()
z_fit = np.where(base["regime"].to_numpy(), 0.0069 * base["sx"].to_numpy(), 0.0)
out["EXP2-0186"] = {
    "unconditional_alpha_0.02": eval_correction(base, z_unc, "unconditional alpha=0.02 (negative control)"),
    "insample_alpha_0.0069": eval_correction(base, z_fit, "regime-conditional alpha=0.0069 (in-sample reference, NOT a candidate)"),
}

# ---- EXP2-0187: firing frequency over full history + forward protocol basis ----
sx_hist = sx_full.dropna()
fired_hist = sx_hist[sx_hist.abs() >= THRESH]
sx_2020 = sx_hist[sx_hist.index >= "2020-01-01"]
fired_2020 = sx_2020[sx_2020.abs() >= THRESH]
gaps = np.diff(np.where(sx_hist.abs().values >= THRESH)[0]) if len(fired_hist) > 1 else np.array([])
# gaps in months between consecutive firings (index positions are monthly)
out["EXP2-0187"] = {
    "history_range": [str(sx_hist.index.min().date()), str(sx_hist.index.max().date())],
    "n_months_history": int(len(sx_hist)),
    "n_fired_history": int(len(fired_hist)),
    "share_fired_history": float(len(fired_hist) / len(sx_hist)) if len(sx_hist) else None,
    "gap_months_mean": float(np.mean(gaps)) if len(gaps) else None,
    "gap_months_median": float(np.median(gaps)) if len(gaps) else None,
    "gap_months_max": int(np.max(gaps)) if len(gaps) else None,
    "n_months_since_2020": int(len(sx_2020)),
    "n_fired_since_2020": int(len(fired_2020)),
    "share_fired_since_2020": float(len(fired_2020) / len(sx_2020)) if len(sx_2020) else None,
    "fired_since_2020": [str(d.date())[:7] for d in fired_2020.index],
    "forward_protocol": {
        "start_target_month": "2026-11",
        "origin": "2026-12-09",
        "alpha": 0.02,
        "rule": "|sx|>=2.0pp (same surprise definition)",
        "judge_when": "6 regime months accumulated OR 24 calendar months elapsed, whichever first",
        "judge_criterion": "paired t (one-sided 5%) on squared errors 0027+z vs 0027 over accumulated forward months, plus delta-MSE decomposition",
        "note": "Forward z_t is saved alongside the 0027 forward prediction in forward_predictions.csv at origin; never rewritten. P3 (EXP2-0123) forward check continues in parallel at the same origin.",
    },
}

with open(os.path.join(HERE, "results_p2_wave61.json"), "w") as f:
    json.dump(out, f, ensure_ascii=False, indent=1)

for exp in ["EXP2-0185", "EXP2-0186"]:
    for arm, m in out[exp].items():
        print(f"{exp} {arm}: n={m['n']} fired={m['n_fired']} "
              f"rmse {m['rmse_base']:.4f}->{m['rmse_corrected']:.4f} "
              f"dMSE={m['delta_mse']:.6f} t={m['paired_t_sqerr']} p={m['paired_p_two_sided']}")
print(f"EXP2-0187 history: {out['EXP2-0187']['n_fired_history']}/{out['EXP2-0187']['n_months_history']} fired, "
      f"since 2020: {out['EXP2-0187']['n_fired_since_2020']}/{out['EXP2-0187']['n_months_since_2020']}, "
      f"gap mean={out['EXP2-0187']['gap_months_mean']} median={out['EXP2-0187']['gap_months_median']}")
print("WROTE results_p2_wave61.json")
