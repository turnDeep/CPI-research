"""第62弾 (改訂7の整理 (b)(c))。すべて診断・設計。
- EXP2-0188: EXP2-0027 コアの DEV 残差を基準仕様固定で再生成し保存する。
  第8弾と同一の土台・特徴量・選定済みパラメータで run_p2.backtest を実行し、
  OOS が保存済み予測と一致すること、DEV RMSE が第8弾記録と一致することを検証する。
- EXP2-0189: 旅行サービスの時間の古さと測定対象の違いの切り分け。
  (i) 当月 CPI 実績サプライズ / (ii) 1か月前 CPI サプライズ / (iii) 1か月前 PPI
  サプライズ (締切時点ビンテージ) と 0027 残差の対応を同一78か月で比較する。
事前固定は PHASE2.md「第62弾の事前固定」参照。
"""
import json, os, sys
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from run_p2 import backtest, add_intervals, metrics, SETS, DEV, OOS, TARGETS

P1 = os.path.dirname(HERE)
CLAIMS_V = ["icsa__chg1_v", "icsa__peakdrop12_v", "icsa__dev36_v"]
EXPECT_CUR = ["mich__diff", "mich__lvl", "t10yie__diff", "t10yie__lvl", "t5yie__diff", "t5yie__lvl"]
CLAIMS_CUR = ["icsa__chg1", "icsa__peakdrop12", "icsa__dev36"]
SHARP = ["2020-03", "2020-04", "2020-05", "2020-07", "2021-04",
         "2021-07", "2021-10", "2022-07", "2022-10"]

def corr(a, b):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 3:
        return None
    return float(np.corrcoef(a[ok], b[ok])[0, 1])

def surprise(ser):
    return ser - ser.shift(1).rolling(12, min_periods=6).mean()

out = {"wave": 62, "date": "2026-11-15",
       "baseline": {"headline": "EXP2-0020", "headline_oos": 0.1732,
                    "core": "EXP2-0027", "core_oos": 0.1497},
       "note": "All diagnostic/design (revision 7 follow-ups). No candidate, no adoption."}

# ================= EXP2-0188: DEV residual regeneration =================
panel = pd.read_parquet(os.path.join(HERE, "panel_p2.parquet"))
p1panel = pd.read_parquet(os.path.join(P1, "data", "panel.parquet"))
vint = pd.read_parquet(os.path.join(HERE, "panel_vint_mich_icsa.parquet"))
FP = panel.copy()
for c in ("mich__diff_v", "mich__lvl_v", "icsa__lvl_v", "icsa__diff_v",
          "icsa__chg1_v", "icsa__peakdrop12_v", "icsa__dev36_v"):
    FP[c] = vint[c].reindex(FP.index)
for c in EXPECT_CUR + CLAIMS_CUR:
    FP[c] = p1panel[c].reindex(FP.index)
mask_pre2003 = FP.index < pd.Timestamp("2003-01-01")
for c in EXPECT_CUR + CLAIMS_CUR:
    FP.loc[mask_pre2003, c] = np.nan

w8 = json.load(open(os.path.join(HERE, "results_p2_wave8.json")))["results"]["W8_claims_v"]["core"]
params = w8["params"]
feats = SETS["S3_mh0"] + CLAIMS_V
tcol = TARGETS["core"]

dev_df = backtest(FP, feats, tcol, params, *DEV)
oos_df = backtest(FP, feats, tcol, params, *OOS)

saved = pd.read_parquet(os.path.join(HERE, "pred_W8_claims_v_core.parquet"))
saved["origin"] = pd.to_datetime(saved["origin"])
mg = oos_df.merge(saved[["origin", "pred"]], on="origin", suffixes=("", "_saved"))
maxdiff = float(np.abs(mg["pred"] - mg["pred_saved"]).max())
oos_m = metrics(oos_df)
dev_m = metrics(dev_df)
repro = {"oos_n_common": int(len(mg)), "oos_max_abs_diff_vs_saved": maxdiff,
         "oos_rmse_regen": oos_m["rmse"], "oos_rmse_published": w8["oos"]["rmse"],
         "dev_rmse_regen": dev_m["rmse"], "dev_rmse_wave8_record": w8["dev"]["rmse"],
         "params": params}
ok_repro = (maxdiff < 1e-9 and abs(oos_m["rmse"] - w8["oos"]["rmse"]) < 1e-9
            and abs(dev_m["rmse"] - w8["dev"]["rmse"]) < 1e-9 and oos_m["n"] == 78)
repro["reproduction_ok"] = bool(ok_repro)
print("EXP2-0188 repro:", repro, flush=True)
assert ok_repro, "0027 reproduction failed; DEV file NOT saved"

dev_out = add_intervals(dev_df)
dev_out.to_parquet(os.path.join(HERE, "pred_W8_claims_v_core_dev.parquet"))
d = dev_df.copy()
d["month"] = pd.to_datetime(d["origin"]).dt.strftime("%Y-%m")
d["e"] = d["y"] - d["pred"]
d["sharp_dev"] = np.abs(d["y"] - d["y_prev"]) >= 0.3
sharp_rows = [{"month": r["month"], "y": round(float(r["y"]), 4),
               "pred": round(float(r["pred"]), 4), "e": round(float(r["e"]), 4)}
              for _, r in d[d["sharp_dev"]].iterrows()]
top5 = [{"month": r["month"], "y": round(float(r["y"]), 4),
         "pred": round(float(r["pred"]), 4), "e": round(float(r["e"]), 4)}
        for _, r in d.reindex(d["e"].abs().sort_values(ascending=False).index).head(5).iterrows()]
out["EXP2-0188"] = {
    "reproduction": repro,
    "dev": {"n": dev_m["n"], "rmse": dev_m["rmse"], "naive_rmse": dev_m["naive_rmse"],
            "bias_pred_minus_y": dev_m["bias"],
            "resid_mean_y_minus_pred": float(d["e"].mean()),
            "resid_sd": float(d["e"].std(ddof=1)),
            "sharp_months_in_dev": sharp_rows,
            "top5_abs_resid": top5},
    "saved_file": "pred_W8_claims_v_core_dev.parquet",
    "caveat": "DEV was used for parameter selection in wave 8; DEV RMSE is in-sample for selection."}
print("EXP2-0188 dev:", out["EXP2-0188"]["dev"], flush=True)

# ================= EXP2-0189: travel decomposition =================
p27 = pd.read_parquet(os.path.join(HERE, "pred_W8_claims_v_core.parquet"))
p27["origin"] = pd.to_datetime(p27["origin"])
p27 = p27.sort_values("origin").reset_index(drop=True)
p27["month"] = p27["origin"].dt.strftime("%Y-%m")
p27["e27"] = p27["y"] - p27["pred"]
p27["sharp"] = p27["month"].isin(SHARP)
assert len(p27) == 78 and int(p27["sharp"].sum()) == 9

items = pd.read_csv(os.path.join(HERE, "firstrel_items.csv"), index_col=0)
items.index = pd.to_datetime(items.index)
pv = pd.read_parquet(os.path.join(HERE, "ppi_deadline_vint.parquet"))
pv.index = pd.to_datetime(pv.index)

def align(base, series):
    s = series.copy()
    s.index = pd.to_datetime(s.index).strftime("%Y-%m")
    return base["month"].map(s).values

def arm_stats(base, x):
    d = base.copy()
    d["x"] = x
    d = d[np.isfinite(d["x"])]
    sh = d[d["sharp"]]
    return {"n": int(len(d)),
            "corr_all": corr(d["x"], d["e27"]),
            "corr_sharp": corr(sh["x"], sh["e27"]),
            "corr_normal": corr(d[~d["sharp"]]["x"], d[~d["sharp"]]["e27"]),
            "sharp_sign_agree": int(np.sum(np.sign(sh["x"]) == np.sign(sh["e27"]))),
            "sharp_n": int(len(sh))}

res = {}
for item, icol, pcol, ref59, ref60 in (
        ("air", "fr_air", "ppi_air__mom_l1", 0.448, 0.194),
        ("lodg", "fr_lodg", "ppi_hot__mom_l1", 0.330, -0.072)):
    s_item = surprise(items[icol])
    arms = {"cpi_t": arm_stats(p27, align(p27, s_item)),
            "cpi_lag1": arm_stats(p27, align(p27, s_item.shift(1))),
            "ppi_lag1": arm_stats(p27, align(p27, surprise(pv[pcol])))}
    res[item] = {"arms": arms,
                 "repro_cpi_t_vs_wave59": arms["cpi_t"]["corr_all"] - ref59,
                 "repro_ppi_lag1_vs_wave60": arms["ppi_lag1"]["corr_all"] - ref60,
                 "staleness_all": arms["cpi_t"]["corr_all"] - arms["cpi_lag1"]["corr_all"],
                 "measurement_all": arms["cpi_lag1"]["corr_all"] - arms["ppi_lag1"]["corr_all"],
                 "staleness_sharp": arms["cpi_t"]["corr_sharp"] - arms["cpi_lag1"]["corr_sharp"],
                 "measurement_sharp": arms["cpi_lag1"]["corr_sharp"] - arms["ppi_lag1"]["corr_sharp"]}
    print(f"EXP2-0189 {item}:", json.dumps(res[item], ensure_ascii=False), flush=True)
out["EXP2-0189"] = res

with open(os.path.join(HERE, "results_p2_wave62.json"), "w") as f:
    json.dump(out, f, ensure_ascii=False, indent=1)
print("WROTE results_p2_wave62.json")
