"""第59弾 (改訂6 段階2): コアの外れを項目別・月別に説明する。すべて診断。
- EXP2-0179: 対照モデル BU0020 (財・サービスセル予測を持つ) との誤差比較 + oracle 置換の再現。
- EXP2-0180: セル実績サプライズ (財・サービス) と EXP2-0027 残差の対応。
- EXP2-0181: 項目別実績サプライズ (住居・航空・宿泊・医療保険) と残差の対応。
事前固定は PHASE2.md「第59弾の事前固定」参照。すべて事後診断であり、実績を使う
サプライズ/oracle は予測可能性を示さない。
"""
import json, os
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
PY = os.path.join(HERE, "..", "sp500-daily", "venv", "bin", "python")

p27 = pd.read_parquet(os.path.join(HERE, "pred_W8_claims_v_core.parquet"))
p27["origin"] = pd.to_datetime(p27["origin"])
p27 = p27.sort_values("origin").reset_index(drop=True)
p27["month"] = p27["origin"].dt.strftime("%Y-%m")
p27["e27"] = p27["y"] - p27["pred"]

bu = pd.read_parquet(os.path.join(HERE, "cell_bu0020_core.parquet"))
bu.index = pd.to_datetime(bu.index)
bu = bu.sort_index()
bu["month"] = bu.index.strftime("%Y-%m")

# 0027 と BU0020 の y が同一であることを確認 (初回公表値コア)
m = p27.merge(bu[["y", "pred", "pred_goods", "pred_serv",
                   "w_cm2_goods", "w_cm2_serv", "cm2_goods", "cm2_serv"]],
              left_on="origin", right_index=True, how="inner",
              suffixes=("", "_bu"))
assert len(m) == 78, len(m)
assert float(np.abs(m["y"] - m["y_bu"]).max()) == 0.0
m = m.rename(columns={"pred_bu": "pred_bu", "y_bu": "y_bu"})
m["e_bu"] = m["y"] - m["pred_bu"]
# BU0020 の集約恒等式: pred == w_g*pred_goods + w_s*pred_serv か
m["pred_bu_recon"] = m["w_cm2_goods"] * m["pred_goods"] + m["w_cm2_serv"] * m["pred_serv"]
agg_maxdiff = float(np.abs(m["pred_bu"] - m["pred_bu_recon"]).max())

SHARP = ["2020-03", "2020-04", "2020-05", "2020-07", "2021-04",
         "2021-07", "2021-10", "2022-07", "2022-10"]
m["sharp"] = m["month"].isin(SHARP)
assert int(m["sharp"].sum()) == 9

def rmse(a):
    a = np.asarray(a, dtype=float)
    return float(np.sqrt(np.mean(a ** 2)))

def paired_t(d):
    d = np.asarray(d, dtype=float)
    n = len(d)
    return float(d.mean() / (d.std(ddof=1) / np.sqrt(n))) if d.std(ddof=1) > 0 else float("nan")

def corr(a, b):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 3:
        return None
    return float(np.corrcoef(a[ok], b[ok])[0, 1])

def ols_slope(x, y):
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if len(x) < 3 or x.std() == 0:
        return None
    return float(np.polyfit(x, y, 1)[0])

def grp_stats(df, col):
    out = {}
    for name, sub in [("all", df), ("sharp", df[df["sharp"]]), ("normal", df[~df["sharp"]])]:
        out[name] = dict(n=int(len(sub)), rmse=rmse(sub[col]),
                         sse=float(np.sum(sub[col] ** 2)))
    return out

out = {"wave": 59, "date": "2026-11-15",
       "baseline": {"headline": "EXP2-0020", "headline_oos": 0.1732,
                    "core": "EXP2-0027", "core_oos": 0.1497},
       "note": "All diagnostic. Surprises/oracle use realised values (post-hoc); "
               "they do not show predictability."}

# ---- EXP2-0179: 0027 vs BU0020 (control model with cell predictions)
e179 = {}
e179["n"] = int(len(m))
e179["y_match_maxdiff"] = float(np.abs(m["y"] - m["y_bu"]).max())
e179["bu_agg_identity_maxdiff"] = agg_maxdiff
e179["rmse_0027"] = rmse(m["e27"])
e179["rmse_bu0020"] = rmse(m["e_bu"])
e179["resid_corr"] = corr(m["e27"], m["e_bu"])
e179["sign_agree"] = float(np.mean(np.sign(m["e27"]) == np.sign(m["e_bu"])))
e179["paired_t_sqerr_0027_minus_bu"] = paired_t(m["e27"] ** 2 - m["e_bu"] ** 2)
e179["by_group_0027"] = grp_stats(m, "e27")
e179["by_group_bu0020"] = grp_stats(m, "e_bu")
e179["sse_share_sharp_0027"] = float(np.sum(m.loc[m["sharp"], "e27"] ** 2) / np.sum(m["e27"] ** 2))
e179["sse_share_sharp_bu0020"] = float(np.sum(m.loc[m["sharp"], "e_bu"] ** 2) / np.sum(m["e_bu"] ** 2))
# BU セル予測誤差と 0027 残差の対応
m["cell_err_g"] = m["w_cm2_goods"] * (m["cm2_goods"] - m["pred_goods"])
m["cell_err_s"] = m["w_cm2_serv"] * (m["cm2_serv"] - m["pred_serv"])
m["cell_err_tot"] = m["cell_err_g"] + m["cell_err_s"]
e179["corr_e27_cell_err_goods"] = corr(m["e27"], m["cell_err_g"])
e179["corr_e27_cell_err_serv"] = corr(m["e27"], m["cell_err_s"])
e179["corr_e27_cell_err_total"] = corr(m["e27"], m["cell_err_tot"])
e179["corr_e27_cell_err_total_sharp"] = corr(m.loc[m["sharp"], "e27"], m.loc[m["sharp"], "cell_err_tot"])
e179["corr_e27_cell_err_total_normal"] = corr(m.loc[~m["sharp"], "e27"], m.loc[~m["sharp"], "cell_err_tot"])
# oracle: BU セル予測を実績に置換 (保存済みウェイトで集約)
m["pred_oracle"] = m["w_cm2_goods"] * m["cm2_goods"] + m["w_cm2_serv"] * m["cm2_serv"]
m["e_oracle"] = m["y"] - m["pred_oracle"]
e179["rmse_oracle_cells"] = rmse(m["e_oracle"])
e179["oracle_note"] = ("EXP2-0074 recheck on the same 78 months: replace BU0020 cell "
                      "predictions with realised cell MoM, aggregate with saved weights. "
                      "Post-hoc diagnostic, not attainable accuracy.")
e179["sharp_months"] = [
    dict(month=r.month, y=round(float(r.y), 4), e27=round(float(r.e27), 4),
         e_bu=round(float(r.e_bu), 4), e_oracle=round(float(r.e_oracle), 4),
         cell_err_tot=round(float(r.cell_err_tot), 4))
    for r in m[m["sharp"]].itertuples()]
out["exp2_0179"] = e179

# ---- サプライズの共通関数: 当月実績 - 直前12か月平均 (当月を除く過去のみ)
# 2025-10/11 は政府機関閉鎖期で項目・セル実績が欠測のため、直前12か月窓は
# 欠測月を除いた平均 (min_periods=6) とする。OOS 78か月の窓には常に10か月以上ある。
def surprise(ser):
    return ser - ser.shift(1).rolling(12, min_periods=6).mean()

# ---- EXP2-0180: セル実績サプライズと 0027 残差
bu_s = bu.copy()
bu_s["s_g"] = surprise(bu_s["cm2_goods"])
bu_s["s_s"] = surprise(bu_s["cm2_serv"])
mm = m.merge(bu_s[["s_g", "s_s"]], left_on="origin", right_index=True, how="left")
mm["ws_g"] = mm["w_cm2_goods"] * mm["s_g"]
mm["ws_s"] = mm["w_cm2_serv"] * mm["s_s"]
mm["ws_tot"] = mm["ws_g"] + mm["ws_s"]
e180 = {}
e180["n"] = int(len(mm))
e180["surprise_n"] = int(mm["ws_tot"].notna().sum())
e180["gap_note"] = ("2025-10/11 are missing in the cell series (shutdown gap); "
                    "trailing 12m means use available months in the window (min_periods=6).")
e180["weights_mean"] = dict(goods=float(mm["w_cm2_goods"].mean()),
                            serv=float(mm["w_cm2_serv"].mean()))
for col in ["ws_g", "ws_s", "ws_tot"]:
    e180[f"corr_e27_{col}"] = corr(mm["e27"], mm[col])
    e180[f"corr_e27_{col}_sharp"] = corr(mm.loc[mm["sharp"], "e27"], mm.loc[mm["sharp"], col])
    e180[f"corr_e27_{col}_normal"] = corr(mm.loc[~mm["sharp"], "e27"], mm.loc[~mm["sharp"], col])
    e180[f"slope_e27_on_{col}"] = ols_slope(mm[col], mm["e27"])
e180["sharp_months"] = [
    dict(month=r.month, e27=round(float(r.e27), 4),
         ws_goods=round(float(r.ws_g), 4), ws_serv=round(float(r.ws_s), 4),
         ws_total=round(float(r.ws_tot), 4))
    for r in mm[mm["sharp"]].itertuples()]
e180["note"] = ("Surprise = realised cell MoM minus trailing 12m mean (past months only). "
                "Post-hoc diagnostic using realised values.")
out["exp2_0180"] = e180

# ---- EXP2-0181: 項目別実績サプライズと残差
it = pd.read_csv(os.path.join(HERE, "firstrel_items.csv"), index_col=0, parse_dates=True)
it = it.sort_index()
it_s = pd.DataFrame({c: surprise(it[c]) for c in it.columns})
im = p27.merge(it_s, left_on="origin", right_index=True, how="left")
im["sharp"] = im["month"].isin(SHARP)
e181 = {}
e181["n"] = int(len(im))
labels = {"fr_shelter": "shelter", "fr_air": "airfare", "fr_lodg": "lodging",
          "fr_health": "health_insurance"}
e181["surprise_n"] = {lab: int(im[col].notna().sum()) for col, lab in labels.items()}
e181["gap_note"] = ("2025-10/11 are missing in firstrel_items.csv (shutdown gap); "
                    "trailing 12m means use available months in the window (min_periods=6).")
for col, lab in labels.items():
    e181[f"corr_e27_surprise_{lab}"] = corr(im["e27"], im[col])
    e181[f"corr_e27_surprise_{lab}_sharp"] = corr(im.loc[im["sharp"], "e27"], im.loc[im["sharp"], col])
    e181[f"corr_e27_surprise_{lab}_normal"] = corr(im.loc[~im["sharp"], "e27"], im.loc[~im["sharp"], col])
    e181[f"slope_e27_on_surprise_{lab}"] = ols_slope(im[col], im["e27"])
# 参考値の寄与換算 (2025-12 相対的重要度のコア内換算。住居+OER 約42.6%、医療保険 約1.1%)
im["ref_shelter_contrib"] = 0.426 * im["fr_shelter"]
im["ref_health_contrib"] = 0.011 * im["fr_health"]
e181["corr_e27_ref_shelter_contrib"] = corr(im["e27"], im["ref_shelter_contrib"])
e181["corr_e27_ref_health_contrib"] = corr(im["e27"], im["ref_health_contrib"])
e181["weights_note"] = ("Reference-only scale: shelter+OER ~42.6% and health insurance ~1.1% "
                       "of core (2025-12 relative importance, revision 6 section 7). "
                       "Not a fixed weight for the whole period. No weights on hand for "
                       "airfare/lodging, so no contribution conversion for them.")
top = im.reindex(im["e27"].abs().sort_values(ascending=False).index).head(10)
e181["top_abs_e_months"] = [
    dict(month=r.month, y=round(float(r.y), 4), pred=round(float(r.pred), 4),
         e27=round(float(r.e27), 4),
         s_shelter=None if pd.isna(r.fr_shelter) else round(float(r.fr_shelter), 4),
         s_air=None if pd.isna(r.fr_air) else round(float(r.fr_air), 4),
         s_lodg=None if pd.isna(r.fr_lodg) else round(float(r.fr_lodg), 4),
         s_health=None if pd.isna(r.fr_health) else round(float(r.fr_health), 4))
    for r in top.itertuples()]
e181["note"] = ("Shelter is the whole shelter aggregate (not rent/OER separately); "
                "health insurance is NSA. Surprises are post-hoc diagnostics using "
                "realised values.")
out["exp2_0181"] = e181

with open(os.path.join(HERE, "results_p2_wave59.json"), "w") as f:
    json.dump(out, f, ensure_ascii=False, indent=1)
print(json.dumps(out, ensure_ascii=False, indent=1))
