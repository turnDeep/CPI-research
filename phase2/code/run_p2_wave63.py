"""第63弾 (改訂6 段階3の継続、改訂8 §1の未分離の問い (a) に対応する候補の検証): TSA 検問所
スループットによる旅行需要の当月指標と残差・項目サプライズの対応。すべて診断。
予約・需要データで第62弾の相関低下を埋められることは未確認であり、本波は対応の有無を測る
診断に留める。3腕比較は原因の分解ではない。
- EXP2-0190: TSA 月次平均のサプライズ・前年比と 0027 残差・航空運賃サプライズの対応
- EXP2-0191: (a) 同 TSA 系列と宿泊サプライズ・残差の対応 (b) ホテル固有先行指標の取得可能性調査
事前固定は PHASE2.md「第63弾の事前固定」参照。サプライズ定義は第59・60弾と同一
(当月値 - 直前12か月平均、当月を含まない過去のみ)。対象月の CPI 実績は使わない。
TSA の位置づけ (改訂7の Manheim・ZORI と同じ): 公表時期を制限した現在ビンテージによる診断。
日次値は翌営業日午前9時までに公表され、対象月の月次平均は締切前に揃う。
"""
import json, os
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
PY = "/home/hatch/workspace/sp500-daily/venv/bin/python"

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

def surprise(s):
    """s: monthly Series (DatetimeIndex). surprise = x_t - mean(x_{t-12..t-1})."""
    return s - s.shift(1).rolling(12, min_periods=6).mean()

def corr(a, b):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 3:
        return None
    return float(np.corrcoef(a[ok], b[ok])[0, 1])

def slope_r2(x, y):
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if len(x) < 3 or x.std() == 0:
        return None, None
    b, a = np.polyfit(x, y, 1)
    pred = a + b * x
    ss_res = float(np.sum((y - pred) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    return float(b), float(1 - ss_res / ss_tot) if ss_tot > 0 else None

def evaluate(df, sx_col):
    """df has month, e27, sharp, sx_col. Returns metric dict (same as wave 60)."""
    d = df.dropna(subset=[sx_col]).copy()
    out = {"n": int(len(d))}
    for name, sub in [("all", d), ("sharp", d[d["sharp"]]), ("normal", d[~d["sharp"]])]:
        out[f"corr_{name}"] = corr(sub[sx_col], sub["e27"])
    b, r2 = slope_r2(d[sx_col], d["e27"])
    out["slope_all"] = b
    out["r2_all"] = r2
    sh = d[d["sharp"]]
    agree = int(np.sum(np.sign(sh[sx_col]) == np.sign(sh["e27"])))
    out["sharp_sign_agree"] = agree
    out["sharp_n"] = int(len(sh))
    c_all, c_norm = out["corr_all"], out["corr_normal"]
    out["guide_pass"] = bool(c_all is not None and c_all >= 0.3 and agree >= 6
                             and c_norm is not None and c_norm > 0)
    out["sharp_detail"] = [
        {"month": r["month"], "e": round(float(r["e27"]), 4),
         "sx": round(float(r[sx_col]), 4)}
        for _, r in sh.sort_values("month").iterrows()]
    return out

def align(base, series, name):
    s = series.copy()
    s.index = pd.to_datetime(s.index).strftime("%Y-%m")
    out = base.copy()
    out[name] = out["month"].map(s)
    return out

# ---- TSA monthly series (from acquired daily file) ----
daily = pd.read_csv(os.path.join(HERE, "tsa_daily.csv"), parse_dates=["date"])
daily = daily.drop_duplicates("date").sort_values("date").reset_index(drop=True)
assert daily["n"].notna().all()
assert (daily["date"].diff().dt.days.dropna() == 1).all(), "daily gaps"
daily["month"] = daily["date"].dt.to_period("M").dt.to_timestamp()
tsa_m = daily.groupby("month")["n"].mean().rename("tsa_avg")
tsa_m.index = pd.to_datetime(tsa_m.index)
tsa_m.to_frame().to_parquet(os.path.join(HERE, "tsa_monthly.parquet"))
acq = {"source": "https://www.tsa.gov/travel/passenger-volumes (+ yearly pages 2019-2025)",
       "acquired": "2026-11-15", "daily_n": int(len(daily)),
       "daily_range": [str(daily["date"].min().date()), str(daily["date"].max().date())],
       "daily_missing": 0, "daily_dupes": 0,
       "monthly_n": int(len(tsa_m)),
       "monthly_range": [str(tsa_m.index.min().date()), str(tsa_m.index.max().date())],
       "gate": "Daily values published by 9 a.m. next business day (TSA page); "
               "target-month monthly mean complete before CPI deadline "
               "(origin = business day before release, 16:00 ET).",
       "vintage": "Current vintage only (TSA publishes each daily count once; "
                  "no revision history published). Same position as Manheim/ZORI per revision 7."}

sx_tsa = surprise(tsa_m)
yoy_tsa = tsa_m / tsa_m.shift(12) - 1.0
yoy_tsa = yoy_tsa * 100.0  # pp units for readability; surprise is in persons/day

# ---- item surprises (first release values, same definition as waves 59-60) ----
fi = pd.read_csv(os.path.join(HERE, "firstrel_items.csv"), index_col=0, parse_dates=True)
fi.index = pd.to_datetime(fi.index)
sx_air_item = surprise(fi["fr_air"])
sx_lodg_item = surprise(fi["fr_lodg"])

base = p27[["month", "e27", "sharp"]].copy()
d = align(base, sx_tsa, "sx_tsa")
d = align(d, yoy_tsa, "yoy_tsa")
d = align(d, sx_air_item, "sx_air_item")
d = align(d, sx_lodg_item, "sx_lodg_item")

out = {"wave": 63, "date": "2026-11-15",
       "baseline": {"headline": "EXP2-0020", "headline_oos": 0.1732,
                    "core": "EXP2-0027", "core_oos": 0.1497},
       "note": "All diagnostic (stage 3 continuation of revision 6). TSA = "
               "release-gated current-vintage monthly demand proxy. Surprise = "
               "value - trailing 12m mean (past only), same definition as waves 59-60.",
       "acquisition": acq,
       "reference_wave59_realised_corr": {"air": 0.448, "lodg": 0.330}}

# ---- EXP2-0190: TSA vs e27 and vs realised airfare surprise ----
out["EXP2-0190"] = {
    "tsa_surprise_vs_e27": evaluate(d, "sx_tsa"),
    "tsa_yoy_vs_e27": evaluate(d, "yoy_tsa"),
    "tsa_surprise_vs_air_item_surprise": {
        "n": int(d.dropna(subset=["sx_tsa", "sx_air_item"]).shape[0]),
        "corr_all": corr(d["sx_tsa"], d["sx_air_item"]),
        "corr_sharp": corr(d[d["sharp"]]["sx_tsa"], d[d["sharp"]]["sx_air_item"]),
        "corr_normal": corr(d[~d["sharp"]]["sx_tsa"], d[~d["sharp"]]["sx_air_item"])},
    "tsa_yoy_vs_air_item_surprise": {
        "n": int(d.dropna(subset=["yoy_tsa", "sx_air_item"]).shape[0]),
        "corr_all": corr(d["yoy_tsa"], d["sx_air_item"]),
        "corr_sharp": corr(d[d["sharp"]]["yoy_tsa"], d[d["sharp"]]["sx_air_item"]),
        "corr_normal": corr(d[~d["sharp"]]["yoy_tsa"], d[~d["sharp"]]["sx_air_item"])}}

# ---- EXP2-0191 (a): TSA vs lodging surprise and e27 ----
out["EXP2-0191"] = {
    "tsa_surprise_vs_e27": evaluate(d, "sx_tsa"),
    "tsa_yoy_vs_e27": evaluate(d, "yoy_tsa"),
    "tsa_surprise_vs_lodg_item_surprise": {
        "n": int(d.dropna(subset=["sx_tsa", "sx_lodg_item"]).shape[0]),
        "corr_all": corr(d["sx_tsa"], d["sx_lodg_item"]),
        "corr_sharp": corr(d[d["sharp"]]["sx_tsa"], d[d["sharp"]]["sx_lodg_item"]),
        "corr_normal": corr(d[~d["sharp"]]["sx_tsa"], d[~d["sharp"]]["sx_lodg_item"])},
    "tsa_yoy_vs_lodg_item_surprise": {
        "n": int(d.dropna(subset=["yoy_tsa", "sx_lodg_item"]).shape[0]),
        "corr_all": corr(d["yoy_tsa"], d["sx_lodg_item"]),
        "corr_sharp": corr(d[d["sharp"]]["yoy_tsa"], d[d["sharp"]]["sx_lodg_item"]),
        "corr_normal": corr(d[~d["sharp"]]["yoy_tsa"], d[~d["sharp"]]["sx_lodg_item"])},
    "hotel_indicator_investigation": {
        "str_weekly": {
            "status": "not_obtainable",
            "finding": "STR/CoStar publishes weekly US hotel performance (occupancy/ADR/RevPAR) "
                       "in press releases (e.g. week ending 7 Nov 2026 published 12 Nov 2026, "
                       "~5 days after week end), but the full history is commercial (STAR reports) "
                       "and no free machine-readable monthly series exists. Rebuilding one would "
                       "require scraping ~350 weekly releases whose figures are often YoY% only.",
            "verdict": "保留 (取得不可)"},
        "hopper_hotel": {
            "status": "not_obtainable",
            "finding": "No public monthly hotel price index time series from Hopper was found; "
                       "Hopper publishes airfare analysis in reports, not a downloadable monthly "
                       "hotel series.",
            "verdict": "保留 (取得不可)"},
        "fred_hotel_occupancy": {
            "status": "not_obtainable",
            "finding": "No FRED monthly US hotel occupancy rate series was found.",
            "verdict": "保留 (取得不可)"}}}

with open(os.path.join(HERE, "results_p2_wave63.json"), "w") as f:
    json.dump(out, f, ensure_ascii=False, indent=1)

for exp in ["EXP2-0190", "EXP2-0191"]:
    for arm, m in out[exp].items():
        if isinstance(m, dict) and "corr_all" in m:
            print(f"{exp} {arm}: n={m.get('n')} corr_all={m.get('corr_all')} "
                  f"corr_sharp={m.get('corr_sharp')} corr_normal={m.get('corr_normal')} "
                  f"slope={m.get('slope_all')} R2={m.get('r2_all')} "
                  f"sharp_sign={m.get('sharp_sign_agree')}/{m.get('sharp_n')} "
                  f"guide={m.get('guide_pass')}")
print("WROTE results_p2_wave63.json")
print("TSA monthly:", acq["monthly_n"], "months", acq["monthly_range"])
