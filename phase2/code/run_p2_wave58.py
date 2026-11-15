"""第58弾 (改訂6 段階1): 初回公表値への再現経路の固定。すべて診断。
- EXP2-0176: 同ビンテージ分母で初回前月比を独立再計算し firstrel_unified.csv と照合。
- EXP2-0177: 最初の公表水準をつないだ経路との差 (1月/非1月分離)。
- EXP2-0178: 初回値と現在値の差の分解 (年代別・1月分離、丸め上限)。
"""
import json, os
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
VINT = os.path.join(HERE, "vintages")
SIDS = {"headline": "CPIAUCSL", "core": "CPILFESL"}

rd = pd.read_csv(os.path.join(HERE, "release_dates2.csv"))
rd = rd[rd["month"] >= "2003-01"].reset_index(drop=True)
uni = pd.read_csv(os.path.join(HERE, "firstrel_unified.csv")).set_index("month")

_cache = {}
def load_snapshot(sid, vdate):
    key = (sid, vdate)
    if key in _cache:
        return _cache[key]
    path = os.path.join(VINT, sid, vdate + ".csv")
    if not os.path.exists(path):
        _cache[key] = None
        return None
    s = pd.read_csv(path)
    vcol = [c for c in s.columns if c != "observation_date"][0]
    s["observation_date"] = pd.to_datetime(s["observation_date"])
    ser = s.set_index("observation_date")[vcol]
    _cache[key] = ser
    return ser

def vdate_of(row):
    v = row["cpi_bls"] if pd.notna(row["cpi_bls"]) else row["cpi_alfred"]
    return None if pd.isna(v) else str(v)[:10]

rows = []          # per month: repro mom (correct path), chained mom, levels
first_level = {k: {} for k in SIDS}   # month -> first-published level
for _, r in rd.iterrows():
    m = r["month"]; vd = vdate_of(r)
    t = pd.Timestamp(m + "-01"); prev = t - pd.DateOffset(months=1)
    rec = {"month": m, "vdate": vd}
    for key, sid in SIDS.items():
        ser = load_snapshot(sid, vd) if vd else None
        if ser is None:
            rec[key] = dict(repro=None, chained=None)
            continue
        cur, prv = ser.get(t), ser.get(prev)
        repro = (cur / prv - 1) * 100 if pd.notna(cur) and pd.notna(prv) else None
        if pd.notna(cur):
            first_level[key][m] = float(cur)
        rec[key] = dict(repro=repro, chained=None)
    rows.append(rec)

# chained path: denominator = previous month's own first-published level
months = [r["month"] for r in rows]
for i, rec in enumerate(rows):
    if i == 0:
        continue
    pm = months[i - 1]
    for key in SIDS:
        if rec["month"] in first_level[key] and pm in first_level[key]:
            rec[key]["chained"] = (first_level[key][rec["month"]] / first_level[key][pm] - 1) * 100

# current vintage: latest FULL-history snapshot per SID
# (2026-11-13.csv は部分ファイル (直近のみ) のため、全期間をカバーする最新版を使う)
current = {}
for key, sid in SIDS.items():
    chosen = None
    for fn in sorted(os.listdir(os.path.join(VINT, sid)), reverse=True):
        vd = fn.replace(".csv", "")
        ser = load_snapshot(sid, vd)
        if ser is not None and pd.notna(ser.get(pd.Timestamp("2003-01-01"))) \
                and pd.notna(ser.get(pd.Timestamp("2026-10-01"))):
            chosen = (vd, ser)
            break
    current[key] = chosen

def stats(diffs):
    d = np.array([x for x in diffs if x is not None and np.isfinite(x)], dtype=float)
    if len(d) == 0:
        return dict(n=0)
    a = np.abs(d)
    return dict(n=int(len(d)), mean_abs=float(a.mean()), max_abs=float(a.max()),
                mean=float(d.mean()), n_ge_001=int((a >= 0.01).sum()),
                n_ge_005=int((a >= 0.05).sum()))

out = {"wave": 58, "date": "2026-11-15",
       "baseline": {"headline": "EXP2-0020", "headline_oos": 0.1732,
                    "core": "EXP2-0027", "core_oos": 0.1497}}

# ---- EXP2-0176: reproduction vs unified
e176 = {}
for key, col in [("headline", "mom_headline"), ("core", "mom_core")]:
    diffs, worst = [], []
    for rec in rows:
        u = uni.loc[rec["month"], col] if rec["month"] in uni.index else np.nan
        rp = rec[key]["repro"]
        if rp is None or pd.isna(u):
            continue
        d = rp - float(u)
        diffs.append(d)
        worst.append((abs(d), rec["month"], d))
    worst.sort(reverse=True)
    e176[key] = dict(stats=stats(diffs),
                     n_gt_1e9=int(sum(1 for d in diffs if abs(d) > 1e-9)),
                     n_gt_00005=int(sum(1 for d in diffs if abs(d) > 0.0005)),
                     worst=[dict(month=m, diff=round(d, 6)) for _, m, d in worst[:5]])
out["exp2_0176"] = e176

# ---- EXP2-0177: chained vs correct
e177 = {}
for key in SIDS:
    all_d, jan_d, nonjan_d, worst = [], [], [], []
    for rec in rows:
        rp, ch = rec[key]["repro"], rec[key]["chained"]
        if rp is None or ch is None:
            continue
        d = ch - rp
        all_d.append(d)
        (jan_d if rec["month"].endswith("-01") else nonjan_d).append(d)
        worst.append((abs(d), rec["month"], d))
    worst.sort(reverse=True)
    e177[key] = dict(all=stats(all_d), jan=stats(jan_d), nonjan=stats(nonjan_d),
                     worst=[dict(month=m, diff=round(d, 4)) for _, m, d in worst[:8]])
out["exp2_0177"] = e177

# ---- EXP2-0178: first-release vs current vintage
e178 = {}
for key in SIDS:
    latest, ser = current[key]
    all_d, jan_d, nonjan_d = [], [], []
    eras = {"2003-2009": [], "2010-2019": [], "2020-2026": []}
    worst = []
    round_bounds = []
    for rec in rows:
        rp = rec[key]["repro"]
        if rp is None:
            continue
        t = pd.Timestamp(rec["month"] + "-01"); prev = t - pd.DateOffset(months=1)
        cur, prv = ser.get(t), ser.get(prev)
        if pd.isna(cur) or pd.isna(prv):
            continue
        cm = (cur / prv - 1) * 100
        d = cm - rp
        all_d.append(d)
        (jan_d if rec["month"].endswith("-01") else nonjan_d).append(d)
        y = int(rec["month"][:4])
        eras["2003-2009" if y <= 2009 else "2010-2019" if y <= 2019 else "2020-2026"].append(d)
        worst.append((abs(d), rec["month"], d))
        # rounding bound: levels published to 3 decimals -> each level err <= 0.0005
        round_bounds.append((0.0005 / prv + cur * 0.0005 / prv ** 2) * 100)
    worst.sort(reverse=True)
    e178[key] = dict(current_vintage=latest, all=stats(all_d), jan=stats(jan_d),
                     nonjan=stats(nonjan_d),
                     eras={k: stats(v) for k, v in eras.items()},
                     share_ge_005=float(np.mean([abs(x) >= 0.05 for x in all_d])) if all_d else None,
                     worst=[dict(month=m, diff=round(d, 4)) for _, m, d in worst[:8]],
                     rounding_bound_pp_max=float(max(round_bounds)) if round_bounds else None)
out["exp2_0178"] = e178

with open(os.path.join(HERE, "results_p2_wave58.json"), "w") as f:
    json.dump(out, f, ensure_ascii=False, indent=1)
print(json.dumps(out, ensure_ascii=False, indent=1))
