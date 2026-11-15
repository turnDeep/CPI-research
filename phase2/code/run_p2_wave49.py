#!/usr/bin/env python3
"""第49弾 (P2 第4波): EXP2-0152 / EXP2-0153 / EXP2-0154.

事前固定は PHASE2.md「第49弾の事前固定」セクションに従う。
- EXP2-0152: 医療費総合指数の初回値前月比系列の構築。
  主因子 NSA (CPIMEDNS = BLS CUUR0000SAM): 初回値 = 現在ビンテージである
  ことを ALFRED ビンテージの抜き取り照合 (12か月、許容差 0.005pp) で確認。
  許容差を超えた月があれば NSA 系列を対象月 2024-03〜2026-10 について
  ALFRED ビンテージから全量構築に切り替える。
  感度分析用 SA (CUSR0000SAM2、医療費サービス SA): fetch_firstrel.py と
  同一の統一規則で初回値前月比を構築 (対象月 2024-03〜2026-10)。
  (総合 SA 系列は ALFRED に存在しないため本波では扱わない。訂正は
  PHASE2.md「第49弾の事前固定への訂正」を参照。)
- EXP2-0153: 完全形・同時点 m_full(t) = (1+m_RE(t)) x (1+g_nsa(t)) - 1。
  m_RE は第47弾の REL_u の6乗根 (results_p2_wave47.json の REL 値を
  再利用)。同時点版は診断専用。
- EXP2-0154: 完全形・遅行版 m_full_lag(t) = (1+m_RE(t)) x (1+g_nsa(t-1)) - 1。
  遅行版は origin 時点で利用可能。
"""
import json
import os
import subprocess

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "vintages")


def fetch_alfred(sid, vd):
    """ALFRED vintage snapshot (fetch_firstrel.py と同一)。"""
    d = os.path.join(OUT, sid)
    os.makedirs(d, exist_ok=True)
    path = os.path.join(d, vd + ".csv")
    if os.path.exists(path) and os.path.getsize(path) > 100:
        return path
    url = (f"https://alfred.stlouisfed.org/graph/alfredgraph.csv?"
           f"id={sid}&vintage_date={vd}")
    tmp = path + ".tmp"
    subprocess.run(["curl", "-s", "--max-time", "60", url, "-o", tmp],
                   check=True)
    with open(tmp) as f:
        head = f.read(60)
    if "observation_date" not in head:
        os.remove(tmp)
        raise RuntimeError(f"bad response {sid} {vd}: {head!r}")
    os.rename(tmp, path)
    return path


def fetch_fred_current(sid):
    """現在ビンテージ (FRED fredgraph.csv は当環境では CSV を返さないため、
    ALFRED の最新ビンテージ 2026-11-10 のスナップショットで代用する。
    2026-10 分 CPI 公表 (2026-11-10) 後のスナップショットであり、現在
    ビンテージと同等。キャッシュは vintages/<SID>/2026-11-10.csv。"""
    return fetch_alfred(sid, "2026-11-10")


def _series_from_alfred(path):
    s = pd.read_csv(path)
    vcol = [c for c in s.columns if c != "observation_date"][0]
    s["observation_date"] = pd.to_datetime(s["observation_date"])
    return s.set_index("observation_date")[vcol]


def _mom(levels, month):
    t = pd.Timestamp(month + "-01")
    cur, prev = levels.get(t), levels.get(t - pd.DateOffset(months=1))
    if pd.isna(cur) or pd.isna(prev):
        return None
    return (cur / prev - 1) * 100


# ---------------------------------------------------------------- EXP2-0152
SAMPLE_MONTHS = ["2015-06", "2018-01", "2020-04", "2021-06", "2022-07",
                 "2023-04", "2024-04", "2024-10", "2025-04", "2025-09",
                 "2026-04", "2026-10"]
TARGET_MONTHS = pd.date_range("2024-03-01", "2026-10-01", freq="MS")
TOL_PP = 0.005


def exp0152():
    rd = pd.read_csv(os.path.join(HERE, "release_dates2.csv"))
    rd = rd.set_index("month")

    def release_date(month):
        r = rd.loc[month]
        v = r["cpi_bls"] if pd.notna(r["cpi_bls"]) else r["cpi_alfred"]
        return None if pd.isna(v) else str(v)[:10]

    fetch_failures = []

    # --- NSA 現在ビンテージ (ALFRED 2026-11-10 スナップショットで代用) ---
    # CPIMEDNS = BLS CUUR0000SAM (医療費総合 NSA) の FRED/ALFRED ID。
    # CUSR0000SAM2 = 医療費サービス SA (感度分析用。総合 SA は ALFRED になし)。
    cur_nsa = _series_from_alfred(fetch_fred_current("CPIMEDNS"))
    cur_sa = _series_from_alfred(fetch_fred_current("CUSR0000SAM2"))

    # --- NSA 抜き取り照合 (ALFRED ビンテージ vs 現在ビンテージ) ---
    checks = []
    for m in SAMPLE_MONTHS:
        vd = release_date(m)
        if vd is None:
            checks.append({"month": m, "release_date": None,
                           "vintage_mom_pct": None, "current_mom_pct": None,
                           "diff_pp": None, "note": "公表日なし"})
            continue
        try:
            lv = _series_from_alfred(fetch_alfred("CPIMEDNS", vd))
        except Exception as ex:
            fetch_failures.append({"sid": "CPIMEDNS", "month": m,
                                   "vintage_date": vd, "error": str(ex)})
            checks.append({"month": m, "release_date": vd,
                           "vintage_mom_pct": None, "current_mom_pct": None,
                           "diff_pp": None, "note": f"取得失敗: {ex}"})
            continue
        vm = _mom(lv, m)
        cm = _mom(cur_nsa, m)
        diff = None if (vm is None or cm is None) else vm - cm
        checks.append({
            "month": m, "release_date": vd,
            "vintage_mom_pct": None if vm is None else round(vm, 4),
            "current_mom_pct": None if cm is None else round(cm, 4),
            "diff_pp": None if diff is None else round(diff, 4),
            "within_tol": None if diff is None else bool(abs(diff) <= TOL_PP),
        })
    bad = [c for c in checks if c.get("within_tol") is False]
    n_fail_check = len([c for c in checks if "取得失敗" in str(c.get("note", ""))])
    nsa_verified = (len(bad) == 0 and n_fail_check == 0
                    and all(c.get("within_tol") for c in checks
                            if c.get("within_tol") is not None))
    max_diff = max([abs(c["diff_pp"]) for c in checks
                    if c.get("diff_pp") is not None], default=None)

    # --- NSA 初回値前月比 (照合通過なら現在ビンテージ、そうでなければ全量構築) ---
    nsa_fallback = not nsa_verified
    nsa_fr = {}
    if not nsa_fallback:
        for m in TARGET_MONTHS:
            nsa_fr[m.strftime("%Y-%m")] = _mom(cur_nsa, m.strftime("%Y-%m"))
    else:
        for m in TARGET_MONTHS:
            ms = m.strftime("%Y-%m")
            vd = release_date(ms)
            if vd is None:
                nsa_fr[ms] = None
                continue
            try:
                lv = _series_from_alfred(fetch_alfred("CPIMEDNS", vd))
                nsa_fr[ms] = _mom(lv, ms)
            except Exception as ex:
                fetch_failures.append({"sid": "CPIMEDNS", "month": ms,
                                       "vintage_date": vd, "error": str(ex)})
                nsa_fr[ms] = None

    # --- SA 初回値前月比 (ALFRED ビンテージ、統一規則) ---
    sa_fr = {}
    sa_notes = {}
    for m in TARGET_MONTHS:
        ms = m.strftime("%Y-%m")
        vd = release_date(ms)
        if vd is None:
            sa_fr[ms] = None
            sa_notes[ms] = "CPI 未公表のためビンテージなし"
            continue
        try:
            lv = _series_from_alfred(fetch_alfred("CUSR0000SAM2", vd))
            sa_fr[ms] = _mom(lv, ms)
            if sa_fr[ms] is None:
                sa_notes[ms] = "スナップショットに当月または前月水準なし"
        except Exception as ex:
            fetch_failures.append({"sid": "CUSR0000SAM2", "month": ms,
                                   "vintage_date": vd, "error": str(ex)})
            sa_fr[ms] = None
            sa_notes[ms] = f"取得失敗: {ex}"

    rows = []
    for m in TARGET_MONTHS:
        ms = m.strftime("%Y-%m")
        rows.append({
            "month": ms, "release_date": release_date(ms),
            "mom_nsa_cpimedns_fr": nsa_fr[ms],
            "mom_nsa_cpimedns_current": _mom(cur_nsa, ms),
            "mom_sa_cusrsam2_fr": sa_fr[ms],
            "mom_sa_cusrsam2_current": _mom(cur_sa, ms),
            "note_sa": sa_notes.get(ms, ""),
        })
    sam = pd.DataFrame(rows)
    sam.to_csv(os.path.join(HERE, "sam_firstrel.csv"), index=False)

    # SA 初回値 vs 現在ビンテージの比較 (対象月)
    j = sam.dropna(subset=["mom_sa_cusrsam2_fr", "mom_sa_cusrsam2_current"])
    sa_diff = (j["mom_sa_cusrsam2_fr"] - j["mom_sa_cusrsam2_current"])
    out = {
        "nsa_series": "CPIMEDNS (BLS CUUR0000SAM と同一系列。Medical care, NSA)",
        "sa_series": "CUSR0000SAM2 (Medical care services, SA。感度分析用)",
        "services_only_note": ("主因子は医療費総合 NSA (CPIMEDNS)。SA 感度分析は"
                               "サービス限定 (CUSR0000SAM2)。総合 SA 系列は ALFRED "
                               "に存在しないため本波では扱わない。NSA サービス限定 "
                               "(CUUR0000SAM2) は次波の主因子代替候補。"),
        "nsa_verification_sample": checks,
        "nsa_verification_max_abs_diff_pp": max_diff,
        "nsa_verified_firstrel_equals_current": bool(nsa_verified),
        "nsa_fallback_full_vintage_build": bool(nsa_fallback),
        "sa_firstrel_months": int(sam["mom_sa_cusrsam2_fr"].notna().sum()),
        "sa_firstrel_vs_current": {
            "n": int(len(j)),
            "max_abs_diff_pp": (None if len(j) == 0
                                else round(float(sa_diff.abs().max()), 4)),
            "mean_abs_diff_pp": (None if len(j) == 0
                                 else round(float(sa_diff.abs().mean()), 4)),
        },
        "sa_missing_months": sam[sam["mom_sa_cusrsam2_fr"].isna()][
            ["month", "note_sa"]].to_dict("records"),
        "fetch_failures": fetch_failures,
        "output": "sam_firstrel.csv",
        "gate_note": ("SAM(t) は SEME(t) と同一の CPI 公表で出るため、同時点の "
                      "g(t) を使う完全形は診断専用。遅行版 g(t-1) は前月分 CPI "
                      "公表で入手済みのため origin 時点で利用可能。"),
    }
    print("EXP2-0152:", json.dumps(out, ensure_ascii=False), flush=True)
    return out, sam


# ---------------------------------------------------------------- EXP2-0153/0154
UPDATES = ["2023-10", "2024-04", "2024-10", "2025-04", "2025-10",
           "2026-04", "2026-10"]


def _stats(d, label):
    if len(d) == 0:
        return {"label": label, "n": 0}
    err = d["recon"] - d["actual"]
    err0 = 0.0 - d["actual"]
    errp = d["naive_persist"] - d["actual"]
    return {
        "label": label, "n": int(len(d)),
        "corr": round(float(np.corrcoef(d["recon"], d["actual"])[0, 1]), 4)
                if len(d) > 2 else None,
        "rmse_recon": round(float(np.sqrt(np.mean(err ** 2))), 4),
        "rmse_naive0": round(float(np.sqrt(np.mean(err0 ** 2))), 4),
        "rmse_naive_persist": round(float(np.sqrt(np.mean(errp ** 2))), 4),
        "bias_recon": round(float(np.mean(err)), 4),
        "mean_actual": round(float(np.mean(d["actual"])), 4),
        "mean_recon": round(float(np.mean(d["recon"])), 4),
    }


def exp0153_0154(sam):
    # REL の再利用 (第47弾) と一致確認 (第48弾の rel_w47 とも照合)
    r47 = json.load(open(os.path.join(HERE, "results_p2_wave47.json")))
    r48 = json.load(open(os.path.join(HERE, "results_p2_wave48.json")))
    rel = r47["exp2_0150"]["rel"]
    assert rel == r48["exp2_0151"]["rel_w47"], "REL mismatch vs wave 48"
    m_re = {u: (rel[u] ** (1 / 6) - 1) * 100 for u in UPDATES[1:]}

    fr = pd.read_csv(os.path.join(HERE, "firstrel_items.csv"),
                     index_col=0, parse_dates=True)["fr_health"]
    g_nsa = dict(zip(sam["month"], sam["mom_nsa_cpimedns_fr"]))
    g_sa = dict(zip(sam["month"], sam["mom_sa_cusrsam2_fr"]))

    def _prev(g, month):
        pm = (pd.Timestamp(month + "-01") - pd.DateOffset(months=1)
              ).strftime("%Y-%m")
        return g.get(pm)

    # 月次行 (観測月のみ)
    rows = []
    for u in UPDATES[1:]:
        start = pd.Timestamp(u + "-01")
        for mo in pd.date_range(start, periods=6, freq="MS"):
            ms = mo.strftime("%Y-%m")
            if mo not in fr.index or pd.isna(fr.loc[mo]):
                continue
            gn, gs = g_nsa.get(ms), g_sa.get(ms)
            gnl, gsl = _prev(g_nsa, ms), _prev(g_sa, ms)
            mr = m_re[u]
            row = {"month": ms, "update": u,
                   "actual": float(fr.loc[mo]), "m_re": round(mr, 4),
                   "g_nsa": gn, "g_sa": gs,
                   "g_nsa_lag": gnl, "g_sa_lag": gsl}
            for key, g in (("full_nsa", gn), ("full_sa", gs),
                           ("lag_nsa", gnl), ("lag_sa", gsl)):
                row["m_" + key] = (None if g is None or pd.isna(g) else
                                   round((1 + mr / 100) * (1 + g / 100) * 100
                                         - 100, 4))
            rows.append(row)
    mdf = pd.DataFrame(rows)

    # ナイーブ (ii) 直前更新窓の実績月平均の持続 (第47弾と同一)
    prev_mean = {}
    for i, u in enumerate(UPDATES[1:]):
        if i == 0:
            prev_mean[u] = 0.0
        else:
            prev_u = UPDATES[i]  # UPDATES[1:] の直前
            start = pd.Timestamp(prev_u + "-01")
            prev_mean[u] = float(
                fr.reindex(pd.date_range(start, periods=6, freq="MS")).mean())
    mdf["naive_persist"] = mdf["update"].map(prev_mean)

    def stats_for(col):
        d = mdf.dropna(subset=[col]).copy()
        d = d.rename(columns={col: "recon"})
        dev_updates = ["2024-04", "2024-10", "2025-04"]
        oos_updates = ["2025-10", "2026-04", "2026-10"]
        return {
            "all": _stats(d, "all (2024-04〜2026-10, 観測月)"),
            "dev": _stats(d[d["update"].isin(dev_updates)], "DEV"),
            "oos": _stats(d[d["update"].isin(oos_updates)], "OOS"),
            "n_months": int(len(d)),
        }

    # 更新窓ごとの累積比較
    windows = []
    for u in UPDATES[1:]:
        start = pd.Timestamp(u + "-01")
        months = pd.date_range(start, periods=6, freq="MS")
        actual = fr.reindex(months)
        k = int(actual.notna().sum())
        act_cum = (float(np.prod(1 + actual.dropna() / 100) - 1) * 100
                   if k else None)
        w = {"update": u,
             "months": [str(d.date())[:7] for d in months],
             "n_observed": k,
             "actual_cum_pct": None if act_cum is None else round(act_cum, 4)}
        for key in ("full_nsa", "full_sa", "lag_nsa", "lag_sa"):
            sub = mdf[mdf["update"] == u].dropna(subset=["m_" + key])
            cum_k = (float(np.prod(1 + sub["m_" + key] / 100) - 1) * 100
                     if len(sub) else None)
            # 全6か月の再構成累積 (将来月の SAM が未公表の窓は None)
            full_months = [str(d.date())[:7] for d in months]
            gcol = {"full_nsa": g_nsa, "full_sa": g_sa,
                    "lag_nsa": None, "lag_sa": None}[key]
            cum_full = None
            if gcol is not None:
                gs = [gcol.get(mm) for mm in full_months]
                if all(g is not None and not pd.isna(g) for g in gs):
                    cum_full = (float(np.prod(
                        [(1 + m_re[u] / 100) * (1 + g / 100)
                         for g in gs]) - 1) * 100)
            w[f"recon_cum_k_pct_{key}"] = (None if cum_k is None
                                           else round(cum_k, 4))
            w[f"recon_cum_full_pct_{key}"] = (None if cum_full is None
                                              else round(cum_full, 4))
            w[f"sign_match_k_{key}"] = (
                None if (act_cum is None or cum_k is None) else
                bool((act_cum > 0) == (cum_k > 0)))
        windows.append(w)

    out = {
        "rel_reused_from_wave47": {u: rel[u] for u in UPDATES[1:]},
        "rel_matches_wave48": True,
        "monthly_m_re_pct": {u: round(m_re[u], 4) for u in UPDATES[1:]},
        "windows": windows,
        "stats_full_nsa": stats_for("m_full_nsa"),
        "stats_full_sa_sensitivity": stats_for("m_full_sa"),
        "stats_lag_nsa": stats_for("m_lag_nsa"),
        "stats_lag_sa_sensitivity": stats_for("m_lag_sa"),
        "stats_m_re_only_wave47_same_months": stats_for("m_re"),
        "monthly_rows": mdf.round(4).to_dict("records"),
        "notes": [
            "同時点版 (full) は診断専用。SAM(t) は SEME(t) と同一の CPI 公表で出るため origin 時点で入手不可。",
            "遅行版 (lag) は origin 時点で利用可能 (g(t-1) は前月分 CPI 公表で入手済み)。",
            "第47弾の比率のみ再構成 (m_re) と同一月集合での比較。",
        ],
    }
    print("EXP2-0153/0154:", json.dumps(out, ensure_ascii=False), flush=True)
    return out


def main():
    r152, sam = exp0152()
    r153_154 = exp0153_0154(sam)
    res = {"wave": 49, "date": "2026-11-15",
           "baseline": {"headline": "EXP2-0020", "headline_oos": 0.1732,
                        "core": "EXP2-0027", "core_oos": 0.1497},
           "exp2_0152": r152, "exp2_0153": r153_154, "exp2_0154": r153_154}
    with open(os.path.join(HERE, "results_p2_wave49.json"), "w") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    print("SAVED results_p2_wave49.json", flush=True)


if __name__ == "__main__":
    main()
