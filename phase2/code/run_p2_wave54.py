#!/usr/bin/env python3
"""第54弾 (2026-11-15): P2-b 当時版のみによる公式式 L_H の評価。
改訂4の P2-b。診断のみ。構成入力がすべて origin 時点で公開されていた版の
値である更新のみ L_H を計算し、1つでも未確認の入力がある更新は未検証とし、
後年版の値で補わない。完全形は P2-b の対象外。
"""
import json
import math
import os
import subprocess
import sys
import urllib.request

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import run_p2_wave50 as w50
import run_p2_wave53 as w53

PY = "/home/hatch/workspace/sp500-daily/venv/bin/python"
UPDATES = w50.UPDATES
UPS = [u[0] for u in UPDATES]

# ------------------------------------------------------------------ origins
rel_dates = pd.read_csv(os.path.join(HERE, "release_dates2.csv"), dtype=str)
ORIGIN = {}
for m in UPS:
    row = rel_dates[rel_dates["month"] == m]
    o = row["origin_date"].values[0] if len(row) else None
    if isinstance(o, float) and math.isnan(o):
        o = None
    ORIGIN[m] = o
ORIGIN["2025-10"] = "2025-11-12"  # 当初予定公表日 2025-11-13 の前営業日 (第46弾と同じ)

# ------------------------------------------------------------------ EXP2-0167
# 公表日の一次証拠: ローカル PDF の CreationDate を実測する。
PDFS = {
    "2023 mid-year": "p2_naic/naic_2023_midyear.pdf",
    "2024 annual": "p2_naic/naic_2024_annual.pdf",
    "2025 annual": "p2_naic/naic_2025_annual.pdf",
    "2026 mid-year": "p2_naic/naic_2026_midyear.pdf",
}


def pdf_creation_date(path):
    out = subprocess.run(["pdfinfo", path], capture_output=True, text=True,
                         timeout=60).stdout
    for line in out.splitlines():
        if line.startswith("CreationDate:"):
            return line.split(":", 1)[1].strip()
    return None


def http_get(url, timeout=40):
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, r.read()[:4000].decode("utf-8", "replace")
    except urllib.error.HTTPError as e:
        return e.code, ""
    except Exception as e:
        return None, f"{type(e).__name__}: {e}"


FETCH_TARGETS = [
    ("2022 annual", "content.naic.org/sites/default/files/2022-annual-health-industry-commentary.pdf"),
    ("2023 annual", "content.naic.org/sites/default/files/2023-annual-health-industry-commentary.pdf"),
    ("2025 mid-year (hyphen)", "content.naic.org/sites/default/files/health-2025-mid-year-industry-report.pdf"),
    ("2025 mid-year (no hyphen)", "content.naic.org/sites/default/files/health-2025mid-year-industry-report.pdf"),
    ("2025 mid-year (inline-files)", "content.naic.org/sites/default/files/inline-files/Health%202025%20Mid-Year%20Industry%20Report.pdf"),
]


def exp0167():
    creation = {k: pdf_creation_date(os.path.join(HERE, v)) for k, v in PDFS.items()}
    attempts = []
    for label, url in FETCH_TARGETS:
        av_url = "https://archive.org/wayback/available?url=" + url
        st, body = http_get(av_url)
        n_snap = None
        if st == 200:
            try:
                n_snap = len(json.loads(body).get("archived_snapshots", {}))
            except Exception:
                n_snap = "parse-error"
        cdx_url = ("http://web.archive.org/cdx/search/cdx?url=" + url +
                   "&output=json&fl=timestamp,original,statuscode&limit=5")
        st2, body2 = http_get(cdx_url)
        n_cdx = None
        if st2 == 200:
            try:
                rows = json.loads(body2)
                n_cdx = max(0, len(rows) - 1) if rows else 0
            except Exception:
                n_cdx = "parse-error"
        attempts.append({"file": label, "url": url,
                         "availability_status": st, "n_snapshots": n_snap,
                         "cdx_status": st2, "n_cdx_rows": n_cdx,
                         "fetched": bool(n_snap)})
    # 2025 mid-year 候補 URL への直接 HEAD (404/403 の区別)。
    direct = []
    for u in ["https://content.naic.org/sites/default/files/health-2025-mid-year-industry-report.pdf",
              "https://content.naic.org/sites/default/files/health-2025mid-year-industry-report.pdf"]:
        req = urllib.request.Request(u, method="HEAD",
                                     headers={"User-Agent": "Mozilla/5.0"})
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                direct.append({"url": u, "status": r.status})
        except urllib.error.HTTPError as e:
            direct.append({"url": u, "status": e.code})
        except Exception as e:
            direct.append({"url": u, "status": f"{type(e).__name__}: {e}"})
    # 版の監査表: 各更新の L_H 入力ごとに origin 時点で公開されていた版。
    # P2-a の H1/FY 表 (run_p2_wave50.py) の各値の版タグと照合する。
    # annual 版の公表は 2024・2025 年次版の CreationDate (5月下旬) からの
    # パターン推定であり一次証拠ではない (区別して記録)。
    audit = {
        # update: {input: (at-the-time version, p2a version, match?)}
        "2023-10": {"FY2021": ("2022 annual (pattern ~2023-05)", 2024, "後年版使用"),
                    "FY2022": ("2022 annual (pattern ~2023-05)", 2024, "後年版使用")},
        "2024-04": {"H1 2021": ("2023 mid-year (2023-10-17)", 2023, "一致"),
                    "H1 2022": ("2023 mid-year (2023-10-17)", 2023, "一致"),
                    "H1 2023": ("2023 mid-year (2023-10-17)", 2023, "一致"),
                    "FY2021": ("2022 annual (pattern ~2023-05)", 2024, "後年版使用"),
                    "FY2022": ("2022 annual (pattern ~2023-05)", 2024, "後年版使用")},
        "2024-10": {"H1 2023 v2024": ("2024 mid-year (2024-10-23, 検索)", 2024, "一致"),
                    "H1 2022": ("2024 mid-year (2024-10-23, 検索)", 2024, "一致"),
                    "H1 2021": ("2024 mid-year (2024-10-23, 検索)", 2023, "一致 (値は全版同一)"),
                    "FY2022": ("2023 annual (pattern ~2024-05-28)", 2024, "後年版使用"),
                    "FY2023": ("2023 annual (pattern ~2024-05-28)", 2024, "後年版使用")},
        "2025-04": {"H1 2024": ("2024 mid-year (2024-10-23, 検索)", 2024, "一致"),
                    "H1 2023 v2024": ("2024 mid-year (2024-10-23, 検索)", 2024, "一致"),
                    "H1 2022": ("2024 mid-year (2024-10-23, 検索)", 2024, "一致"),
                    "FY2023": ("2023 annual (pattern ~2024-05-28)", 2024, "後年版使用"),
                    "FY2022": ("2023 annual (pattern ~2024-05-28)", 2024, "後年版使用")},
        "2025-10": {"FY2024": ("2024 annual (2025-05-28)", 2024, "一致"),
                    "FY2023": ("2024 annual (2025-05-28)", 2024, "一致"),
                    "FY2022": ("2024 annual (2025-05-28)", 2024, "一致"),
                    "H1 2024": ("2024 mid-year (2024-10-23, 検索)", 2024, "一致"),
                    "H1 2023 v2024": ("2024 mid-year (2024-10-23, 検索) ※2025 MY 版値は未取得だが 2024/2026 MY 版で同一", 2024, "一致 (条件付き)"),
                    "H1 2022": ("2024 mid-year (2024-10-23, 検索)", 2024, "一致 (値は全版同一)")},
        "2026-04": {"H1 2025": ("2025 mid-year (pattern ~2025-10-17)", 2026, "後年版使用"),
                    "FY2024": ("2024 annual (2025-05-28)", 2024, "一致"),
                    "FY2023": ("2024 annual (2025-05-28)", 2024, "一致"),
                    "H1 2024": ("2024 mid-year (2024-10-23, 検索)", 2024, "一致"),
                    "H1 2023 v2024": ("2024 mid-year (2024-10-23, 検索)", 2024, "一致")},
        "2026-10": {"FY2025": ("2025 annual (2026-05-21)", 2025, "一致"),
                    "FY2024": ("2025 annual (2026-05-21)", 2025, "一致"),
                    "H1 2026": ("2026 mid-year (2026-10-14)", 2026, "一致"),
                    "H1 2025": ("2026 mid-year (2026-10-14)", 2026, "一致"),
                    "H1 2024": ("2026 mid-year (2026-10-14)", 2026, "一致 (値は全版同一)")},
    }
    return {"origins": ORIGIN, "pdf_creation_dates": creation,
            "fetch_attempts": attempts, "direct_head_2025my": direct,
            "version_audit": audit,
            "missing_versions": ["2022 annual (FY2021/FY2022)",
                                 "2023 annual (FY2021/FY2022/FY2023)",
                                 "2025 mid-year (H1 2025)"],
            "evidence_note": ("否定の判定 (P2-a の 2024 annual 版は 2025-05-28 公表のため "
                              "2024-04/2024-10/2025-04 の origin より後) は CreationDate の一次証拠。"
                              "当時版の特定 (2022/2023 annual・2025 mid-year の公表日) はパターン推定。")}


# ------------------------------------------------------------------ EXP2-0168
# CSV から版別 (NEP, HME) を読む。P2-a の H1/FY 表と照合してから使う。
def load_version_tables():
    agg = pd.read_csv(os.path.join(HERE, "p2_naic/naic_health_aggregates.csv"))
    h1, fy = {}, {}
    for _, r in agg.iterrows():
        key = (int(r["year"]), int(r["vintage_report"]))
        val = (float(r["net_earned_premium_m"]), float(r["total_hosp_med_exp_m"]))
        if r["period"] == "H1":
            h1[key] = val
        else:
            fy[key] = val
    return h1, fy


# 検証済みと判定する更新: 構成入力がすべて当時版の値であるもの。
# 2025-10: FY は 2024 annual、H1 は 2024 mid-year (H1 2023 は 2024/2026 MY 版で同一)。
# 2026-10: FY は 2025 annual、H1 は 2026 mid-year。
VERIFIED = {"2025-10", "2026-10"}
# 検証済み窓の版別テーブル (CSV から読む。P2-a の値と一致することを確認)。
VERIFIED_TABLES = {
    "2025-10": {"H1": {(2021, 2024): None, (2022, 2024): None,
                        (2023, 2024): None, (2024, 2024): None},
                "FY": {(2022, 2024): None, (2023, 2024): None, (2024, 2024): None}},
    "2026-10": {"H1": {(2024, 2026): None, (2025, 2026): None, (2026, 2026): None},
                "FY": {(2024, 2025): None, (2025, 2025): None}},
}


def exp0168():
    h1v, fyv = load_version_tables()
    # P2-a の H1/FY 表 (w50) と CSV の版別値の照合。
    checks = []
    for y, (nep, hme, v) in w50.H1.items():
        c = h1v.get((y, v))
        checks.append({"H1": y, "vintage": v,
                       "match_csv": c == (float(nep), float(hme)) if c else False})
    for y, (nep, hme, v) in w50.FY.items():
        c = fyv.get((y, v))
        checks.append({"FY": y, "vintage": v,
                       "match_csv": c == (float(nep), float(hme)) if c else False})
    w53r = json.load(open(os.path.join(HERE, "results_p2_wave53.json")))
    rel53 = w53r["exp2_0164"]["rel"]
    fr = w50.load_actual()
    rel_b = {}
    for u in sorted(VERIFIED):
        upd = [x for x in UPDATES if x[0] == u][0]
        _, (ey, eh), v23 = upd
        ends = w50._halves_ending(ey, eh, n=4)
        # 当時版のテーブルで TTM 比率を組み直す (w50 の関数を CSV 値で再現)。
        def ttm_r_v(y, h):
            if h == 2:
                nep, hme = fyv[(y, 2024 if u == "2025-10" else 2025)]
                return (nep - hme) / hme
            # H1 期末 = 前年 H2 + 当年 H1
            if u == "2025-10":
                nep_h1, hme_h1 = h1v[(y, 2024)]
                nep_fy, hme_fy = fyv[(y - 1, 2024)]
                nep_h1p, hme_h1p = h1v[(y - 1, 2024)]
            else:
                nep_h1, hme_h1 = h1v[(y, 2026)]
                nep_fy, hme_fy = fyv[(y - 1, 2025)]
                nep_h1p, hme_h1p = h1v[(y - 1, 2026)]
            nep = nep_h1 + nep_fy - nep_h1p
            hme = hme_h1 + hme_fy - hme_h1p
            return (nep - hme) / hme
        rs_old_to_new = [ttm_r_v(y, h) for (y, h) in ends]
        rs = rs_old_to_new[::-1]  # 新しい順 [T_H, T_{H-1}, T_{H-2}, T_{H-3}]
        rel = w53.bls_relative(rs)
        rel_b[u] = {"rel_p2b": round(rel, 6), "rel_p2a": rel53[u],
                    "diff": round(rel - rel53[u], 6),
                    "ttm_new_to_old": [round(r, 6) for r in rs]}
    # 主表: 検証済み窓のみ 6か月累積。
    windows = []
    for u in sorted(VERIFIED):
        rel = rel_b[u]["rel_p2b"]
        start = pd.Timestamp(u + "-01")
        months = pd.date_range(start, periods=6, freq="MS")
        actual = fr.reindex(months)
        k = int(actual.notna().sum())
        act_cum = float(np.prod(1 + actual.dropna() / 100) - 1) * 100 if k else None
        windows.append({
            "update": u, "status": "検証済み",
            "rel_p2b": rel_b[u]["rel_p2b"], "rel_p2a": rel_b[u]["rel_p2a"],
            "n_observed": k,
            "actual_cum_pct": None if act_cum is None else round(act_cum, 4),
            "recon_cum_full_pct": round((rel - 1) * 100, 4),
            "recon_cum_k_pct": None if k == 0 else round((rel ** (k / 6) - 1) * 100, 4),
            "sign_match_full": (None if act_cum is None else
                                bool((act_cum > 0) == ((rel - 1) > 0))),
            "monthly_recon_pct": round((rel ** (1 / 6) - 1) * 100, 4),
        })
    unverified = []
    for u in UPS:
        if u not in VERIFIED:
            reason = {"2023-10": "FY2021/FY2022 は 2022 annual 版の値が必要だが未取得 (P2-a は 2024 annual 版を使用)",
                      "2024-04": "FY2021/FY2022 は 2022 annual 版の値が必要だが未取得 (P2-a は 2024 annual 版を使用)",
                      "2024-10": "FY2022/FY2023 は 2023 annual 版の値が必要だが未取得 (P2-a は 2024 annual 版を使用)",
                      "2025-04": "FY2022/FY2023 は 2023 annual 版の値が必要だが未取得 (P2-a は 2024 annual 版を使用)",
                      "2026-04": "H1 2025 は 2025 mid-year 版の値が必要だが未取得 (P2-a は 2026 mid-year 版を使用)"}[u]
            unverified.append({"update": u, "status": "未検証", "reason": reason})
    # 月次統計 (検証済み窓の月のみ)。
    rows = []
    for u in sorted(VERIFIED):
        m = rel_b[u]["rel_p2b"] ** (1 / 6) - 1
        start = pd.Timestamp(u + "-01")
        for mo in pd.date_range(start, periods=6, freq="MS"):
            if mo in fr.index and not pd.isna(fr.loc[mo]):
                rows.append({"month": str(mo.date())[:7], "update": u,
                             "actual": float(fr.loc[mo]), "recon": m * 100})
    mdf = pd.DataFrame(rows)
    if len(mdf):
        err = mdf["recon"] - mdf["actual"]
        monthly = {"n": int(len(mdf)),
                   "corr": round(float(np.corrcoef(mdf["recon"], mdf["actual"])[0, 1]), 4) if len(mdf) > 2 else None,
                   "rmse_recon": round(float(np.sqrt(np.mean(err ** 2))), 4),
                   "rmse_naive0": round(float(np.sqrt(np.mean(mdf["actual"] ** 2))), 4),
                   "bias_recon": round(float(np.mean(err)), 4)}
    else:
        monthly = {"n": 0}
    return {"csv_crosscheck": checks, "rel_p2b": rel_b,
            "windows_verified": windows, "windows_unverified": unverified,
            "monthly_verified_only": monthly}


# ------------------------------------------------------------------ EXP2-0169
# 感度: 不足入力の RE 比率 R を δ (pp) だけ動かし、6か月累積の符号反転と
# ±1pp 移動に必要な最小 |δ| を求める。他の入力は P2-a の値に固定。
def _r(nep, hme):
    return (nep - hme) / hme


def _ttm_r_override(H1o, FYo, y, h, v23):
    def half(y2, h2):
        if h2 == 1:
            if y2 == 2023 and v23 == 2024:
                return H1o["H1_2023_V2024"]
            return H1o[y2]
        nep_fy, hme_fy = FYo[y2]
        if y2 == 2023 and v23 == 2024:
            nep_h1, hme_h1 = H1o["H1_2023_V2024"]
        else:
            nep_h1, hme_h1 = H1o[y2]
        return (nep_fy - nep_h1, hme_fy - hme_h1)
    if h == 2:
        nep, hme = FYo[y]
        return _r(nep, hme)
    nep_h1, hme_h1 = half(y, 1)
    nep_fy, hme_fy = FYo[y - 1]
    nep_h1p, hme_h1p = half(y - 1, 1)
    return _r(nep_h1 + nep_fy - nep_h1p, hme_h1 + hme_fy - hme_h1p)


def _rel_with_override(kind, year, delta_pp, v23_map):
    """kind: 'FY' or 'H1'。指定した入力の RE 比率を delta_pp だけ動かす
    (HME 固定、NEP を動かす)。更新ごとの REL を返す。"""
    H1o = {y: (nep, hme) for y, (nep, hme, _) in w50.H1.items()}
    H1o["H1_2023_V2024"] = w50.H1_2023_V2024[:2]
    FYo = {y: (nep, hme) for y, (nep, hme, _) in w50.FY.items()}
    if kind == "FY":
        nep, hme = FYo[year]
        r = _r(nep, hme) + delta_pp / 100.0
        FYo[year] = (hme * (1 + r), hme)
    else:
        nep, hme = H1o[year]
        r = _r(nep, hme) + delta_pp / 100.0
        H1o[year] = (hme * (1 + r), hme)
        if year == 2023:
            pass  # H1 2023 の感度は本波の対象外 (v2023/v2024 とも当時版が確定済み)
    out = {}
    for upd, (ey, eh), v23 in UPDATES:
        if upd == "2023-10":
            r21 = _r(*FYo[2021])
            r22 = _r(*FYo[2022])
            out[upd] = w53.transition_relative(r21, r22)
            continue
        ends = w50._halves_ending(ey, eh, n=4)
        rs = [_ttm_r_override(H1o, FYo, y, h, v23) for (y, h) in ends]
        out[upd] = w53.bls_relative(rs[::-1])
    return out


def _find_threshold(update, kind, year, base_cum):
    """符号反転と ±1pp 移動に必要な最小 |δ| (pp)。δ は -5〜+5pp を 0.01pp 刻みで走査。"""
    res = {"sign_flip_delta_pp": None, "move_1pp_delta_pp": None}
    for k in range(0, 501):
        d = k / 100.0
        for dd in ([0.0] if k == 0 else [d, -d]):
            rel = _rel_with_override(kind, year, dd, None)[update]
            cum = (rel - 1) * 100
            if res["sign_flip_delta_pp"] is None and (cum > 0) != (base_cum > 0):
                res["sign_flip_delta_pp"] = dd
            if res["move_1pp_delta_pp"] is None and abs(cum - base_cum) >= 1.0:
                res["move_1pp_delta_pp"] = dd
        if res["sign_flip_delta_pp"] is not None and res["move_1pp_delta_pp"] is not None:
            break
    return res


def exp0169():
    w53r = json.load(open(os.path.join(HERE, "results_p2_wave53.json")))
    rel53 = w53r["exp2_0164"]["rel"]
    # ベースケースの再現確認 (δ=0 で P2-a の REL と一致)。
    base = _rel_with_override("FY", 2021, 0.0, None)
    repro = {u: round(base[u] - rel53[u], 6) for u in UPS}
    # 未検証窓と不足入力。
    cases = [
        ("2023-10", "FY", 2022), ("2023-10", "FY", 2021),
        ("2024-04", "FY", 2022), ("2024-04", "FY", 2021),
        ("2024-10", "FY", 2023), ("2024-10", "FY", 2022),
        ("2025-04", "FY", 2023), ("2025-04", "FY", 2022),
        ("2026-04", "H1", 2025),
    ]
    out = []
    for update, kind, year in cases:
        base_cum = (rel53[update] - 1) * 100
        th = _find_threshold(update, kind, year, base_cum)
        out.append({"update": update, "missing_input": f"{kind}{year}",
                    "base_cum_pct": round(base_cum, 4), **th})
    return {"base_reproduction_diff_vs_wave53": repro,
            "sensitivity": out,
            "observed_revision_scale_pp": {
                "H1 RE ratio 2023->2024 MY": -0.04,
                "FY RE ratio 2024->2025 annual": 0.00},
            "note": ("必要改定幅は、不足版の値が P2-a の値からどれだけずれれば窓の符号・"
                     "大きさが変わるかの目安であり、不足版の実際の値の推定ではない。")}


def main():
    e167 = exp0167()
    e168 = exp0168()
    e169 = exp0169()
    result = {
        "wave": 54, "date": "2026-11-15",
        "baseline": {"headline": "EXP2-0020", "headline_oos": 0.1732,
                     "core": "EXP2-0027", "core_oos": 0.1497},
        "exp2_0167": e167, "exp2_0168": e168, "exp2_0169": e169,
    }
    with open(os.path.join(HERE, "results_p2_wave54.json"), "w") as f:
        json.dump(result, f, ensure_ascii=False, indent=1)
    print(json.dumps(result, ensure_ascii=False)[:6000])


if __name__ == "__main__":
    main()
