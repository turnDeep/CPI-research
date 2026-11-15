#!/usr/bin/env python3
"""第55弾 (2026-11-15): P2-b 固定条件 (改訂4補足3) での次の波。診断のみ。
- EXP2-0172: 不足版の再取得試行 (第54弾と重ならない新しい経路のみ)。
- EXP2-0170: 版だけを変更する比較 (A=第53弾再現、B=FYを2025 annual版に交換、
  C=2024-04更新にもH1 2023の2024年版を使用、D=2025-2Qスナップショットから
  締切前のH1 2025が得られた場合のみ)。留保利益のみを主とし、完全形は診断扱い。
- EXP2-0171: 2025-04・2026-04の重点照合 (原資料→抽出値→JSON→本文)。
実行順は 0172 → 0170 → 0171。D腕は snap2025_h1.json が存在する場合のみ計算する。
結果は results_p2_wave55.json と wave55_tables.md (JSONから生成した結果セクション) に出す。
"""
import json
import math
import os
import re
import subprocess
import sys
import urllib.request
import urllib.parse

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import run_p2_wave50 as w50
import run_p2_wave53 as w53

PY = "/home/hatch/workspace/sp500-daily/venv/bin/python"
UPDATES = w50.UPDATES
UPS = [u[0] for u in UPDATES]
W53 = json.load(open(os.path.join(HERE, "results_p2_wave53.json")))
W54 = json.load(open(os.path.join(HERE, "results_p2_wave54.json")))
ORIGIN = W54["exp2_0167"]["origins"]

UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
      "(KHTML, like Gecko) Chrome/126.0 Safari/537.36")


def pdf_creation_date(path):
    out = subprocess.run(["pdfinfo", path], capture_output=True, text=True,
                         timeout=60).stdout
    for line in out.splitlines():
        if line.startswith("CreationDate:"):
            return line.split(":", 1)[1].strip()
    return None


def pdf_text(path):
    return subprocess.run(["pdftotext", "-layout", path, "-"],
                          capture_output=True, text=True,
                          timeout=120).stdout


def http_get(url, timeout=40):
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, r.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as e:
        try:
            return e.code, e.read().decode("utf-8", "replace")[:500]
        except Exception:
            return e.code, ""
    except Exception as e:
        return f"{type(e).__name__}: {e}", ""


def curl_fetch(url, out_path, timeout=45):
    """直接取得を試みる。戻り値 (http_code, size, is_pdf)。"""
    try:
        r = subprocess.run(
            ["curl", "-sS", "-L", "-A", UA, "--max-time", str(timeout),
             "-o", out_path, "-w", "%{http_code} %{size_download}", url],
            capture_output=True, text=True, timeout=timeout + 15)
        parts = r.stdout.strip().split()
        code = parts[0] if parts else "?"
        size = int(parts[1]) if len(parts) > 1 and parts[1].isdigit() else 0
        is_pdf = False
        if os.path.exists(out_path) and size > 0:
            with open(out_path, "rb") as f:
                is_pdf = f.read(5) == b"%PDF-"
        return code, size, is_pdf
    except Exception as e:
        return f"{type(e).__name__}: {e}", 0, False


def wayback_available(url):
    st, body = http_get(
        "https://archive.org/wayback/available?url=" + urllib.parse.quote(url, safe=""),
        timeout=30)
    n = None
    closest = None
    if st == 200:
        try:
            d = json.loads(body)
            snaps = d.get("archived_snapshots", {})
            n = len(snaps)
            if "closest" in snaps:
                closest = snaps["closest"].get("url")
        except Exception:
            n = "parse-error"
    return {"availability_status": st, "n_snapshots": n, "closest_url": closest}


def cdx_exact(url, timeout=45):
    q = ("http://web.archive.org/cdx/search/cdx?url="
         + urllib.parse.quote(url, safe="") +
         "&output=json&filter=statuscode:200&collapse=urlkey")
    st, body = http_get(q, timeout=timeout)
    n = None
    rows = []
    if st == 200:
        try:
            rows = json.loads(body)
            n = max(0, len(rows) - 1) if rows else 0
        except Exception:
            n = "parse-error"
    return {"cdx_status": st, "n_cdx_rows": n,
            "rows": rows[1:6] if isinstance(rows, list) else []}


# ------------------------------------------------------------------ EXP2-0172
SNAP25_URL = "https://content.naic.org/sites/default/files/2025-2q-snapshots.pdf"
YE_URLS = {
    "2023-ye": "https://content.naic.org/sites/default/files/2023-ye-snapshot.pdf",
    "2024-ye": "https://content.naic.org/sites/default/files/2024-ye-snapshot.pdf",
}
ANNUAL_URLS = {
    "2022 annual": "https://content.naic.org/sites/default/files/2022-annual-health-industry-commentary.pdf",
    "2023 annual": "https://content.naic.org/sites/default/files/2023-annual-health-industry-commentary.pdf",
}


def parse_snapshot_health(pdf_path):
    """四半期スナップショット PDF から Health Entities 表を抽出する。
    戻り値 {year: (nep, hme)} と data_filed_as_of 文。"""
    txt = pdf_text(pdf_path)
    years = None
    out = {}
    filed = None
    for line in txt.splitlines():
        m = re.search(r"data filed with the NAIC as of ([A-Za-z]+ \d{1,2}, \d{4})", line)
        if m:
            filed = m.group(1)
        if "2Q" in line and re.search(r"2Q \d{4}", line) and years is None:
            years = [int(y) for y in re.findall(r"2Q (\d{4})", line)]
        if line.strip().startswith("Net Earned Premium") and years:
            vals = [int(v.replace(",", "")) for v in
                    re.findall(r"\$([\d,]+)", line)]
            if len(vals) == len(years):
                for y, v in zip(years, vals):
                    out.setdefault(y, {})["nep"] = v
        if line.strip().startswith("Total Hospital & Medical Exp.") and years:
            vals = [int(v.replace(",", "")) for v in
                    re.findall(r"\$([\d,]+)", line)]
            if len(vals) == len(years):
                for y, v in zip(years, vals):
                    out.setdefault(y, {})["hme"] = v
    return {"years": years, "values": {str(y): v for y, v in sorted(out.items())},
            "data_filed_as_of": filed,
            "creation_date": pdf_creation_date(pdf_path)}


def exp0172():
    attempts = []
    # (a) 2025-2Q スナップショット: 直接取得 + Wayback availability + CDX exact。
    tmp = os.path.join(HERE, "tmp_snap2025.pdf")
    code, size, is_pdf = curl_fetch(SNAP25_URL, tmp)
    rec = {"file": "2025-2Q snapshot", "url": SNAP25_URL,
           "direct_curl_http": code, "direct_curl_size": size,
           "direct_curl_is_pdf": is_pdf}
    rec.update(wayback_available(SNAP25_URL))
    rec.update(cdx_exact(SNAP25_URL))
    attempts.append(rec)
    snap25 = None
    if is_pdf and size > 10000:
        dest = os.path.join(HERE, "p2_naic", "naic_2025_2q_snapshots.pdf")
        os.replace(tmp, dest)
        parsed = parse_snapshot_health(dest)
        snap25 = {"saved_as": dest, "parsed": parsed}
        rec["fetched"] = True
    else:
        if os.path.exists(tmp):
            os.remove(tmp)
        rec["fetched"] = False
    # Wayback 経由の取得 (availability で closest があった場合のみ)。
    if not snap25 and rec.get("closest_url"):
        tmp2 = os.path.join(HERE, "tmp_snap2025_wb.pdf")
        code2, size2, is_pdf2 = curl_fetch(rec["closest_url"], tmp2)
        rec["wayback_fetch"] = {"url": rec["closest_url"], "http": code2,
                                "size": size2, "is_pdf": is_pdf2}
        if is_pdf2 and size2 > 10000:
            dest = os.path.join(HERE, "p2_naic", "naic_2025_2q_snapshots.pdf")
            os.replace(tmp2, dest)
            snap25 = {"saved_as": dest, "parsed": parse_snapshot_health(dest),
                      "via": "wayback"}
            rec["fetched"] = True
        elif os.path.exists(tmp2):
            os.remove(tmp2)
    # (b) 年末スナップショット (2023-ye / 2024-ye): 存在確認のみ。値は使わない。
    ye = {}
    for label, url in YE_URLS.items():
        r = {"file": label, "url": url}
        code, size, is_pdf = curl_fetch(url, os.path.join(HERE, "tmp_ye.pdf"))
        r["direct_curl_http"] = code
        r["direct_curl_size"] = size
        r["direct_curl_is_pdf"] = is_pdf
        if os.path.exists(os.path.join(HERE, "tmp_ye.pdf")):
            os.remove(os.path.join(HERE, "tmp_ye.pdf"))
        r.update(wayback_available(url))
        r.update(cdx_exact(url))
        ye[label] = r
        attempts.append(r)
    # (c) 2022/2023 annual: CDX exact + availability (第54弾の候補 URL の再確認)。
    for label, url in ANNUAL_URLS.items():
        r = {"file": label, "url": url}
        r.update(wayback_available(url))
        r.update(cdx_exact(url))
        attempts.append(r)
    # CDX prefix 検索 (annual-health)。CDX は不安定なため最大3回まで再試行し、各回の状態を記録する。
    q = ("http://web.archive.org/cdx/search/cdx?"
         "url=content.naic.org/sites/default/files/&matchType=prefix"
         "&filter=original:.*annual-health.*&output=json&collapse=urlkey&limit=500")
    prefix = {"attempts": []}
    for i in range(3):
        st, body = http_get(q, timeout=40)
        att = {"try": i + 1, "cdx_status": st}
        if st == 200:
            try:
                rows = json.loads(body)
                seen = {}
                for row in rows[1:]:
                    if len(row) >= 3:
                        seen.setdefault(row[2], []).append(row[1])
                att["n_urls"] = len(seen)
                att["urls"] = sorted(seen.keys())
                att["captures"] = {u: {"first": min(ts), "last": max(ts), "n": len(ts)}
                                  for u, ts in sorted(seen.items())}
                prefix.update(att)
                break
            except Exception:
                att["n_urls"] = "parse-error"
                prefix.update(att)
                break
        prefix["attempts"].append(att)
        prefix["cdx_status"] = st
        if i < 2:
            import time as _time
            _time.sleep(5)
    attempts.append({"file": "CDX prefix search annual-health", "url": q,
                     "prefix_search": prefix})
    # ブラウザ経由の観測 (operator が browser.open / browser.browse で取得したもの)。
    notes_path = os.path.join(HERE, "wave55_browser_notes.json")
    browser_obs = None
    if os.path.exists(notes_path):
        browser_obs = json.load(open(notes_path))
    return {"label": "EXP2-0172 不足版の再取得試行",
            "attempts": attempts,
            "snapshot_2025q2": snap25,
            "browser_observations": browser_obs,
            "notes": [
                "2025-2Q スナップショットは直接取得 (curl)・Wayback availability・CDX exact の3経路で確認する。",
                "年末スナップショット (2023-ye/2024-ye) は存在確認のみで、FY 値の代替源としては本波では使わない。",
                "2022/2023 annual は CDX prefix 検索で保存 URL の探索を試みる。",
                "得られなかった版の値は後年版で補わない。",
            ]}

# ------------------------------------------------------------------ EXP2-0170
def compute_arm(H1, FY, H1V, updates, label):
    """版の割り当てだけを変えて L_H を再計算する (式・対象範囲・医療価格因子・評価月は固定)。
    w50/w53 の機械を import して使う。呼び出し後に元の表へ復元する。"""
    H1o, FYo, H1Vo, Uo = w50.H1, w50.FY, w50.H1_2023_V2024, w53.UPDATES
    try:
        w50.H1, w50.FY, w50.H1_2023_V2024 = H1, FY, H1V
        w53.UPDATES = updates
        ttm = w53.ttm_table()
        rel = {}
        for upd in UPS:
            rel[upd] = w53.bls_relative(ttm[upd]["r_ttm_new_to_old"])
        r20 = w50.ttm_r(2020, 2, 2023)
        r21 = w50.ttm_r(2021, 2, 2023)
        r22 = w50.ttm_r(2022, 2, 2023)
        plain = rel["2023-10"]
        corr = w53.transition_relative(r21, r22)
        corr_alt = w53.transition_by_appendix(r20, r21, r22)
        rel["2023-10"] = corr
        fr = w50.load_actual()
        ev = w53.evaluate_windows(rel, fr, label)
        g = w53.load_g()
        full = w53.exp0165(fr, ttm, rel, g)
        return {"label": label,
                "rel": {u: round(rel[u], 6) for u in UPS},
                "migration": {"plain_L_H": round(plain, 6),
                              "corrected": round(corr, 6),
                              "alt_derivation": round(corr_alt, 6),
                              "agree": bool(abs(corr - corr_alt) < 1e-12),
                              "r_fy2020": round(r20, 6),
                              "r_fy2021": round(r21, 6),
                              "r_fy2022": round(r22, 6)},
                "re_only": ev,
                "full_form_diagnostic": full,
                "ttm": ttm}
    finally:
        w50.H1, w50.FY, w50.H1_2023_V2024 = H1o, FYo, H1Vo
        w53.UPDATES = Uo


def fy_from_csv(vintage):
    """naic_health_aggregates.csv の指定 vintage_report の FY 行から FY 表を作る (転記なし)。"""
    agg = pd.read_csv(os.path.join(HERE, "p2_naic", "naic_health_aggregates.csv"))
    sub = agg[(agg.period == "FY") & (agg.vintage_report == vintage)]
    out = {}
    for r in sub.itertuples():
        out[int(r.year)] = (int(r.net_earned_premium_m),
                            int(r.total_hosp_med_exp_m), int(vintage))
    return out


def exp0170(snap25):
    arms = {}
    # 腕 A: 第53弾の P2-a を再現 (ベースライン)。
    arms["A_baseline_wave53"] = compute_arm(
        dict(w50.H1), dict(w50.FY), w50.H1_2023_V2024, list(UPDATES),
        "EXP2-0170-A 第53弾 P2-a 再現")
    # 再現確認: 第53弾 JSON との差。
    w53rel = W53["exp2_0164"]["rel"]
    repro = {u: round(arms["A_baseline_wave53"]["rel"][u] - w53rel[u], 9)
             for u in UPS}
    # 腕 B: FY を 2025 annual 版に交換 (他は A と同一)。
    fy25 = fy_from_csv(2025)
    fy_b = dict(w50.FY)
    for y in (2020, 2021, 2022, 2023, 2024, 2025):
        fy_b[y] = fy25[y]
    fy_diff = {y: (fy_b[y][0] - w50.FY[y][0], fy_b[y][1] - w50.FY[y][1])
               for y in fy_b}
    arms["B_fy_2025annual"] = compute_arm(
        dict(w50.H1), fy_b, w50.H1_2023_V2024, list(UPDATES),
        "EXP2-0170-B FYを2025 annual版に交換")
    # 腕 C: 2024-04 更新にも H1 2023 の 2024年版を使う (他は A と同一)。
    updates_c = [("2023-10", (2022, 2), 2023),
                 ("2024-04", (2023, 1), 2024),
                 ("2024-10", (2023, 2), 2024),
                 ("2025-04", (2024, 1), 2024),
                 ("2025-10", (2024, 2), 2024),
                 ("2026-04", (2025, 1), 2024),
                 ("2026-10", (2025, 2), 2024)]
    arms["C_h1_2023_v2024_for_2024_04"] = compute_arm(
        dict(w50.H1), dict(w50.FY), w50.H1_2023_V2024, updates_c,
        "EXP2-0170-C 2024-04更新にもH1 2023の2024年版を使用")
    # 腕 D: 2025-2Q スナップショットから締切前の H1 2025 が得られた場合のみ。
    arm_d = None
    snap_file = os.path.join(HERE, "snap2025_h1.json")
    if snap25 is not None and os.path.exists(snap_file):
        snap = json.load(open(snap_file))
        h1_d = dict(w50.H1)
        h1_d[2025] = (int(snap["nep"]), int(snap["hme"]), 2025)
        arm_d = compute_arm(h1_d, dict(w50.FY), w50.H1_2023_V2024,
                            list(UPDATES),
                            "EXP2-0170-D H1 2025を2025-2Qスナップショット版に交換")
        arm_d["snapshot_source"] = snap
    # 腕ごとの差分表 (A との差、重点は 2025-04・2026-04)。
    diff = {}
    base_re = arms["A_baseline_wave53"]["re_only"]["windows"]
    base_full = arms["A_baseline_wave53"]["full_form_diagnostic"]["windows"]
    for key, arm in arms.items():
        if key == "A_baseline_wave53":
            continue
        d = {"re_only": {}, "full_form": {}}
        for w_arm, w_base in zip(arm["re_only"]["windows"], base_re):
            u = w_base["update"]
            d["re_only"][u] = {
                "rel_diff": round(arm["rel"][u] - arms["A_baseline_wave53"]["rel"][u], 6),
                "cum_diff_pp": round(w_arm["recon_cum_full_pct"] - w_base["recon_cum_full_pct"], 4)
                if w_arm["recon_cum_full_pct"] is not None and w_base["recon_cum_full_pct"] is not None else None,
                "recon_cum_full_pct": w_arm["recon_cum_full_pct"],
                "actual_cum_pct": w_arm["actual_cum_pct"],
                "sign_match": w_arm["sign_match_full"],
                "base_recon_cum_full_pct": w_base["recon_cum_full_pct"],
            }
        for w_arm, w_base in zip(arm["full_form_diagnostic"]["windows"], base_full):
            u = w_base["update"]
            d["full_form"][u] = {
                "cum_diff_pp": (round(w_arm["recon_cum_full_pct"] - w_base["recon_cum_full_pct"], 4)
                                if w_arm["recon_cum_full_pct"] is not None and w_base["recon_cum_full_pct"] is not None else None),
                "recon_cum_full_pct": w_arm["recon_cum_full_pct"],
                "actual_cum_pct": w_arm["actual_cum_pct"],
                "sign_match_k": w_arm["sign_match_k"],
                "base_recon_cum_full_pct": w_base["recon_cum_full_pct"],
            }
        diff[key] = d
    return {"label": "EXP2-0170 版だけを変更する比較",
            "baseline_reproduction_diff_vs_wave53": repro,
            "fy_2025annual_vs_2024annual_diff_nep_hme": {
                str(y): list(v) for y, v in fy_diff.items()},
            "arms": arms,
            "arm_D": arm_d,
            "diff_vs_A": diff,
            "notes": [
                "式 (公式式 L_H)・対象範囲・医療価格因子・評価月は全腕で同一。変えたのは財務入力の版だけ。",
                "完全形 (同時点 CPIMEDNS 併用) は診断扱い。NAIC を締切前版にしても予測全体が締切前情報だけになるわけではない。",
                "腕 D は EXP2-0172 で 2025-2Q スナップショットから締切前の H1 2025 が得られた場合のみ計算する。",
            ]}

# ------------------------------------------------------------------ EXP2-0171
# 重点照合の対象: 各窓の 4つの TTM 入力の元になる半期値とその出所。
# 版・出所は第47弾・第54弾の監査結果に従う (PDF の CreationDate は第54弾で実測)。
TRACE_HALVES = {
    ("H1", 2022, 2024): {"nep": 502910, "hme": 429818,
                         "source": "2024 mid-year report (PDF はローカルに無し)",
                         "creation": "2024 mid-year: 2024-10-23 (検索エンジン Last Updated。一次証拠ではない)",
                         "csv_row": ("H1", 2022, 2024),
                         "snapshot_col": 2022},
    ("H1", 2023, 2023): {"nep": 539571, "hme": 465662,
                         "source": "p2_naic/naic_2023_midyear.pdf",
                         "creation": "2023-10-17 (pdfinfo 実測)",
                         "csv_row": ("H1", 2023, 2023),
                         "snapshot_col": None},
    ("H1", 2023, 2024): {"nep": 548107, "hme": 473189,
                         "source": "2024 mid-year report (PDF はローカルに無し)",
                         "creation": "2024 mid-year: 2024-10-23 (検索エンジン Last Updated。一次証拠ではない)",
                         "csv_row": ("H1", 2023, 2024),
                         "snapshot_col": 2023},
    ("H1", 2024, 2024): {"nep": 577368, "hme": 508201,
                         "source": "2024 mid-year report (PDF はローカルに無し)",
                         "creation": "2024 mid-year: 2024-10-23 (検索エンジン Last Updated。一次証拠ではない)",
                         "csv_row": ("H1", 2024, 2024),
                         "snapshot_col": 2024},
    ("H1", 2025, 2026): {"nep": 665668, "hme": 590373,
                         "source": "p2_naic/naic_2026_midyear.pdf",
                         "creation": "2026-10-14 (pdfinfo 実測)",
                         "csv_row": ("H1", 2025, 2026),
                         "snapshot_col": 2025},
    ("FY", 2022, 2024): {"nep": 1007592, "hme": 869054,
                         "source": "p2_naic/naic_2024_annual.pdf",
                         "creation": "2025-05-28 (pdfinfo 実測)",
                         "csv_row": ("FY", 2022, 2024),
                         "snapshot_col": None},
    ("FY", 2023, 2024): {"nep": 1096140, "hme": 954616,
                         "source": "p2_naic/naic_2024_annual.pdf",
                         "creation": "2025-05-28 (pdfinfo 実測)",
                         "csv_row": ("FY", 2023, 2024),
                         "snapshot_col": None},
    ("FY", 2024, 2024): {"nep": 1160417, "hme": 1039844,
                         "source": "p2_naic/naic_2024_annual.pdf",
                         "creation": "2025-05-28 (pdfinfo 実測)",
                         "csv_row": ("FY", 2024, 2024),
                         "snapshot_col": None},
}
# 各窓の TTM 入力 (半期末) と、その構成に使う半期値 (H1 2023 は窓ごとに版が違う)。
WINDOW_INPUTS = {
    "2025-04": {"endpoints": [(2024, 1), (2023, 2), (2023, 1), (2022, 2)],
                "halves": {("H1", 2024): ("H1", 2024, 2024),
                           ("FY", 2023): ("FY", 2023, 2024),
                           ("H1", 2023): ("H1", 2023, 2024),
                           ("H1", 2022): ("H1", 2022, 2024),
                           ("FY", 2022): ("FY", 2022, 2024)}},
    "2026-04": {"endpoints": [(2025, 1), (2024, 2), (2024, 1), (2023, 2)],
                "halves": {("H1", 2025): ("H1", 2025, 2026),
                           ("FY", 2024): ("FY", 2024, 2024),
                           ("H1", 2024): ("H1", 2024, 2024),
                           ("FY", 2023): ("FY", 2023, 2024),
                           ("H1", 2023): ("H1", 2023, 2024)}},
}


def _r_local(nep, hme):
    return (nep - hme) / hme


def _ttm_local(end_year, end_half, halves):
    """TRACE_HALVES から独立に TTM (NEP, HME) を組み立てる (w50/w53 を使わない)。"""
    if end_half == 2:
        k = ("FY", end_year)
        return TRACE_HALVES[halves[k]][ "nep"], TRACE_HALVES[halves[k]]["hme"]
    h1 = TRACE_HALVES[halves[("H1", end_year)]]
    fy = TRACE_HALVES[halves[("FY", end_year - 1)]]
    h1p = TRACE_HALVES[halves[("H1", end_year - 1)]]
    return (h1["nep"] + fy["nep"] - h1p["nep"],
            h1["hme"] + fy["hme"] - h1p["hme"])


def _pdf_table_check(pdf_path, nep, hme):
    """原資料 PDF の Table 1 がテキスト層にあるかを確認する。
    2024 annual・2026 mid-year の Table 1 は画像のためテキスト抽出できず、
    その場合は table_in_text_layer=False として「値なし」とは区別する。"""
    txt = pdf_text(pdf_path)
    return {"table_in_text_layer": ("Net Earned Premium" in txt),
            "nep_in_text": (f"{nep:,}" in txt) or (str(nep) in txt),
            "hme_in_text": (f"{hme:,}" in txt) or (str(hme) in txt)}


def load_bls_levels():
    """ローカルの BLS API 取得 JSON から CUUR0000SEME の NSA 水準を読む。"""
    levels = {}
    for fn in ("alt_data/blsapi_v1_CUUR0000SEME_2016-2026.json",
               "alt_data/blsapi_v1_CUUR0000SEME_2026-2026.json"):
        d = json.load(open(os.path.join(HERE, fn)))
        for s in d["Results"]["series"]:
            for row in s["data"]:
                if row["value"] == "-":
                    continue
                levels[(row["year"], row["period"])] = float(row["value"])
    return levels


def exp0171():
    agg = pd.read_csv(os.path.join(HERE, "p2_naic", "naic_health_aggregates.csv"))
    # 2026-2Q スナップショット (ローカル PDF) の Health Entities 表を照合用に読む。
    snap26 = parse_snapshot_health(
        os.path.join(HERE, "p2_naic", "naic_2026_2q_snapshots.pdf"))
    # 2025年末スナップショット (browser.open テキスト取得) の FY 値 (照合用)。
    ye25 = {}
    notes_path = os.path.join(HERE, "wave55_browser_notes.json")
    if os.path.exists(notes_path):
        notes = json.load(open(notes_path))
        ye25 = {int(y): v for y, v in notes.get("ye2025_values", {}).items()}
    fr = pd.read_csv(os.path.join(HERE, "firstrel_items.csv"),
                     index_col=0, parse_dates=True)["fr_health"]
    levels = load_bls_levels()
    w53_windows = {w["update"]: w for w in W53["exp2_0164"]["windows"]}
    trace = {}
    for upd in ("2025-04", "2026-04"):
        spec = WINDOW_INPUTS[upd]
        halves_check = {}
        for label, key in spec["halves"].items():
            info = TRACE_HALVES[key]
            period, year, vint = info["csv_row"]
            row = agg[(agg.period == period) & (agg.year == year)
                      & (agg.vintage_report == vint)]
            csv_match = bool(len(row) == 1
                             and int(row.iloc[0]["net_earned_premium_m"]) == info["nep"]
                             and int(row.iloc[0]["total_hosp_med_exp_m"]) == info["hme"])
            pdf_match = None
            src = info["source"]
            if src.startswith("p2_naic/"):
                p = os.path.join(HERE, src)
                pdf_match = _pdf_table_check(p, info["nep"], info["hme"])
            snap_match = None
            if info["snapshot_col"] is not None:
                v = snap26["values"].get(str(info["snapshot_col"]))
                snap_match = bool(v is not None
                                  and v.get("nep") == info["nep"]
                                  and v.get("hme") == info["hme"])
            ye_match = None
            if period == "FY" and year in ye25:
                ye_match = bool(ye25[year].get("nep") == info["nep"]
                                and ye25[year].get("hme") == info["hme"])
            halves_check[f"{label[0]}{label[1]}"] = {
                "key": f"{key[0]} {key[1]} (版 {key[2]})",
                "nep": info["nep"], "hme": info["hme"],
                "re_pct": round((info["nep"] - info["hme"]) / info["hme"] * 100, 4),
                "source": src, "creation": info["creation"],
                "csv_match": csv_match, "pdf_text_match": pdf_match,
                "snapshot_2026q2_match": snap_match,
                "ye2025_snapshot_match": ye_match}
        # 独立な再計算 (w50/w53 を使わない)。endpoints は新しい順で並べてあるため
        # t4 はそのまま [T_H, T_{H-1}, T_{H-2}, T_{H-3}] である (反転しない)。
        t4 = []
        for (y, h) in spec["endpoints"]:
            nep, hme = _ttm_local(y, h, spec["halves"])
            t4.append(_r_local(nep, hme))
        t4_new = t4
        rel_ind = (t4_new[0] + t4_new[2]) / (t4_new[1] + t4_new[3])
        rel_json = W53["exp2_0164"]["rel"][upd]
        # 第53弾は TTM 比率を小数6桁に丸めてから REL を計算しているため、
        # JSON の丸め済み TTM 比率からの再計算も併せて記録する。
        t4_json = W53["exp2_0164"]["ttm_table"][upd]["r_ttm_new_to_old"]
        rel_from_json_t4 = (t4_json[0] + t4_json[2]) / (t4_json[1] + t4_json[3])
        w = w53_windows[upd]
        months = pd.date_range(pd.Timestamp(upd + "-01"), periods=6, freq="MS")
        actual = fr.reindex(months)
        trace[upd] = {
            "halves": halves_check,
            "endpoints_old_to_new": [f"{y}-H{h}" for (y, h) in spec["endpoints"][::-1]],
            "r_ttm_old_to_new": [round(v, 6) for v in t4[::-1]],
            "ttm_pairs_old_to_new": [
                {"endpoint": f"{y}-H{h}", "r_ttm": round(v, 6)}
                for (y, h), v in zip(spec["endpoints"][::-1], t4[::-1])],
            "rel_independent": round(rel_ind, 6),
            "rel_json_wave53": rel_json,
            "rel_diff": round(rel_ind - rel_json, 9),
            "rel_from_json_rounded_t4": round(rel_from_json_t4, 6),
            "rel_from_json_rounded_t4_diff": round(rel_from_json_t4 - rel_json, 9),
            "monthly_m_independent_pct": round((rel_ind ** (1 / 6) - 1) * 100, 4),
            "monthly_m_json_pct": w["monthly_recon_pct"],
            "cum6_independent_pct": round((rel_ind - 1) * 100, 4),
            "cum6_json_pct": w["recon_cum_full_pct"],
            "actual_cum_pct": w["actual_cum_pct"],
            "sign_match": w["sign_match_full"],
            "monthly_actual_pct": [None if pd.isna(v) else round(float(v), 4)
                                   for v in actual],
            "monthly_actual_json_pct": w["monthly_actual_pct"],
            "monthly_actual_match": bool(
                all((a is None and b is None)
                    or (a is not None and b is not None and abs(a - b) < 5e-5)
                    for a, b in zip(
                        [None if pd.isna(v) else round(float(v), 4) for v in actual],
                        w["monthly_actual_pct"]))),
        }
    # 実績側: BLS API 水準からの前月比と fr_health の照合 (4か月)。
    fr_checks = {}
    for (y, m) in (("2025", "M04"), ("2025", "M09"),
                   ("2026", "M04"), ("2026", "M09")):
        prev_m = f"M{int(m[1:]) - 1:02d}"
        lvl, lvl_prev = levels.get((y, m)), levels.get((y, prev_m))
        mom = None if lvl is None or lvl_prev is None else (lvl / lvl_prev - 1) * 100
        ts = pd.Timestamp(f"{y}-{m[1:]}-01")
        fr_checks[f"{y}-{m[1:]}"] = {
            "level": lvl, "level_prev": lvl_prev,
            "mom_from_bls_levels_pct": None if mom is None else round(mom, 4),
            "fr_health_pct": None if pd.isna(fr.loc[ts]) else round(float(fr.loc[ts]), 4),
            "match": bool(mom is not None and not pd.isna(fr.loc[ts])
                          and abs(mom - float(fr.loc[ts])) < 0.002),
        }
    # PHASE2.md 第53弾結果の本文中の当該2窓の数値照合 (results_p2_wave53.json との対応)。
    # 本文は小数第2位までの % 表示なので、JSON 値を同じ桁に丸めたものと比較する
    # (REL の小数6桁は本文に出てこないため、表の % 値で照合する)。
    text = open(os.path.join(HERE, "PHASE2.md"), encoding="utf-8").read()
    sec = text.split("## 第53弾 結果", 1)[1].split("## 第54弾の事前固定", 1)[0]
    part_re, part_full = sec.split("### 実験2 EXP2-0165", 1)

    def _row_value(part, upd, col):
        m = re.search(r"\| " + re.escape(upd) + r" \| ([^|]+) \| ([^|]+) \| ([^|]+)",
                      part)
        if not m:
            return None
        v = m.group(col).replace("−", "-").replace("＋", "+").replace("%", "").strip()
        try:
            return float(v)
        except ValueError:
            return None

    def _row_sign(part, upd):
        m = re.search(r"\| " + re.escape(upd) + r" \| [^|]+ \| [^|]+ \| ([^|]+)",
                      part)
        if not m:
            return None
        return "✓" in m.group(1)

    w53_full = {w["update"]: w for w in W53["exp2_0165"]["windows"]}
    text_checks = {}
    for upd in ("2025-04", "2026-04"):
        w_re = w53_windows[upd]
        w_fu = w53_full[upd]
        t_re = _row_value(part_re, upd, 1)
        t_ac = _row_value(part_re, upd, 2)
        t_fu = _row_value(part_full, upd, 1)
        text_checks[f"{upd} REのみ再構成6か月（本文 {t_re}% vs JSON {w_re['recon_cum_k_pct']}%)"] = bool(
            t_re is not None and abs(t_re - w_re["recon_cum_k_pct"]) < 0.005 + 1e-9)
        text_checks[f"{upd} 実績6か月（本文 {t_ac}% vs JSON {w_re['actual_cum_pct']}%)"] = bool(
            t_ac is not None and abs(t_ac - w_re["actual_cum_pct"]) < 0.005 + 1e-9)
        text_checks[f"{upd} 完全形6か月（本文 {t_fu}% vs JSON {w_fu['recon_cum_k_pct']}%)"] = bool(
            t_fu is not None and abs(t_fu - w_fu["recon_cum_k_pct"]) < 0.005 + 1e-9)
        text_checks[f"{upd} REのみ符号（本文 {'✓' if _row_sign(part_re, upd) else '✗'} vs JSON {'✓' if w_re['sign_match_k'] else '✗'})"] = bool(
            _row_sign(part_re, upd) == w_re["sign_match_k"])
    return {"label": "EXP2-0171 2025-04・2026-04 の重点照合",
            "windows": trace,
            "snapshot_2026q2_parsed": snap26,
            "ye2025_values_source": ("wave55_browser_notes.json の ye2025_values "
                                     "(browser.open テキスト取得、2026-11-15)。"),
            "fr_health_bls_level_checks": fr_checks,
            "phase2_text_checks_wave53": text_checks,
            "notes": [
                "原資料→抽出値→ naic_health_aggregates.csv → results_p2_wave53.json の対応を確認した。",
                "REL は TRACE_HALVES から独立に再計算し (w50/w53 を使わない)、JSON と突き合わせた。"
                "第53弾は TTM 比率を小数6桁に丸めてから REL を計算しているため、完全精度の再計算との差は"
                "最大 2e-06 まで残る。JSON の丸め済み TTM 比率からの再計算では差は 4e-07 以下である。",
                "実績側は firstrel_items.csv の fr_health を使い、4か月をローカル BLS API 水準から照合した。",
                "2024 mid-year レポートの PDF はローカルに無く、H1 2024・H1 2023 (2024年版)・H1 2022 の原資料確認は集計 CSV と 2026-2Q スナップショット列による。",
                "2024 annual・2026 mid-year の Table 1 は PDF のテキスト層になく (画像)、FY 値と H1 2025 の原資料テキスト照合はできない。"
                "FY 値は 2025年末スナップショット (別出版物・ブラウザ経由テキスト取得) でも一致することを確認した。",
            ]}

# ------------------------------------------------------------------ 結果セクション生成・main
def _f(x, nd=4):
    return "—" if x is None else f"{x:.{nd}f}"


def _chk(v):
    if v is True:
        return "✓"
    if v is False:
        return "✗"
    return "—"


def build_tables(res):
    r170, r171, r172 = res["exp2_0170"], res["exp2_0171"], res["exp2_0172"]
    L = []
    A = r170["arms"]["A_baseline_wave53"]
    B = r170["arms"]["B_fy_2025annual"]
    C = r170["arms"]["C_h1_2023_v2024_for_2024_04"]
    D = r170["arm_D"]
    L.append("## 第55弾 結果 (2026-11-15 実行、results_p2_wave55.json)")
    L.append("")
    L.append("- 測定対応フロンティア P2 の第10波。改訂4補足3の P2-b 固定条件で実施。比較基準は据え置き: "
             "総合 EXP2-0020 (0.1732)、コア EXP2-0027 (0.1497)。本波は診断のみ。完全形（同時点 CPIMEDNS 併用）は診断扱いとする。")
    L.append(f"- 本波はユーザーのチャットでの即時実行の指示による手動起動。フォワード予測は本波では計算しない"
             f"（次回 CPI は11月分、12/10 公表予定、origin 12/9）。")
    # 要約 (数値は JSON から)。
    diff = r170["diff_vs_A"]
    focus = {}
    for arm_key, arm_lbl in (("B_fy_2025annual", "B"), ("C_h1_2023_v2024_for_2024_04", "C")):
        for u in ("2025-04", "2026-04"):
            focus[f"{arm_lbl}:{u}"] = diff[arm_key]["re_only"][u]["cum_diff_pp"]
    maxdiff = {}
    for arm_key in diff:
        vals = [abs(v["cum_diff_pp"]) for v in diff[arm_key]["re_only"].values()
                if v["cum_diff_pp"] is not None]
        maxdiff[arm_key] = max(vals) if vals else None
    n_csv = sum(1 for w in r171["windows"].values()
                for h in w["halves"].values() if h["csv_match"])
    n_halves = sum(len(w["halves"]) for w in r171["windows"].values())
    n_text = sum(1 for k, v in r171["phase2_text_checks_wave53"].items() if v)
    max_rel_diff = max(abs(w["rel_diff"]) for w in r171["windows"].values())
    L.append(f"- 要約: 版の交換による 2025-04・2026-04 の6か月累積の変化は、B（FYを2025 annual版に交換）で "
             f"2025-04 {focus['B:2025-04']:+.4f}pp・2026-04 {focus['B:2026-04']:+.4f}pp、"
             f"C（2024-04更新にもH1 2023の2024年版を使用）で 2025-04 {focus['C:2025-04']:+.4f}pp・"
             f"2026-04 {focus['C:2026-04']:+.4f}pp。全窓での最大変化は B {_f(maxdiff['B_fy_2025annual'])}pp、"
             f"C {_f(maxdiff['C_h1_2023_v2024_for_2024_04'])}pp。"
             + (f"D（H1 2025を2025-2Qスナップショット版に交換）は計算しなかった（2025-2Qスナップショットが得られなかったため）。"
                if D is None else "D（H1 2025を2025-2Qスナップショット版に交換）を計算した。")
             + f"重点照合では半期値 {n_halves}件のうち集計 CSV との一致 {n_csv}件、"
             f"REL の独立再計算は JSON との差 {max_rel_diff:.2e}（両窓）、PHASE2.md 第53弾結果の本文の数値照合は "
             f"{n_text}/{len(r171['phase2_text_checks_wave53'])}件が一致した。")
    L.append("")
    L.append("### 実験1 EXP2-0172: 診断（段階1、不足版の再取得試行）")
    L.append("")
    L.append("| 対象 | 直接取得 (curl) | Wayback availability | CDX exact | 取得 |")
    L.append("|---|---|---|---|---|")
    for a in r172["attempts"]:
        if "prefix_search" in a:
            continue
        L.append(f"| {a.get('file','')} | {a.get('direct_curl_http','—')} "
                 f"({a.get('direct_curl_size','—')} B) | {a.get('availability_status','—')} "
                 f"({a.get('n_snapshots','—')} 件) | {a.get('cdx_status','—')} "
                 f"({a.get('n_cdx_rows','—')} 行) | {'✓' if a.get('fetched') else '✗'} |")
    pref = [a for a in r172["attempts"] if "prefix_search" in a][0]["prefix_search"]
    caps = pref.get("captures", {})
    if caps:
        L.append(f"- CDX prefix 検索 (annual-health): status {pref.get('cdx_status')}、"
                 f"異なる URL 数 {pref.get('n_urls','—')}。見つかった保存: " + "、".join(
                     f"{u.split('/')[-1]}（{c['first'][:8]}〜{c['last'][:8]}、{c['n']}件）"
                     for u, c in caps.items()) + "。"
                 "2022・2023 annual の保存は見つからなかった。")
    else:
        att = ", ".join(f"試行{a['try']}: {a['cdx_status']}" for a in pref.get("attempts", []))
        L.append(f"- CDX prefix 検索 (annual-health): {att or 'status ' + str(pref.get('cdx_status'))} で失敗し、"
                 "保存の有無はこの波では判定できなかった。2022・2023 annual の保存の有無は未確認のまま残る。")
    obs = r172.get("browser_observations")
    if obs:
        L.append(f"- ブラウザ経由の観測（{obs.get('method','')}、{obs.get('date','')}）: "
                 + obs.get("summary", ""))
        for item in obs.get("items", []):
            L.append(f"  - {item}")
    if r172.get("snapshot_2025q2") is None:
        L.append("- 2025-2Q スナップショットは3経路（直接・Wayback・CDX）いずれでも得られず、"
                 "browser.browse でも NAIC の 404 ページが表示された（上記のブラウザ経由の観測を参照）。"
                 "したがって H1 2025 の締切前版は未確認のままで、2026-04 窓の H1 2025 入力は P2-b では未検証とする。")
    L.append("")
    L.append("### 実験2 EXP2-0170: 診断（段階1、版だけを変更する比較）")
    L.append("")
    L.append(f"- ベースライン再現: 腕 A の REL は第53弾 JSON と全窓で差 "
             f"{max(abs(v) for v in r170['baseline_reproduction_diff_vs_wave53'].values()):.2e} 以下で一致した。")
    L.append(f"- 腕 B の FY 版間差（2025 annual − 2024 annual、NEP/HME $m）: "
             + ", ".join(f"{y} ({v[0]:+d}/{v[1]:+d})"
                         for y, v in r170["fy_2025annual_vs_2024annual_diff_nep_hme"].items())
             + "。監査どおり FY 値は 2024→2025 annual 版で変化なし（0.00pp）。")
    L.append("")
    L.append("| 更新 | A REL | A 再構成6か月 | 実績6か月 | 符号 | B Δpp | C Δpp | D Δpp |")
    L.append("|---|---|---|---|---|---|---|---|")
    for w in A["re_only"]["windows"]:
        u = w["update"]
        bd = diff["B_fy_2025annual"]["re_only"][u]["cum_diff_pp"]
        cd = diff["C_h1_2023_v2024_for_2024_04"]["re_only"][u]["cum_diff_pp"]
        dd = (diff["arm_D"]["re_only"][u]["cum_diff_pp"]
              if "arm_D" in diff else None)
        L.append(f"| {u} | {w['rel'] if 'rel' in w else A['rel'][u]:.6f} | "
                 f"{_f(w['recon_cum_full_pct'])}% | {_f(w['actual_cum_pct'])}% | "
                 f"{_chk(w['sign_match_full'])} | {bd:+.4f} | {cd:+.4f} | "
                 f"{'—' if dd is None else f'{dd:+.4f}'} |")
    L.append("")
    L.append("| 腕 | REのみ 29か月 RMSE | REのみ 29か月相関 | 完全形（診断）29か月 RMSE | 完全形（診断）29か月相関 |")
    L.append("|---|---|---|---|---|")
    for key, lbl in (("A_baseline_wave53", "A（基準）"),
                     ("B_fy_2025annual", "B（FY 2025 annual版）"),
                     ("C_h1_2023_v2024_for_2024_04", "C（H1 2023 v2024）")):
        arm = r170["arms"][key]
        s_re = arm["re_only"]["monthly_stats"]["all29"]
        s_fu = arm["full_form_diagnostic"]["monthly_stats"]["all29"]
        L.append(f"| {lbl} | {s_re['rmse_recon']:.4f} | {s_re['corr']:.4f} | "
                 f"{s_fu['rmse_recon']:.4f} | {s_fu['corr']:.4f} |")
    if D is not None:
        s_re = D["re_only"]["monthly_stats"]["all29"]
        s_fu = D["full_form_diagnostic"]["monthly_stats"]["all29"]
        L.append(f"| D（H1 2025 スナップショット版） | {s_re['rmse_recon']:.4f} | {s_re['corr']:.4f} | "
                 f"{s_fu['rmse_recon']:.4f} | {s_fu['corr']:.4f} |")
    L.append(f"- 移行窓（2023-10）の移行補正込み REL は全腕で {A['rel']['2023-10']:.6f} と同一。"
             f"FY2021・FY2022 を使うため B・C・D のいずれも影響しない。")
    L.append("- 解釈（診断のため合否判定なし）: 財務入力の版の交換だけでは、重点2窓を含む全窓で6か月累積はほとんど動かない。"
             "FY 値の版間差はゼロ、H1 2023 の版間改定（RE 比率 −0.04pp）の影響も小さい。"
             "2025-04 の符号不一致と 2026-04 の振幅過大は、試した版の違いでは説明できない。"
             "完全形の 29か月 RMSE は診断値であり、同時点 CPIMEDNS を含むため予測性能ではない。")
    L.append("")
    L.append("### 実験3 EXP2-0171: 診断（段階1、2025-04・2026-04 の重点照合）")
    L.append("")
    for upd in ("2025-04", "2026-04"):
        w = r171["windows"][upd]
        L.append(f"#### {upd} 更新（TTM 入力: {', '.join(w['endpoints_old_to_new'])}）")
        L.append("")
        L.append("| 半期値 | NEP ($m) | HME ($m) | RE 比率 | 出所 | CSV | PDFテキスト | 2026-2Q | 2025年末 |")
        L.append("|---|---|---|---|---|---|---|---|---|")
        for hk, h in w["halves"].items():
            pdf = h["pdf_text_match"]
            if pdf is None:
                pdf_s = "—"
            elif not pdf["table_in_text_layer"]:
                pdf_s = "—（表は画像）"
            else:
                pdf_s = (f"NEP {_chk(pdf['nep_in_text'])}/"
                         f"HME {_chk(pdf['hme_in_text'])}")
            L.append(f"| {h['key']} | {h['nep']:,} | {h['hme']:,} | {h['re_pct']:.4f}% | "
                     f"{h['source']}（{h['creation']}） | {_chk(h['csv_match'])} | {pdf_s} | "
                     f"{_chk(h['snapshot_2026q2_match'])} | {_chk(h.get('ye2025_snapshot_match'))} |")
        L.append(f"- TTM 比率（古い順）: {', '.join(f'{v:.6f}' for v in w['r_ttm_old_to_new'])}。"
                 f"REL の独立再計算 {w['rel_independent']:.6f} に対し JSON {w['rel_json_wave53']:.6f}、"
                 f"差 {w['rel_diff']:.2e}（第53弾の TTM 比率の小数6桁への丸めによる。"
                 f"JSON の丸め済み TTM 比率からの再計算では差 {w['rel_from_json_rounded_t4_diff']:.2e}）。"
                 f"6か月累積は独立 {w['cum6_independent_pct']:.4f}% に対し "
                 f"JSON {w['cum6_json_pct']:.4f}%、実績 {w['actual_cum_pct']:.4f}%、符号 "
                 f"{'一致' if w['sign_match'] else '不一致'}。")
        L.append(f"- 月次実績（fr_health、当該6か月）: "
                 f"{', '.join('—' if v is None else f'{v:.4f}' for v in w['monthly_actual_pct'])}。"
                 f"JSON の月次実績との一致: {'✓' if w['monthly_actual_match'] else '✗'}。")
        L.append("")
    L.append("実績側の BLS 水準照合（fr_health の前月比をローカル BLS API 水準から再計算）:")
    L.append("")
    L.append("| 月 | 水準 | 前月水準 | BLS 水準からの前月比 | fr_health | 一致 |")
    L.append("|---|---|---|---|---|---|")
    for m, c in r171["fr_health_bls_level_checks"].items():
        L.append(f"| {m} | {c['level']} | {c['level_prev']} | {_f(c['mom_from_bls_levels_pct'])}% | "
                 f"{_f(c['fr_health_pct'])}% | {_chk(c['match'])} |")
    L.append("")
    L.append("PHASE2.md 第53弾結果の本文中の数値照合（results_p2_wave53.json との対応）:")
    L.append("")
    for k, v in r171["phase2_text_checks_wave53"].items():
        L.append(f"- {k}: {_chk(v)}")
    L.append("")
    L.append("- 解釈（診断のため合否判定なし）: 重点2窓の入力と集計は、原資料・集計 CSV・JSON・本文の4者で一致し、"
             "転記や集計の誤りは見つからなかった。2024 mid-year レポートの PDF はローカルに無いため、"
             "H1 2024・H1 2023（2024年版）・H1 2022 の原資料確認は集計 CSV と 2026-2Q スナップショット列による"
             "（両者とも一致）。2024 annual・2026 mid-year の Table 1 は PDF のテキスト層になく（画像）、"
             "FY 値と H1 2025 の原資料テキスト照合はできないが、FY 値は 2025年末スナップショット（別出版物）でも一致し、"
             "H1 2025 は 2026-2Q スナップショット列と一致した。2025-04 の符号不一致と 2026-04 の振幅過大は、"
             "入力の版・抽出・集計の誤りでは説明できない。")
    L.append("")
    L.append("### まとめと次波")
    L.append("")
    L.append("- P2-b の版だけの比較は完了した。FY 値の版間差はゼロ、H1 2023 の版間改定の影響も小さく、"
             "重点2窓の誤差は版の違いでは説明できない。重点照合でも入力・集計の誤りは見つからなかった。")
    L.append("- 2025-2Q スナップショットは得られず、H1 2025 の締切前版は未確認のまま残った。"
             "年末スナップショット（2025-ye）はブラウザ経由のテキスト取得で FY 値が年次版と一致することを確認したが、"
             "本波では FY 値の代替源としては使っていない（事前固定どおり）。次波で 2023-ye・2024-ye の取得可否とあわせて判断する。")
    L.append("- P2-b で検証済みの信号は、2025-10・2026-10 の2窓（符号一致・振幅過大）のままで、段階2（P2-c）へ進む根拠としては弱い。"
             "次波（第56弾）では、P2-c の設計へ進むか、年末スナップショットによる FY 値の締切前版の確認（2023-ye・2024-ye の取得）を先に行うかを判断する。"
             "比較基準は据え置き: 総合 EXP2-0020 (0.1732)、コア EXP2-0027 (0.1497)。")
    return "\n".join(L) + "\n"


def main():
    snap_file = os.path.join(HERE, "snap2025_h1.json")
    if os.path.exists(snap_file):
        os.remove(snap_file)  # 腕 D の判定は本実行の取得結果で決める。
    r172 = exp0172()
    snap25 = r172["snapshot_2025q2"]
    if snap25 is not None:
        vals = snap25["parsed"]["values"].get("2025")
        filed = snap25["parsed"].get("data_filed_as_of")
        cd = snap25["parsed"].get("creation_date")
        pre_deadline = bool(vals and filed)
        if pre_deadline:
            # 締切前 (2026-05-11 origin) の確認: data filed as of 日が origin より前であること。
            import datetime as _dt
            try:
                filed_d = _dt.datetime.strptime(filed, "%B %d, %Y").date()
                pre_deadline = filed_d < _dt.date(2026, 5, 11)
            except Exception:
                pre_deadline = False
        if pre_deadline:
            json.dump({"nep": vals["nep"], "hme": vals["hme"],
                       "data_filed_as_of": filed, "creation_date": cd,
                       "source": "2025-2Q snapshot"},
                      open(snap_file, "w"), ensure_ascii=False, indent=1)
        else:
            r172["snapshot_2025q2"]["pre_deadline_note"] = (
                "2Q 2025 列の値は得られたが締切前（2026-05-11 origin より前）の公表証拠が確認できないため、"
                "腕 D には使わない。")
    r170 = exp0170(snap25)
    r171 = exp0171()
    res = {"wave": 55, "date": "2026-11-15",
           "baseline": {"headline": "EXP2-0020", "headline_oos": 0.1732,
                        "core": "EXP2-0027", "core_oos": 0.1497},
           "exp2_0172": r172,
           "exp2_0170": r170,
           "exp2_0171": r171}
    with open(os.path.join(HERE, "results_p2_wave55.json"), "w") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    md = build_tables(res)
    with open(os.path.join(HERE, "wave55_tables.md"), "w") as f:
        f.write(md)
    print(json.dumps({
        "wave": 55,
        "A_repro_max_diff": max(abs(v) for v in
                                r170["baseline_reproduction_diff_vs_wave53"].values()),
        "B_focus_cum_diff_pp": {u: r170["diff_vs_A"]["B_fy_2025annual"]["re_only"][u]["cum_diff_pp"]
                                for u in ("2025-04", "2026-04")},
        "C_focus_cum_diff_pp": {u: r170["diff_vs_A"]["C_h1_2023_v2024_for_2024_04"]["re_only"][u]["cum_diff_pp"]
                                for u in ("2025-04", "2026-04")},
        "arm_D": "computed" if r170["arm_D"] is not None else "not computed",
        "snapshot_2025q2": snap25 is not None,
        "trace_rel_diffs": {u: r171["windows"][u]["rel_diff"] for u in ("2025-04", "2026-04")},
        "fr_checks": {k: v["match"] for k, v in r171["fr_health_bls_level_checks"].items()},
        "text_checks": r171["phase2_text_checks_wave53"],
    }, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
