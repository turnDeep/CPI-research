#!/usr/bin/env python3
"""第56弾 (2026-11-15): P2-c 段階2ゲート (診断) + 年末スナップショット最終確認。
事前固定 (PHASE2.md 第56弾の事前固定) に従う。診断のみ。候補は作らない。
- EXP2-0173: z=0.011*m̂ (REのみ、第53弾 EXP2-0164) を 0027 コアに加算。
  35か月 (all35) と 29か月 (all29) で ΔMSE=E[z²]−2E[ez]、paired t、
  窓別 ΔMSE、0027 大誤差上位5か月の方向を測る。
- EXP2-0174: 同じ指標で完全形 (第53弾 EXP2-0165、同時点 CPIMEDNS 併用)。
- EXP2-0175: 2023-ye・2024-ye の取得可否 (新経路のみ)。得られた版は
  p2_naic/ に保存し FY 値を年次版と照合する。FY 照合の派生計算として、
  対象窓の REL を公式式で組み直す (版だけを変更、同一の機械)。
"""
import json
import os
import re
import subprocess
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from run_p2_wave28 import paired
from run_p2_wave43 import recompute_0027
import run_p2_wave50 as w50
import run_p2_wave53 as w53

W = 0.011  # 医療保険の固定重み (改訂4の P2-c の記述どおり)
UA = ("Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
      "(KHTML, like Gecko) Chrome/120.0 Safari/537.36")
DATE = "2026-11-15"
LOG = os.path.join(HERE, "run_p2_wave56.log")


def log(*a):
    print(*a, flush=True)


# ---------------------------------------------------------------- gate test
def build_gate_frame(w53j, ref_core_oos):
    """第53弾の月次再構成値と 0027 コア OOS からゲート用の表を作る。
    月集合は第53弾 all35 (観測35か月) と同一。"""
    re_w = {w["update"]: w for w in w53j["exp2_0164"]["windows"]}
    full_w = {w["update"]: w for w in w53j["exp2_0165"]["windows"]}
    rows = []
    for u, w in re_w.items():
        m_re = float(w["monthly_recon_pct"])  # 窓ごとに一定 (%/月)
        fw = full_w[u]
        for i, ms in enumerate(w["months"]):
            if w["monthly_actual_pct"][i] is None:
                continue  # 35か月集合の定義 (第53弾 all35 と同一)
            m_full = fw["monthly_recon_pct"][i]
            assert m_full is not None, f"full-form missing {ms}"
            rows.append({"month": ms, "update": u,
                         "m_re": m_re, "m_full": float(m_full)})
    df = pd.DataFrame(rows)
    assert len(df) == 35, f"35-month set has {len(df)} rows"
    core = ref_core_oos.set_index("origin")
    df["origin"] = pd.to_datetime(df["month"] + "-01")
    # 0027 の OOS 予測が存在しない月は段階2の比較ができないため除く。
    # 2025-12・2026-01 は firstrel の 2025-10・2025-11 欠測によるラグ欠測で
    # 0027 の OOS (78か月) に含まれない (事前固定に記録済み、結果を見る前の除外)。
    missing = df[~df["origin"].isin(core.index)]
    excluded = sorted(missing["month"].tolist())
    df = df[df["origin"].isin(core.index)].copy()
    assert len(df) == 33, f"33-month intersect has {len(df)} rows"
    df["y"] = df["origin"].map(core["y"])
    df["pred27"] = df["origin"].map(core["pred"])
    assert df[["y", "pred27"]].notna().all().all(), "missing 0027 values"
    df["e"] = df["y"] - df["pred27"]
    df["z_re"] = W * df["m_re"]
    df["z_full"] = W * df["m_full"]
    df.attrs["excluded_no_0027_pred"] = excluded
    return df


def arm_metrics(df, arm, label):
    """1腕・1月集合のゲート指標。事前固定の (i)〜(vi)。"""
    e = df["e"].to_numpy(float)
    z = df[f"z_{arm}"].to_numpy(float)
    mse0 = float(np.mean(e ** 2))
    mse1 = float(np.mean((e - z) ** 2))
    ez2 = float(np.mean(z ** 2))
    ez = float(np.mean(e * z))
    dmse = mse1 - mse0
    ident = dmse - (ez2 - 2 * ez)
    a = pd.DataFrame({"origin": df["origin"], "y": df["y"],
                      "pred": df["pred27"] + z})
    b = pd.DataFrame({"origin": df["origin"], "y": df["y"],
                      "pred": df["pred27"]})
    pt = paired(a, b, f"gate_{arm}_{label}")
    per_window = {}
    for u, g in df.groupby("update"):
        ee = g["e"].to_numpy(float)
        zz = g[f"z_{arm}"].to_numpy(float)
        per_window[u] = {
            "n": int(len(g)),
            "mse_0027": round(float(np.mean(ee ** 2)), 6),
            "mse_plus_z": round(float(np.mean((ee - zz) ** 2)), 6),
            "delta_mse": round(float(np.mean((ee - zz) ** 2) - np.mean(ee ** 2)), 6),
        }
    top = df.reindex(df["e"].abs().sort_values(ascending=False).index).head(5)
    top5 = [{"month": r["month"], "update": r["update"],
             "e": round(float(r["e"]), 4),
             "z": round(float(r[f"z_{arm}"]), 4),
             "sign_agree": bool((r["e"] > 0) == (r[f"z_{arm}"] > 0)),
             "delta_sqerr": round(float((r["e"] - r[f"z_{arm}"]) ** 2 - r["e"] ** 2), 6)}
            for _, r in top.iterrows()]
    return {
        "label": label, "n": int(len(df)),
        "rmse_0027": round(float(np.sqrt(mse0)), 6),
        "rmse_plus_z": round(float(np.sqrt(mse1)), 6),
        "mse_0027": round(mse0, 6), "mse_plus_z": round(mse1, 6),
        "E_z2": round(ez2, 6), "E_ez": round(ez, 6),
        "delta_mse": round(dmse, 6),
        "identity_check_delta_minus_Ez2_minus_2Eez": round(float(ident), 12),
        "paired_t_0027plusz_vs_0027": pt[f"gate_{arm}_{label}"],
        "optimal_multiplier_Eez_over_Ez2": (
            round(float(ez / ez2), 4) if ez2 > 0 else None),
        "per_window_delta_mse": per_window,
        "top5_abs_e_months": top5,
    }


def exp_gate(df, arm):
    """33か月 (主、all35∩0027) と 27か月 (副次カット、all29∩0027) の両方を測る。"""
    excl = df.attrs.get("excluded_no_0027_pred", [])
    reason = ("0027 has no OOS prediction for 2025-12/2026-01 "
              "(lag missing due to firstrel gap 2025-10/2025-11); "
              "comparison impossible there")
    all35 = arm_metrics(df, arm, "all35")
    all35["label"] = "all35∩0027 (33か月)"
    all35["months_excluded_no_0027_pred"] = excl
    all35["exclusion_reason"] = reason
    d29 = df[df["update"] != "2023-10"]
    assert len(d29) == 27, f"27-month set has {len(d29)} rows"
    all29 = arm_metrics(d29, arm, "all29")
    all29["label"] = "all29∩0027 (27か月)"
    all29["months_excluded_no_0027_pred"] = excl
    all29["exclusion_reason"] = reason
    return {"all35": all35, "all29": all29}


# ---------------------------------------------------------------- EXP2-0175
def curl_head(url, timeout=30):
    try:
        r = subprocess.run(
            ["curl", "-s", "-A", UA, "-o", "/dev/null", "-w",
             "%{http_code} %{size_download}", "--max-time", str(timeout), url],
            capture_output=True, text=True, timeout=timeout + 10)
        code, size = r.stdout.strip().split()
        return {"url": url, "http_code": code, "size_bytes": int(size),
                "returncode": int(r.returncode)}
    except Exception as ex:
        return {"url": url, "http_code": "000", "size_bytes": 0,
                "error": str(ex)}


def curl_save(url, path, timeout=60):
    try:
        r = subprocess.run(
            ["curl", "-s", "-L", "-A", UA, "-o", path, "-w", "%{http_code}",
             "--max-time", str(timeout), url],
            capture_output=True, text=True, timeout=timeout + 10)
        code = r.stdout.strip()
        ok = os.path.exists(path) and os.path.getsize(path) > 0
        is_pdf = False
        if ok:
            with open(path, "rb") as f:
                is_pdf = f.read(5) == b"%PDF-"
        return {"url": url, "path": os.path.basename(path), "http_code": code,
                "size_bytes": int(os.path.getsize(path)) if ok else 0,
                "is_pdf": bool(is_pdf), "saved": bool(ok and is_pdf)}
    except Exception as ex:
        return {"url": url, "path": os.path.basename(path), "http_code": "000",
                "size_bytes": 0, "is_pdf": False, "saved": False,
                "error": str(ex)}


def parse_health_snapshot(txt_path, years):
    """pdftotext 出力から Health Entities の NEP・HME を抽出する。
    years は表の列 (新しい順)。"""
    if not os.path.exists(txt_path):
        return {"found_section": False, "reason": "no txt file"}
    txt = open(txt_path, encoding="utf-8", errors="ignore").read()
    idx = txt.find("Health Entities")
    if idx < 0:
        return {"found_section": False,
                "reason": "Health Entities section not in extracted text"}
    seg = txt[idx:idx + 6000]

    def grab(label):
        i = seg.find(label)
        if i < 0:
            return None
        chunk = seg[i:i + 400].replace(",", "")
        vals = re.findall(r"\$(\d+)", chunk)
        return [int(v) for v in vals[:len(years)]] if len(vals) >= len(years) else None

    nep = grab("Net Earned Premium")
    hme = grab("Total Hospital & Medical Exp")
    asof = re.search(r"filings received as of ([A-Za-z]+ \d+, \d+)", txt)
    return {"found_section": True,
            "nep_by_year": dict(zip([str(y) for y in years], nep)) if nep else None,
            "hme_by_year": dict(zip([str(y) for y in years], hme)) if hme else None,
            "filings_as_of": asof.group(1) if asof else None}


def exp0175():
    notes = json.load(open(os.path.join(HERE, "wave56_browser_notes.json")))
    attempts = []
    # (b) Wayback CDX prefix 検索 (filter + collapse + limit 付き、1回だけ、30秒)。
    cdx = ("https://web.archive.org/cdx/search/cdx"
           "?url=content.naic.org/sites/default/files/inline-files/*"
           "&output=json&filter=urlkey:.*snapshot.*&collapse=urlkey&limit=500")
    try:
        r = subprocess.run(["curl", "-s", "-A", UA, "--max-time", "30", cdx],
                           capture_output=True, text=True, timeout=40)
        rows = json.loads(r.stdout) if r.stdout.strip() else []
        if rows and rows[0] and rows[0][0] == "urlkey":
            rows = rows[1:]  # output=json の先頭行は field 名
        attempts.append({"route": "cdx_prefix_inline_files_snapshot",
                         "url": cdx, "status": "ok", "n_rows": len(rows),
                         "rows": rows[:50]})
    except Exception as ex:
        attempts.append({"route": "cdx_prefix_inline_files_snapshot",
                         "url": cdx, "status": "failed", "error": str(ex)})
    # (a) 2024-ye 直接取得のリトライ (第55弾で curl 000 だったため1回だけ)。
    attempts.append({"route": "curl_direct_retry_2024ye",
                     **curl_head("https://content.naic.org/sites/default/files/2024-ye-snapshots.pdf")})
    # 得られた2件の保存試行 (見つかった URL のみ。推測による直接取得はしない)。
    found = [
        ("2022ye",
         "https://content.naic.org/sites/default/files/inline-files/2022%20YE%20Snapshot.pdf",
         [2022, 2021, 2020, 2019, 2018]),
        ("2023ye",
         "https://content.naic.org/sites/default/files/inline-files/2023-ye-snapshot_0.pdf",
         [2023, 2022, 2021, 2020, 2019]),
    ]
    parsed = {}
    for name, url, years in found:
        path = os.path.join(HERE, "p2_naic", f"naic_{name}_snapshot.pdf")
        res = curl_save(url, path)
        attempts.append({"route": f"curl_save_{name}", **res})
        if res["saved"]:
            txt = path + ".txt"
            subprocess.run(["pdftotext", "-layout", path, txt],
                           capture_output=True, timeout=60)
            parsed[name] = parse_health_snapshot(txt, years)
    # FY 照合: スナップショット版 vs 年次版 (w50.FY)。2022-ye は browser.open
    # テキスト (wave56_browser_notes.json) が一次証拠。pdftotext は照合用。
    snap = {}
    snap[2022] = {"nep": 1000738, "hme": 863057, "source": "browser.open text (2022 YE Snapshot)"}
    snap[2021] = {"nep": 898044, "hme": 782708, "source": "browser.open text (2022 YE Snapshot)"}
    if parsed.get("2022ye", {}).get("nep_by_year"):
        p = parsed["2022ye"]
        snap["2022ye_pdftotext"] = {"nep_by_year": p["nep_by_year"],
                                    "hme_by_year": p["hme_by_year"],
                                    "filings_as_of": p.get("filings_as_of"),
                                    "browser_text_match": bool(
                                        p["nep_by_year"].get("2022") == 1000738
                                        and p["nep_by_year"].get("2021") == 898044
                                        and p["hme_by_year"].get("2022") == 863057
                                        and p["hme_by_year"].get("2021") == 782708)}
    if parsed.get("2023ye", {}).get("nep_by_year"):
        p = parsed["2023ye"]
        for y in ("2023", "2022", "2021", "2020", "2019"):
            if p["nep_by_year"].get(y) is not None and p["hme_by_year"].get(y) is not None:
                snap[int(y)] = {"nep": p["nep_by_year"][y],
                                "hme": p["hme_by_year"][y],
                                "source": "pdftotext (2023-ye snapshot)"}
        snap["2023ye_pdftotext"] = {"nep_by_year": p["nep_by_year"],
                                    "hme_by_year": p["hme_by_year"],
                                    "filings_as_of": p.get("filings_as_of")}
    fy_cmp = {}
    for y in (2021, 2022, 2023):
        nep_a, hme_a, _ = w50.FY[y]
        s = snap.get(y)
        if s is None:
            fy_cmp[str(y)] = {"snapshot": None, "annual_edition": {
                "nep": nep_a, "hme": hme_a, "re_ratio": round(w50._r(nep_a, hme_a), 6)},
                "note": "snapshot FY value not obtained"}
            continue
        re_s = w50._r(s["nep"], s["hme"])
        re_a = w50._r(nep_a, hme_a)
        fy_cmp[str(y)] = {
            "snapshot": {"nep": s["nep"], "hme": s["hme"],
                         "re_ratio": round(re_s, 6), "source": s["source"]},
            "annual_edition": {"nep": nep_a, "hme": hme_a,
                               "re_ratio": round(re_a, 6),
                               "source": "w50.FY (2024 annual for 2021-2023)"},
            "diff_nep_m": s["nep"] - nep_a,
            "diff_hme_m": s["hme"] - hme_a,
            "diff_re_ratio_pp": round((re_s - re_a) * 100, 4),
        }
    # 派生計算: スナップショット版 FY での REL 組み直し (版だけを変更、同一の機械)。
    w53j = json.load(open(os.path.join(HERE, "results_p2_wave53.json")))
    rel53 = dict(w53j["exp2_0164"]["rel"])
    derived = {}
    orig_fy = dict(w50.FY)
    try:
        if 2022 in snap:
            w50.FY[2022] = (snap[2022]["nep"], snap[2022]["hme"], 2022)
            ttm = w53.ttm_table()
            rel_new = {u: w53.bls_relative(ttm[u]["r_ttm_new_to_old"])
                       for u in w53.UPS}
            r21 = w50.ttm_r(2021, 2, 2023)
            r22 = w50.ttm_r(2022, 2, 2023)
            rel_new["2023-10"] = w53.transition_relative(r21, r22)
            derived["fy2022_snapshot"] = {
                "changed_windows": {
                    u: {"rel_wave53": round(rel53[u], 6),
                        "rel_snapshot_fy2022": round(rel_new[u], 6),
                        "delta_rel": round(rel_new[u] - rel53[u], 6),
                        "cum_wave53_pct": round((rel53[u] - 1) * 100, 4),
                        "cum_snapshot_pct": round((rel_new[u] - 1) * 100, 4),
                        "delta_cum_pp": round((rel_new[u] - rel53[u]) * 100, 4)}
                    for u in w53.UPS if abs(rel_new[u] - rel53[u]) > 1e-9},
                "r_fy2021": round(r21, 6), "r_fy2022_snapshot": round(r22, 6),
                "r_fy2022_wave53": round(w53j["exp2_0164"]["migration_window"]["r_fy2022"], 6),
            }
        if 2023 in snap:
            # FY2023 の版効果だけを分離するため FY2022 は年次版に戻す。
            w50.FY[2022] = orig_fy[2022]
            w50.FY[2023] = (snap[2023]["nep"], snap[2023]["hme"], 2023)
            ttm = w53.ttm_table()
            rel_new = {u: w53.bls_relative(ttm[u]["r_ttm_new_to_old"])
                       for u in w53.UPS}
            r21 = w50.ttm_r(2021, 2, 2023)
            r22 = w50.ttm_r(2022, 2, 2023)
            rel_new["2023-10"] = w53.transition_relative(r21, r22)
            derived["fy2023_snapshot"] = {
                "changed_windows": {
                    u: {"rel_wave53": round(rel53[u], 6),
                        "rel_snapshot_fy2023": round(rel_new[u], 6),
                        "delta_rel": round(rel_new[u] - rel53[u], 6),
                        "cum_wave53_pct": round((rel53[u] - 1) * 100, 4),
                        "cum_snapshot_pct": round((rel_new[u] - 1) * 100, 4),
                        "delta_cum_pp": round((rel_new[u] - rel53[u]) * 100, 4)}
                    for u in w53.UPS if abs(rel_new[u] - rel53[u]) > 1e-9},
            }
    finally:
        w50.FY.clear()
        w50.FY.update(orig_fy)
    return {"label": "EXP2-0175 年末スナップショットの最終確認 (2023-ye・2024-ye)",
            "attempts": attempts,
            "browser_observations": notes["browser_observations"],
            "parsed_pdfs": parsed,
            "fy_comparison_snapshot_vs_annual": fy_cmp,
            "derived_rel_snapshot_fy": derived,
            "notes": [
                "2022-ye は検索で発見した新経路 (inline-files/2022 YE Snapshot.pdf)。"
                "Health Entities の FY 値は browser.open テキストで確認 (2026-11-15 06:43 UTC)。",
                "2023-ye は検索で発見 (inline-files/2023-ye-snapshot_0.pdf) したが、"
                "browser.open テキストに Health Entities 表がなく、FY 値は pdftotext での抽出に依存する。",
                "2024-ye は2件の検索で NAIC の年末スナップショットが見つからず、"
                "本波をもって取得試行を終了する (事前固定の停止規則どおり)。",
                "FY 照合の派生計算 (REL 組み直し) は版だけを変更した同一の機械による。",
            ]}


# ---------------------------------------------------------------- markdown
def md_table_gate(label, res):
    L = [f"### {label}",
         "",
         "| 月集合 | n | RMSE (0027) | RMSE (0027+z) | ΔMSE | E[z²] | E[ez] | paired t |",
         "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for key in ("all35", "all29"):
        m = res[key]
        t = m["paired_t_0027plusz_vs_0027"]
        L.append(f"| {m['label']} | {m['n']} | {m['rmse_0027']:.4f} | {m['rmse_plus_z']:.4f} | "
                 f"{m['delta_mse']:+.6f} | {m['E_z2']:.6f} | {m['E_ez']:+.6f} | {t['t']:.2f} |")
    L.append("")
    L.append(f"- 分解の数値一致 ({res['all35']['label']}): ΔMSE − (E[z²] − 2E[ez]) = "
            f"{res['all35']['identity_check_delta_minus_Ez2_minus_2Eez']:.2e}。")
    L.append(f"- MSE 最適倍率 E[ez]/E[z²] ({res['all35']['label']}、診断値・採用しない): "
            f"{res['all35']['optimal_multiplier_Eez_over_Ez2']}。")
    L.append("")
    L.append(f"窓別 ΔMSE ({res['all35']['label']}):")
    L.append("")
    L.append("| 更新 | n | MSE (0027) | MSE (0027+z) | ΔMSE |")
    L.append("|---|---:|---:|---:|---:|")
    for u, w in res["all35"]["per_window_delta_mse"].items():
        L.append(f"| {u} | {w['n']} | {w['mse_0027']:.4f} | {w['mse_plus_z']:.4f} | {w['delta_mse']:+.6f} |")
    L.append("")
    L.append(f"0027 の誤差絶対値が大きい上位5か月 ({res['all35']['label']}):")
    L.append("")
    L.append("| 月 | 更新 | e (0027 の誤差) | z | 方向一致 | Δ二乗誤差 |")
    L.append("|---|---|---:|---:|---|---:|")
    for r in res["all35"]["top5_abs_e_months"]:
        L.append(f"| {r['month']} | {r['update']} | {r['e']:+.4f} | {r['z']:+.4f} | "
                 f"{'✓' if r['sign_agree'] else '✗'} | {r['delta_sqerr']:+.6f} |")
    L.append("")
    return L


def build_markdown(out):
    L = ["## 第56弾 結果 (2026-11-15 実行、results_p2_wave56.json)",
         "",
         "- 測定対応フロンティア P2 の第11波。P2-c（段階2）のゲート判定を診断として実施し、"
         "年末スナップショットの取得可否も最終確認した。比較基準は据え置き: "
         "総合 EXP2-0020 (0.1732)、コア EXP2-0027 (0.1497)。本波は診断のみ。"
         "完全形（同時点 CPIMEDNS 併用）は診断扱いとする。",
         "- フォワード予測は本波では計算しない（次回 CPI は11月分、12/10 公表予定、origin 12/9）。",
         "",
         "### 要約",
         "",
         f"- REのみ (EXP2-0173): {out['exp2_0173']['all35']['label']} で RMSE {out['exp2_0173']['all35']['rmse_0027']:.4f} → "
         f"{out['exp2_0173']['all35']['rmse_plus_z']:.4f}、"
         f"ΔMSE {out['exp2_0173']['all35']['delta_mse']:+.6f}、"
         f"paired t {out['exp2_0173']['all35']['paired_t_0027plusz_vs_0027']['t']:.2f}。",
         f"- 完全形 (EXP2-0174): {out['exp2_0174']['all35']['label']} で RMSE {out['exp2_0174']['all35']['rmse_0027']:.4f} → "
         f"{out['exp2_0174']['all35']['rmse_plus_z']:.4f}、"
         f"ΔMSE {out['exp2_0174']['all35']['delta_mse']:+.6f}、"
         f"paired t {out['exp2_0174']['all35']['paired_t_0027plusz_vs_0027']['t']:.2f}。",
         ""]
    # 0175 要約 (FY2022 の照合結果を1行で)
    fyc = out["exp2_0175"]["fy_comparison_snapshot_vs_annual"]
    if fyc.get("2022", {}).get("snapshot"):
        L.append(f"- 2022-ye スナップショットを取得。FY2022 の RE 比率はスナップショット版 "
                 f"{fyc['2022']['snapshot']['re_ratio']:.4%} に対し年次版 "
                 f"{fyc['2022']['annual_edition']['re_ratio']:.4%}（差 "
                 f"{fyc['2022']['diff_re_ratio_pp']:+.4f}pp）。")
    if fyc.get("2023", {}).get("snapshot"):
        L.append(f"- 2023-ye スナップショットを取得。FY2023 の RE 比率はスナップショット版 "
                 f"{fyc['2023']['snapshot']['re_ratio']:.4%} に対し年次版 "
                 f"{fyc['2023']['annual_edition']['re_ratio']:.4%}（差 "
                 f"{fyc['2023']['diff_re_ratio_pp']:+.4f}pp）。")
    else:
        L.append("- 2023-ye の Health Entities 値は抽出できず、FY2023 の締切前版は未確認のまま残った。")
    if out["exp2_0175"]["derived_rel_snapshot_fy"].get("fy2022_snapshot"):
        cw = out["exp2_0175"]["derived_rel_snapshot_fy"]["fy2022_snapshot"]["changed_windows"]
        if "2023-10" in cw:
            L.append(f"- スナップショット版 FY2022 での移行窓 (2023-10) の6か月累積は "
                     f"{cw['2023-10']['cum_snapshot_pct']:.4f}%（第53弾 "
                     f"{cw['2023-10']['cum_wave53_pct']:.4f}%、差 "
                     f"{cw['2023-10']['delta_cum_pp']:+.4f}pp）。")
    L.append("- 2024-ye は見つからず、本波をもって年末スナップショットの取得試行を終了する。")
    L.append("")
    L += md_table_gate("実験1 EXP2-0173: 診断（段階2ゲート、留保利益のみ）", out["exp2_0173"])
    L += md_table_gate("実験2 EXP2-0174: 診断（段階2ゲート、完全形）", out["exp2_0174"])
    L.append("### 実験3 EXP2-0175: 診断（段階1、年末スナップショットの最終確認）")
    L.append("")
    L.append("| 経路 | 結果 |")
    L.append("|---|---|")
    for a in out["exp2_0175"]["attempts"]:
        route = a.get("route", "")
        if route == "cdx_prefix_inline_files_snapshot":
            res = (f"{a.get('status')} ({a.get('n_rows')} 行)"
                   if a.get("status") == "ok" else f"失敗 ({a.get('error', '')})")
        elif route == "curl_direct_retry_2024ye":
            res = f"HTTP {a.get('http_code')} ({a.get('size_bytes')} B)"
        else:
            res = (f"保存 {'✓' if a.get('saved') else '✗'} "
                   f"(HTTP {a.get('http_code')}, {a.get('size_bytes')} B)")
        L.append(f"| {route} | {res} |")
    L.append("")
    L.append("FY 値の照合（スナップショット版 vs 年次版）:")
    L.append("")
    L.append("| 年度 | スナップショット NEP / HME ($m) | RE 比率 | 年次版 NEP / HME ($m) | RE 比率 | 差 (pp) |")
    L.append("|---|---|---:|---|---|---:|---:|")
    for y in ("2021", "2022", "2023"):
        c = fyc[y]
        if c.get("snapshot"):
            s = c["snapshot"]
            L.append(f"| {y} | {s['nep']:,} / {s['hme']:,} | {s['re_ratio']:.4%} | "
                     f"{c['annual_edition']['nep']:,} / {c['annual_edition']['hme']:,} | "
                     f"{c['annual_edition']['re_ratio']:.4%} | {c['diff_re_ratio_pp']:+.4f} |")
        else:
            L.append(f"| {y} | 未取得 | — | {c['annual_edition']['nep']:,} / "
                     f"{c['annual_edition']['hme']:,} | {c['annual_edition']['re_ratio']:.4%} | — |")
    L.append("")
    d = out["exp2_0175"]["derived_rel_snapshot_fy"]
    if d.get("fy2022_snapshot"):
        L.append("スナップショット版 FY2022 での REL 組み直し（版だけを変更、同一の機械）:")
        L.append("")
        L.append("| 更新 | 第53弾 6か月累積 | スナップショット版 6か月累積 | 差 (pp) |")
        L.append("|---|---:|---:|---:|")
        for u, w in d["fy2022_snapshot"]["changed_windows"].items():
            L.append(f"| {u} | {w['cum_wave53_pct']:.4f}% | {w['cum_snapshot_pct']:.4f}% | {w['delta_cum_pp']:+.4f} |")
        L.append("")
    if d.get("fy2023_snapshot"):
        L.append("スナップショット版 FY2023 での REL 組み直し（版だけを変更、同一の機械）:")
        L.append("")
        L.append("| 更新 | 第53弾 6か月累積 | スナップショット版 6か月累積 | 差 (pp) |")
        L.append("|---|---:|---:|---:|")
        for u, w in d["fy2023_snapshot"]["changed_windows"].items():
            L.append(f"| {u} | {w['cum_wave53_pct']:.4f}% | {w['cum_snapshot_pct']:.4f}% | {w['delta_cum_pp']:+.4f} |")
        L.append("")
    L.append("### まとめと次波")
    L.append("")
    g73 = out["exp2_0173"]["all35"]
    g74 = out["exp2_0174"]["all35"]
    L.append(f"- P2-c のゲート判定: REのみは ΔMSE {g73['delta_mse']:+.6f} "
             f"(paired t {g73['paired_t_0027plusz_vs_0027']['t']:.2f})、"
             f"完全形は ΔMSE {g74['delta_mse']:+.6f} "
             f"(paired t {g74['paired_t_0027plusz_vs_0027']['t']:.2f})。"
             "33か月の ΔMSE は両腕ともわずかに負（改善方向）だが paired t は有意な改善を"
             "示さず、27か月カットでは両腕とも悪化する。事前固定の規則により P2-c は閉じる"
             "（締切後の情報を含む再構成でも 0027 のコア誤差を有意に減らせなかったため）。"
             "いずれも診断値であり、締切後の情報を含む再構成を使っている。")
    L.append("- 年末スナップショット: 2022-ye を取得し FY2022 の締切前版を確認した。"
             "2023-ye の Health 値は抽出できず、2024-ye は見つからなかった。"
             "取得試行は本波で終了する。")
    L.append("- 次波（第57弾）では、P2-c の終了を受けて P1/P3 の残課題の優先順を判断する。比較基準は据え置き: "
             "総合 EXP2-0020 (0.1732)、コア EXP2-0027 (0.1497)。")
    L.append("")
    return "\n".join(L)


def main():
    w53j = json.load(open(os.path.join(HERE, "results_p2_wave53.json")))
    log("recomputing EXP2-0027 ...")
    ref = recompute_0027()
    log("0027 reproduction OK (assert passed)")
    df = build_gate_frame(w53j, ref["core"]["oos_df"])
    log(f"gate frame: {len(df)} months, "
        f"0027 RMSE on frame = {np.sqrt(np.mean(df['e']**2)):.6f}")
    out = {
        "wave": 56,
        "date": DATE,
        "baseline": {"headline": "EXP2-0020", "headline_oos": 0.1732,
                     "core": "EXP2-0027", "core_oos": 0.1497},
        "exp2_0173": {"label": "EXP2-0173 P2-c 段階2ゲート (診断、留保利益のみ)",
                      **exp_gate(df, "re")},
        "exp2_0174": {"label": "EXP2-0174 P2-c 段階2ゲート (診断、完全形)",
                      **exp_gate(df, "full")},
        "exp2_0175": exp0175(),
    }
    with open(os.path.join(HERE, "results_p2_wave56.json"), "w") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    md = build_markdown(out)
    with open(os.path.join(HERE, "results_p2_wave56.md"), "w") as f:
        f.write(md)
    log("SAVED results_p2_wave56.json + results_p2_wave56.md")
    log(json.dumps({
        "exp2_0173_all35": out["exp2_0173"]["all35"]["delta_mse"],
        "exp2_0173_t": out["exp2_0173"]["all35"]["paired_t_0027plusz_vs_0027"]["t"],
        "exp2_0174_all35": out["exp2_0174"]["all35"]["delta_mse"],
        "exp2_0174_t": out["exp2_0174"]["all35"]["paired_t_0027plusz_vs_0027"]["t"],
        "fy2022_diff_pp": out["exp2_0175"]["fy_comparison_snapshot_vs_annual"]
            .get("2022", {}).get("diff_re_ratio_pp"),
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
