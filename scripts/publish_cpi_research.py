"""実験結果を GitHub リポジトリ turnDeep/CPI-research へ公開する（冪等）。
README先頭に対象ごとのランキングTop10、続いて検証ログ（五月雨式・新しい順）。
公開済み実験の通知を pending -> reported へ移す。
"""
import json, os, shutil, subprocess, sys

BASE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.expanduser("~/workspace/cpi-research")
REPO_URL = "https://github.com/turnDeep/CPI-research.git"
TN = {"headline": "総合CPI", "core": "コアCPI（食料・エネルギーを除く）"}


def run(cmd, cwd=None):
    return subprocess.run(cmd, cwd=cwd, shell=True, capture_output=True, text=True)


def load_results():
    out = []
    edir = os.path.join(BASE, "experiments")
    for name in sorted(os.listdir(edir)):
        p = os.path.join(edir, name, "results.json")
        if os.path.isfile(p):
            with open(p) as f:
                out.append(json.load(f))
    return out


def reason(t):
    dev_ok = t["dev"]["rmse"] < t["naive_dev_rmse"]
    oos_ok = t["oos"]["rmse"] < t["naive_oos_rmse"]
    if not dev_ok and not oos_ok:
        return "DEV・OOSともナイーブ以下"
    if not dev_ok:
        return "DEVでナイーブ以下"
    return "OOSでナイーブ以下"


def top_candidates(results, tname, k=5):
    done = [r for r in results if "targets" in r]
    elig = sorted([r for r in done if r["targets"][tname]["verdict"] == "candidate"],
                  key=lambda r: r["targets"][tname]["oos"]["rmse"])
    return elig[:k]


GRAPH_STYLE = 3  # グラフの描画仕様を変えたら上げる（キャッシュ再生成のため）


def _graph_key(results):
    key = {"style": GRAPH_STYLE}
    for tname in ("headline", "core"):
        key[tname] = [(r["exp_id"], r.get("ran_at", ""), str(r["targets"][tname]["best_params"]))
                      for r in top_candidates(results, tname)]
    cle = os.path.join(BASE, "data", "external", "cleveland_nowcast.csv")
    if os.path.isfile(cle):
        st = os.stat(cle)
        key["cleveland"] = [st.st_mtime, st.st_size]
    return json.dumps(key, sort_keys=True, default=str)


def cleveland_series():
    """クリーブランド連銀 nowcast（発表直前値）を対象ごとの Series で返す。無ければ {}。
    データは fetch_cleveland_nowcast.py が data/external/cleveland_nowcast.csv に抽出済みのものを使う。"""
    path = os.path.join(BASE, "data", "external", "cleveland_nowcast.csv")
    if not os.path.isfile(path):
        return {}
    try:
        import pandas as pd
        df = pd.read_csv(path)
        df["month"] = pd.to_datetime(df["month"])
        df = df.set_index("month")
        return {"headline": df["cpi_nowcast_final"], "core": df["core_nowcast_final"]}
    except Exception as e:
        print("cleveland load failed:", e)
        return {}


def make_graphs(results):
    """ランキングTop5の「予測 vs 実績」グラフを REPO/graphs/ に生成する（ユーザーの指示 2026-11-13）。
    Top5の顔ぶれ・結果が変わったときだけ再計算し、それ以外は前回のPNGを使い回す。
    グラフ生成の失敗で公開自体を止めないよう、例外は握って警告だけ出す。"""
    gdir = os.path.join(REPO, "graphs")
    os.makedirs(gdir, exist_ok=True)
    ok = {}
    for tname in ("headline", "core"):
        ok[tname] = bool(top_candidates(results, tname)) and os.path.isfile(os.path.join(gdir, f"top5_{tname}.png"))
    state_path = os.path.join(BASE, "loop", "graph_state.json")
    prev = None
    if os.path.isfile(state_path):
        try:
            prev = json.load(open(state_path)).get("key")
        except Exception:
            prev = None
    if prev == _graph_key(results) and all(ok[t] or not top_candidates(results, t) for t in ok):
        return ok
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import matplotlib.font_manager as fm
        import engine
        font = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
        if os.path.isfile(font):
            fm.fontManager.addfont(font)
            plt.rcParams["font.family"] = "Noto Sans CJK JP"
        for tname in ("headline", "core"):
            tops = top_candidates(results, tname)
            if not tops:
                continue
            tcol = engine.TARGETS[tname]
            series, actual = [], None
            for r in tops:
                try:
                    feats = engine.features_for(r["feature_set"])
                    build, _ = engine.MODELS[r["model"]]
                    _, df = engine.window_metrics(feats, build, r["targets"][tname]["best_params"],
                                                  engine.OOS_START, "2026-10-01", tcol,
                                                  **(r.get("train_opts") or {}))
                    d = df.set_index("origin")
                    series.append((r, d["pred"]))
                    if actual is None:
                        actual = d["y"]
                except Exception as e:
                    print(f"graph skip {r['exp_id']} ({tname}): {e}")
            if actual is None or not series:
                continue
            fig, ax = plt.subplots(figsize=(12, 4.8), dpi=110)
            ax.plot(actual.index, actual.values, color="black", lw=1.8, label="実績")
            for r, pred in series:
                rmse = r["targets"][tname]["oos"]["rmse"]
                ax.plot(pred.index, pred.values, lw=1.1, alpha=0.85,
                        label=f"{r['exp_id']} {r['strategy']} (OOS RMSE {rmse:.3f})")
            cle = cleveland_series().get(tname)
            if cle is not None:
                import pandas as _pd
                j = _pd.DataFrame({"a": actual}).join(cle.rename("c"), how="inner").dropna()
                if len(j):
                    crmse = float((((j["c"] - j["a"]) ** 2).mean()) ** 0.5)
                    ax.plot(j.index, j["c"].values, color="darkorange", lw=1.4, ls="--",
                            label=f"クリーブランド連銀 nowcast（発表直前, OOS RMSE {crmse:.3f})")
            ax.axhline(0, color="gray", lw=0.6)
            allv = [actual.values] + [p.values for _, p in series]
            import numpy as _np
            lo = min(float(_np.nanmin(v)) for v in allv)
            hi = max(float(_np.nanmax(v)) for v in allv)
            pad = (hi - lo) * 0.08 + 0.02
            ax.set_ylim(lo - pad, hi + pad)
            ax.set_title(f"{TN[tname]} ランキングTop5の予測と実績（OOS: 2020-01〜2026-10）")
            ax.set_ylabel("前月比 %")
            ax.legend(fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=2, frameon=False)
            ax.grid(alpha=0.25)
            fig.tight_layout()
            fig.savefig(os.path.join(gdir, f"top5_{tname}.png"))
            plt.close(fig)
            ok[tname] = True
        json.dump({"key": _graph_key(results)}, open(state_path, "w"))
    except Exception as e:
        print("graph generation failed:", e)
    return ok


def ranking_block(results, tname, graph_ok=False):
    done = [r for r in results if "targets" in r]
    elig = sorted([r for r in done if r["targets"][tname]["verdict"] == "candidate"],
                  key=lambda r: r["targets"][tname]["oos"]["rmse"])
    inelig = [r for r in done if r["targets"][tname]["verdict"] != "candidate"]
    lines = [f"## 🏆 {TN[tname]} ランキング Top 10（OOS RMSEが小さい順・候補条件を満たしたものだけ）", ""]
    if elig:
        sec = {}
        try:
            import scorecard
            for r in elig[:10]:
                try:
                    sec[r["exp_id"]] = scorecard.metrics_for(r, tname)
                except Exception as e:
                    print(f"scorecard skip {r['exp_id']} ({tname}): {e}")
                    sec[r["exp_id"]] = None
        except Exception as e:
            print("scorecard unavailable:", e)
        lines.append("| 順位 | 実験 | 手法 | DEV RMSE | OOS RMSE | OOS MAE | onset RMSE | 追従率 | 分散比 | OOS n | OOS参照 |")
        lines.append("|---|---|---|---|---|---|---|---|---|---|---|")
        for i, r in enumerate(elig[:10], 1):
            t = r["targets"][tname]
            m = sec.get(r["exp_id"]) or {}
            onset = f"{m['onset_rmse']:.3f}" if m.get("onset_rmse") is not None else "—"
            track = f"{m['tracking_big']:.2f}" if m.get("tracking_big") is not None else "—"
            varr = f"{m['var_ratio']:.2f}" if m.get("var_ratio") is not None else "—"
            lines.append(f"| {i} | {r['exp_id']} | {r['strategy']} | {t['dev']['rmse']:.4f} | {t['oos']['rmse']:.4f} | {t['oos']['mae']:.4f} | {onset} | {track} | {varr} | {t['oos']['n']} | {t['oos_look']}回目 |")
        ref = next((sec[r["exp_id"]] for r in elig[:10] if sec.get(r["exp_id"])), None)
        if ref:
            lines.append("")
            lines.append(f"副指標（OOS・併記のみで候補判定には使わない）: onset RMSE は |実績−前月値|≥0.3 の変動開始月（{ref['n_onset']}か月）だけのRMSE（ナイーブ {ref['naive_onset_rmse']:.3f}）。追従率は |実績|≥0.5 の月（{ref['n_big']}か月）での振幅の追随（1.00=完全追随、ナイーブ {ref['naive_tracking_big']:.2f}）。分散比は予測のばらつき÷実績のばらつき（1未満は圧縮）。「—」は公表RMSEを再現できなかった実験（旧パネル等）。")
    else:
        lines.append("現在、候補条件（DEV・OOS両方でナイーブ超え）を満たす手法はありません。ナイーブ予測が現時点の物差しです。")
    lines.append("")
    if graph_ok:
        lines.append(f"### {TN[tname]} ランキングTop5の予測と実績（OOS）")
        lines.append("")
        lines.append(f"![{TN[tname]} Top5 予測 vs 実績](graphs/top5_{tname}.png)")
        lines.append("")
    if inelig:
        lines.append(f"### {TN[tname]} ランキング対象外")
        lines.append("")
        for r in sorted(inelig, key=lambda r: r["exp_id"]):
            t = r["targets"][tname]
            lines.append(f"- {r['exp_id']} {r['strategy']}: {reason(t)}（DEV {t['dev']['rmse']:.4f} / OOS {t['oos']['rmse']:.4f}）")
        lines.append("")
    return lines


def build_readme(results, graph_ok=None):
    lines = []
    lines.append("# 米国CPI予測リサーチ")
    lines.append("")
    lines.append("米国CPI（総合と、食料・エネルギーを除くコアの2つ）の前月比%を、対象月の月末時点で得られる情報だけから予測する自己改善ループの記録です。自動生成され、実験が終わるたびに更新されます（五月雨式）。")
    lines.append("")
    lines.append("- 予測時点: 対象月の月末（BLS発表前）。月次指標は参照月が対象月-1以前のもの、日次・週次指標は対象月末までの月平均を使用")
    lines.append("- 入力: **CPI自体の直前月までの値を使う**（総合・コアの前月比ラグ: 1・2か月前と3・6・12か月平均が主力の特徴量）。対象月そのもののCPIは使わない（予測時点では未公表）。あわせて月末までに得られる他の指標（ガソリン・Brentなどのエネルギー価格、PPI、労働、期待インフレなど）を使い、コア向けにはManheim中古車卸売指数を追加する実験もある")
    lines.append("- モデル: 直接型（対象系列をそのまま回帰）とボトムアップ型（食料・エネルギー・コア財・コアサービスの4セルを各セルのラグとドライバーで個別に予測し、実効ウエイトで集約）の両系統を検証している")
    lines.append("- 設計変更: 当初はCPIラグを使わない設計で開始し、2026-11-12に解禁した。それ以前の実験（ラグなし）もランキングに混在する")
    lines.append("- 選定: DEV（2008-01〜2019-12のバックテスト）だけで、対象ごとにモデルとパラメータを選ぶ")
    lines.append("- 評価: OOS（2020-01〜最新）を選定後に一度だけ評価。RMSEの単位は%ポイント")
    lines.append("- 候補条件: DEV・OOSの**両方**でナイーブ予測（前月の前月比をそのまま予測、同一月集合）を上回ること")
    lines.append("- 副指標: ランキング表には追従の副指標（onset RMSE・追従率・分散比）も併記する。RMSEは平均へ圧縮した予測を優遇するため、変動開始月と大変動月の成績を分けて見る。副指標は表示専用で、候補判定には使わない")
    lines.append("- 留保: 現在ビンテージのデータ（季節調整の改定を含む）。発表ラグは一律ルールで近似。OOSはコロナ・インフレ高騰期を含む")
    lines.append("- データ修正（2026-11-13、外部監査第6弾を受けて）: (1) 月次ラグの作成順序の誤りで直近月が欠測化していた問題を修正（実物系セットの評価月が76→78か月に復帰）。(2) 失業保険申請（ICSA）の月平均に月末時点で未公表の週が混入していたため、公表日を週終了+5日と近似して公表月へ割り当てる方式に変更。**EXP-0331以前の実験は修正前データの結果**で、基準の再計算は EXP-0332（旧0239系）・EXP-0333（旧0322系）・EXP-0334（旧0216系）。とくに旧 EXP-0322 のコア 0.1476 は修正後に再現せず（再計算 0.1931）、修正後の基準で見ること")
    lines.append("- グラフの破線はクリーブランド連銀の Inflation Nowcasting（発表直前値）。当botの予測時点（対象月の月末）より後、発表直前までの情報を使うため、時点の条件はbotより有利な点に注意")
    lines.append("- 取得データと出典の一覧: [data/README.md](data/README.md)")
    lines.append("")
    for tname in ("headline", "core"):
        lines += ranking_block(results, tname, graph_ok=bool(graph_ok and graph_ok.get(tname)))
    lines.append("## 検証ログ（新しい順）")
    lines.append("")
    for r in sorted(results, key=lambda r: r["exp_id"], reverse=True):
        if "targets" not in r:
            lines.append(f"- **{r['exp_id']}** {r['strategy']}（{r.get('ran_at', '')}）: エラー")
        else:
            parts = []
            for tname, short in (("headline", "総合"), ("core", "コア")):
                t = r["targets"][tname]
                mark = "✅候補" if t["verdict"] == "candidate" else "棄却"
                parts.append(f"{short} DEV {t['dev']['rmse']:.4f} / OOS {t['oos']['rmse']:.4f}（ナイーブ {t['naive_oos_rmse']:.4f}）→{mark}")
            lines.append(f"- **{r['exp_id']}** {r['strategy']}（{r.get('ran_at', '')}）: " + " ｜ ".join(parts) + f" [詳細](experiments/{r['exp_id']}.md)")
    lines.append("")
    lines.append("---")
    lines.append("研究専用です。実運用の判断には使いません。通過した手法がなければ「予測しない（ナイーブ）」が正しい結論です。")
    return "\n".join(lines) + "\n"


def publish_data():
    """取得データ一式を REPO/data/ へ載せ、出典一覧（data/README.md）を生成する（ユーザーの指示 2026-11-13）。"""
    man = json.load(open(os.path.join(BASE, "data_sources.json")))
    series_meta = man.get("series", {})
    droot = os.path.join(REPO, "data")
    raw_dst = os.path.join(droot, "raw")
    ext_dst = os.path.join(droot, "external")
    os.makedirs(raw_dst, exist_ok=True)
    os.makedirs(ext_dst, exist_ok=True)
    raw_src = os.path.join(BASE, "data", "raw")
    for name in sorted(os.listdir(raw_src)):
        if name.endswith(".csv"):
            shutil.copyfile(os.path.join(raw_src, name), os.path.join(raw_dst, name))
    ext_src = os.path.join(BASE, "data", "external")
    for name in sorted(os.listdir(ext_src)):
        shutil.copyfile(os.path.join(ext_src, name), os.path.join(ext_dst, name))
    for name in ("panel.parquet", "panel_summary.json", "panel_v1_backup.parquet",
                 "panel_v3.parquet", "panel_v3_summary.json"):
        shutil.copyfile(os.path.join(BASE, "data", name), os.path.join(droot, name))
    shutil.copyfile(os.path.join(BASE, "data_sources.json"), os.path.join(droot, "data_sources.json"))

    def coverage(path):
        first = last = None
        n = 0
        with open(path) as f:
            header = f.readline()
            for line in f:
                d = line.split(",", 1)[0].strip()
                if not d or d == "observation_date":
                    continue
                if first is None:
                    first = d
                last = d
                n += 1
        return first, last, n

    lines = []
    lines.append("# 取得データと出典")
    lines.append("")
    lines.append("CPI予測botが取得したデータ一式です。**現在ビンテージ**（取得時点の改定後の値）であり、発表当初の値（ビンテージ）ではありません。")
    lines.append("")
    lines.append("- FRED経由の系列: [FRED (Federal Reserve Bank of St. Louis)](https://fred.stlouisfed.org/) の fredgraph CSV から取得。取得日は 2026-11-12〜13。表の「出典」は原資料の公表機関")
    lines.append("- 加工済みパネル: `panel.parquet`（パネルv2、特徴量つき月次）と `panel_v3.parquet`（4セル＋ドライバー＋コア財ドライバー gd_*）は、raw 系列から生成した派生データ。生成スクリプトは scripts/ の data_fetch.py・build_panel_v3.py・build_goods_drivers.py")
    lines.append("- `panel_v1_backup.parquet`: パネルv1のバックアップ（EXP-0040までが使用）")
    lines.append("")
    lines.append("## FRED系列（data/raw/）")
    lines.append("")
    lines.append("| 系列ID | 内容 | 出典（原資料） | 期間 | 件数 |")
    lines.append("|---|---|---|---|---|")
    for name in sorted(os.listdir(raw_dst)):
        if not name.endswith(".csv"):
            continue
        sid = name[:-4]
        meta = series_meta.get(sid, {})
        first, last, n = coverage(os.path.join(raw_dst, name))
        lines.append(f"| {sid} | {meta.get('name', '')} | {meta.get('source', '')} | {first} 〜 {last} | {n} |")
    lines.append("")
    lines.append("## 外部データ（data/external/）")
    lines.append("")
    mh = man.get("external", {}).get("manheim", {})
    lines.append(f"- **Manheim 中古車卸売価格指数**: {mh.get('name', '')}")
    lines.append(f"  - 出典: {mh.get('source', '')} — {mh.get('url', '')}")
    lines.append(f"  - 取得経路: {mh.get('via', '')}")
    lines.append(f"  - 注記: {mh.get('notes', '')}")
    lines.append("")
    for key in ("cleveland_nowcast", "zori_us"):
        e = man.get("external", {}).get(key, {})
        if e:
            lines.append(f"- **{e.get('name', '')}**")
            lines.append(f"  - 出典: {e.get('source', '')} — {e.get('url', '')}")
            lines.append(f"  - 取得経路: {e.get('via', '')}")
            lines.append(f"  - 注記: {e.get('notes', '')}")
            lines.append("")
    lines.append("## 出典マニフェスト")
    lines.append("")
    lines.append("機械可読版は [data/data_sources.json](data_sources.json) にあります。")
    with open(os.path.join(droot, "README.md"), "w") as f:
        f.write("\n".join(lines) + "\n")


def main():
    if not os.path.isdir(REPO):
        res = run(f"git clone {REPO_URL} {REPO}")
        if res.returncode != 0:
            print("clone failed:", res.stderr[-500:])
            return 1
    results = load_results()
    exp_dir = os.path.join(REPO, "experiments")
    os.makedirs(exp_dir, exist_ok=True)
    os.makedirs(os.path.join(REPO, "scripts"), exist_ok=True)
    graph_ok = make_graphs(results)
    with open(os.path.join(REPO, "README.md"), "w") as f:
        f.write(build_readme(results, graph_ok))
    publish_data()
    for r in results:
        src = os.path.join(BASE, "experiments", r["exp_id"], "REPORT.md")
        dst = os.path.join(exp_dir, r["exp_id"] + ".md")
        if os.path.isfile(src):
            shutil.copyfile(src, dst)
    for name in ("config.yaml", "engine.py", "evaluator.py", "data_fetch.py", "build_panel_v3.py",
                 "build_goods_drivers.py", "publish_cpi_research.py", "scorecard.py", "analyze_scorecard.py",
                 "fetch_cleveland_nowcast.py"):
        srcp = os.path.join(BASE, name)
        if os.path.isfile(srcp):
            shutil.copyfile(srcp, os.path.join(REPO, "scripts", name))
    run("git add -A", cwd=REPO)
    st = run("git status --porcelain", cwd=REPO)
    if st.stdout.strip():
        n = len(results)
        run(f'git commit -m "publish: {n} experiments"', cwd=REPO)
        res = run("git push", cwd=REPO)
        if res.returncode != 0:
            print("push failed:", res.stderr[-500:])
            return 1
        print(f"pushed: {n} experiments")
    else:
        print("no changes")
    pend = os.path.join(BASE, "loop", "notifications", "pending")
    rep = os.path.join(BASE, "loop", "notifications", "reported")
    os.makedirs(rep, exist_ok=True)
    published = {r["exp_id"] for r in results}
    for name in os.listdir(pend):
        if name.replace(".json", "") in published:
            shutil.move(os.path.join(pend, name), os.path.join(rep, name))
    return 0


if __name__ == "__main__":
    sys.exit(main())
