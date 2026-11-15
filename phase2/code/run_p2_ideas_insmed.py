"""ideas50 バッチ: 自動車保険・医療 (No.31〜40) の仕分けと診断。
全て診断扱い。PHASE2.md / exp2_registry.json は編集しない。
成果物: ideas50/batch_insmed.json, ideas50/batch_insmed_notes.md
一次資料の確認 (2026-11-16, ブラウザ検索・CDI公式ページ):
 - CA DOI Rate Filing Approvals ページ: Approval/Closed List が Excel で公開。
   年末リスト 2019〜2025 + YTD 2026、年次リスト 2000〜2018、1995〜2001年4月は請求で入手可。
 - 2018年2月の承認リスト (CDI公開PDF) の列: File #, Company Name, Line Type, Line Code,
   Program, Type, % Rate Chng Req., % Rate Chng Appvd., Status, Action Date。適用日 (effective date) の列はない。
 - filing 本体は CDI の WARFF (紙 filing は1998年〜、SERFF filing は2009-07-29〜) と
   SERFF Filing Access で公開閲覧可 (Prop 103, Ins. Code 1861.07)。SERFF の rate/rule schedule には
   新規・更新別の requested effective date が記載されるのが通常の様式。
 - 病院 MRF: 2021-01-01 から保険者別交渉価格を機械可読で公開、更新は少なくとも年1回。過去版は病院側で上書きされ CMS は保存しない。
 - TiC MRF: 2022-07-01 からプランが in-network 交渉価格を月次公開 (2026年10月の改正で 2027年3月から四半期化)。
 - NADAC: CMS が週次で公開 (data.medicaid.gov)。薬局の取得価格であり CPI の取引価格ではない。
   FDA の CGT 承認リストには一部製品に First Marketing Date があるが、全 first generic を覆わない。
"""
import json
import os

import numpy as np
import pandas as pd
from scipy import stats

BASE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(BASE, "ideas50")
os.makedirs(OUT, exist_ok=True)
R = {}

met = pd.read_csv(os.path.join(BASE, "monthly_error_table.csv"))
met["month"] = pd.to_datetime(met["month"])
oos = met[met["in_oos78"]].copy().reset_index(drop=True)
e27 = oos["e27"].values
SSE = float(np.sum(e27 ** 2))
R["oos_months"] = int(len(oos))
R["e27_sse_total"] = SSE
R["e27_rmse"] = float(np.sqrt(np.mean(e27 ** 2)))

def ols_stats(x, y):
    """y ~ x の傾き・相関・被覆上限 (corr^2) を返す。"""
    m = np.isfinite(x) & np.isfinite(y)
    x, y = x[m], y[m]
    slope, intercept, r, p, se = stats.linregress(x, y)
    return {"n": int(m.sum()), "corr": float(r), "slope_implied_weight": float(slope),
            "p_value": float(p), "ceiling_share_of_resid_var": float(r ** 2)}

# ---------- 自動車保険 (No.31〜35 の共通土台) ----------
fa = oos["fr_auto"].values
R["auto_item"] = {
    "mom_mean_pp": float(np.nanmean(fa)), "mom_std_pp": float(np.nanstd(fa)),
    "autocorr_lag1": float(pd.Series(fa).autocorr(1)),
    "autocorr_lag3": float(pd.Series(fa).autocorr(3)),
    "share_abs_ge_1pp": float(np.mean(np.abs(fa) >= 1.0)),
    "share_abs_ge_2pp": float(np.mean(np.abs(fa) >= 2.0)),
    "rel_importance_cpiu_pct_2025avg": 2.82,  # firstrel_auto.csv の rel_importance (2025年平均)
    "within_core_share_approx": 2.82 / 79.0,  # コア RI を約79%として換算した概数
}
top = oos.reindex(oos["fr_auto"].abs().sort_values(ascending=False).index).head(6)
R["auto_item"]["largest_step_months"] = [
    {"month": d.strftime("%Y-%m"), "fr_auto_pp": float(v)} for d, v in zip(top["month"], top["fr_auto"])]
# 段差後の持続 (適用→更新への滲み出しの署名)
big = oos.index[np.abs(fa) >= 2.0]
post = [fa[i + k] for i in big for k in (1, 2, 3) if i + k < len(fa)]
R["auto_item"]["mean_mom_3m_after_big_steps_pp"] = float(np.mean(post)) if post else None

# サプライズ (1): 第45弾の保存済みベースライン予測との差 (共通53か月)
s45 = pd.read_parquet(os.path.join(BASE, "pred_W45_surprise_core.parquet"))
s45.index = pd.to_datetime(s45.index)
mm = oos.set_index("month").join(s45[["surprise_auto"]], how="left")
R["auto_surprise_w45base"] = ols_stats(mm["surprise_auto"].values, mm["e27"].values)
# サプライズ (2): avg12 ナイーブとの差 (全78か月、事前固定した単純診断)
fra = pd.read_csv(os.path.join(BASE, "firstrel_auto.csv"))
fra["month"] = pd.to_datetime(fra["month"])
series = fra.set_index("month")["sa_mom_firstrel_series"].sort_index()
base12 = series.rolling(12).mean().shift(1)
mm2 = oos.set_index("month").copy()
mm2["surprise_avg12"] = mm2["fr_auto"] - base12.reindex(mm2.index)
R["auto_surprise_avg12base"] = ols_stats(mm2["surprise_avg12"].values, mm2["e27"].values)
# 大きな項目サプライズのある月に e27 の二乗誤差がどれだけ載るか
q = np.nanquantile(np.abs(mm2["surprise_avg12"]), 0.75)
sel = np.abs(mm2["surprise_avg12"].values) >= q
R["auto_surprise_avg12base"]["sse_share_in_top_quartile_surprise_months"] = float(
    np.sum(mm2["e27"].values[sel] ** 2) / SSE)

# ---------- 医療保険 (No.40 の補助診断) ----------
sh = (oos["fr_health"] - oos["w43_health_base_pred"]).values
R["health_surprise_w43base"] = ols_stats(sh, e27)
upd = np.array([(d.month == 10) or (d.month == 4 and d.year >= 2024) for d in oos["month"]])
R["health_update_windows"] = {
    "definition": "更新月 = 毎年10月 + 2024年以降の4月 (改訂3の制度時期: 従来10月年次、2023-10移行、2024-04から半年更新)",
    "n_update_months": int(upd.sum()),
    "surprise_sse_share_in_update_months": float(np.nansum(sh[upd] ** 2) / np.nansum(sh ** 2)),
    "mean_abs_surprise_update_pp": float(np.nanmean(np.abs(sh[upd]))),
    "mean_abs_surprise_nonupdate_pp": float(np.nanmean(np.abs(sh[~upd]))),
    "corr_e27_surprise_update": ols_stats(sh[upd], e27[upd])["corr"],
    "corr_e27_surprise_nonupdate": ols_stats(sh[~upd], e27[~upd])["corr"],
}

with open(os.path.join(OUT, "_insmed_numbers.json"), "w") as f:
    json.dump(R, f, ensure_ascii=False, indent=1, default=str)
print(json.dumps(R, ensure_ascii=False, indent=1, default=str))
print("NUMBERS DONE")

# ================= 4点シートと判定 =================
A = R["auto_surprise_avg12base"]; W = R["auto_surprise_w45base"]; H = R["health_update_windows"]
ideas = [
 {"no": 31, "title": "認可済み料金の適用カレンダー", "verdict": "A",
  "verdict_label": "検証実施 (一次資料の復元可能性確認 + 誤差被覆・項目診断)。適用日の抽出自体は残作業",
  "sheet": {
   "state": "値上げが「申請・認可されただけ」の月と「当月から適用が始まる」月を区別する。BLS の固定条件保険料は契約更新を通じて指数へ滲み出すため、適用開始月とその後の数か月が識別対象になる。",
   "coverage": (f"項目レベルの上限を2つの基準で測定した。avg12 ナイーブ基準の項目サプライズでは corr(e27)={A['corr']:.3f}、"
     f"回帰傾き (暗黙の重み) {A['slope_implied_weight']:.3f} (コア内シェア概算 {R['auto_item']['within_core_share_approx']:.3f} と同オーダー)、"
     f"残差分散の被覆上限 {A['ceiling_share_of_resid_var']*100:.1f}%、サプライズ上位四分位の月に e27 二乗誤差の {A['sse_share_in_top_quartile_surprise_months']*100:.1f}% が載る。"
     f"一方、第45弾の項目モデル基準では corr {W['corr']:.3f}・被覆上限 {W['ceiling_share_of_resid_var']*100:.1f}% で、台帳が超えるべき相手は後者の水準。"
     "地域の被覆は別枠で、CDI 台帳はカリフォルニア分のみ。全国指数には他州分の組み立てが別途必要 (州別シェアは NAIC 統計で公開、No.34)。"),
   "added_info": ("検証した範囲: (i) 一次資料で台帳の材料の存在と範囲を確認した。CA DOI の Rate Filing Approvals ページで、"
     "Approval/Closed List が Excel で公開され、年末リスト 2019〜2025 + YTD 2026、年次リスト 2000〜2018 が揃う (1995〜2001年4月分は請求で入手可)。"
     "2018年2月の承認リスト (CDI 公開) の列は File #・Company Name・Line Type・Line Code・Program・Type・% Rate Chng Req.・% Rate Chng Appvd.・Status・Action Date で、個人自動車の RATE filing が会社別に並ぶ。"
     "(ii) 誤差被覆と項目構造の診断 (本スクリプトの数値)。fr_auto は lag1 自己相関 0.34、|MoM|>=2pp の月が 21.8%。"
     "ただし最大の段差は 2020年のコロナ期 (2020-07 +9.3pp、2020-05 -8.9pp 等) に集中し、料金改定とは別の要因を含む。"
     "B0/B1 本体は適用日の抽出後に改めて事前固定する。"),
   "first_release_gap": ("承認リストには適用日がない (載るのは認可の Action Date まで)。適用日は filing 本体の rate/rule schedule にある requested effective date で、"
     "WARFF (紙 filing 1998年〜、SERFF 分は 2009-07-29〜) または SERFF Filing Access での個別抽出が必要になる。"
     "requested effective date と実際の適用開始のずれ、適用開始から BLS 標本の更新サイクルへ滲み出す速度、認可率 (プログラム平均) と BLS 固定条件の個別保険料の変化率の対応は、いずれも未観測。")},
  "sources_checked": ["CA DOI Rate Filing Approvals ページ (insurance.ca.gov、2026-11-16 閲覧)",
                      "CA DOI Approval List Feb 2018 (列構成と個人自動車 filing の実例)",
                      "CDI の filing 公開制度 (Prop 103 / Ins. Code 1861.07、WARFF・SERFF Filing Access の範囲)"],
  "missing": "全州・全期間を同じ精度で復元できるかは未確認 (確認できたのは CA の制度と公開範囲のみ)。適用日のバルク抽出は未実施で、会社×年の filing 文書の抽出作業が残る。"},
 {"no": 32, "title": "新規契約と更新契約の適用差", "verdict": "C",
  "verdict_label": "取得不可・保留 (仕組みは確認、バルク復元は未確認)",
  "sheet": {
   "state": "同じ認可改定でも、適用が新規契約だけに先行する月か、更新契約にも同時に広がる月かを区別する。BLS 標本の価格が動くのは主に更新側なので、この差は当月の反映量を直接変える。",
   "coverage": "No.31 と同じ項目天井の内側 (新規/更新の内訳は、その天井をどう使うかの配分情報)。単独の被覆は定義しない。",
   "added_info": ("確認したこと: SERFF の filing 様式では rate/rule schedule に新規・更新別の effective date が分かれて記載されるのが通常で、"
     "CA の filing は WARFF / SERFF Filing Access で公開閲覧できる。不足: 新規/更新別の適用日を会社×年でバルクに復元できるかは未確認。"
     "個別 filing の抽出が前提となり、No.31 の台帳化の後段作業としてに従属する。"),
   "first_release_gap": "filing の新規/更新の区分と、BLS が標本契約 (新規・継続の混合) をどう観測するかの対応自体が未観測。更新側の適用日が分かっても、標本の更新月分布への換算が残る。"},
  "sources_checked": ["SERFF filing の様式 (rate/rule schedule の effective date 欄、新規・更新別)"],
  "missing": "新規/更新別適用日のバルク抽出可能性。No.31 台帳の構築が前提。"},
 {"no": 33, "title": "固定条件の保険料見積", "verdict": "B",
  "verdict_label": "フォワード専用 (固定条件見積パネルの収集)",
  "sheet": {
   "state": "平均保険料の変化が、補償内容・免責・条件の変更によるものか、同一条件の純粋な値上げかを区別する。BLS の測定 (条件固定) に最も近い観測を作る案。",
   "coverage": "項目天井は No.31 と共通。ただしオンライン見積は新規契約向けで、BLS の継続標本とは対象がずれるため、実現できる被覆は天井より小さい見込み。",
   "added_info": ("過去の見積は保存されておらず過去検証は不可。フォワード収集仕様: 固定プロファイル (運転者年齢・性別・車種・年式・年間走行距離・免責額・補償上限・住所地域を固定) で、"
     "複数地域 (少なくとも CA・TX・FL・NY) × 主要5社の見積を月次に取得し、見積額・提示条件・取得日時を台帳化する。"
     "見積経路が個人情報の入力を要求する場合はその経路を使わず、取得可能な経路だけに限る。改定の適用月は見積の段差として観測する。"),
   "first_release_gap": "見積は新規・代表プロファイルの価格で、BLS の固定標本 (既存契約の更新価格を含む) との対応は未観測。見積エンジンの条件変更 (割引の見せ方等) も価格変化に混入しうる。"},
  "sources_checked": ["(一次資料の新規確認なし。収集設計のみ)"],
  "missing": "各社の見積経路が固定プロファイルで継続取得できるかの実地確認。"},
 {"no": 34, "title": "改定の地域・会社への広がり", "verdict": "C",
  "verdict_label": "取得不可・保留 (材料は公開、拘束条件は No.31 の適用日抽出)",
  "sheet": {
   "state": "大きな値上げが一部会社だけの月か、市場の大半に及ぶ月かを区別する。平均改定率が同じでも、広がりが違えば全国指数への効き方は違う。",
   "coverage": "No.31 の台帳を NAIC の州別・会社別市場シェアで加重すれば「広がり」を月次化できる。被覆の上限は No.31 の項目天井と同じ。",
   "added_info": ("確認したこと: 材料は両方とも公開されている (CDI 承認リスト、NAIC の市場シェア統計)。"
     "不足: 拘束条件は No.31 と同じ適用日の抽出であり、台帳が未構築の現時点では集計する対象がない。"
     "台帳ができれば集計自体は機械的で追加コストは小さい。"),
   "first_release_gap": "市場シェアは年次・保険料ベースで、BLS 標本の会社構成とは一致しない。年次シェアを月次に使う近似と、会社別改定率から固定条件価格への換算が未観測として残る。"},
  "sources_checked": ["CA DOI 承認リスト (No.31 と同一)", "NAIC 市場シェア統計の公開範囲"],
  "missing": "No.31 台帳の構築が前提。シェア統計の州別粒度での継続入手は未実施。"},
 {"no": 35, "title": "割引条件・料率係数の変更", "verdict": "C",
  "verdict_label": "取得不可・保留 (存在は追えるが中身は非構造化)",
  "sheet": {
   "state": "基本料率は同じでも、割引条件や料率係数の変更で、固定条件の契約者の支払額が変わる月かを区別する。",
   "coverage": "No.31 の項目天井の内側。料率表本体の改定 (No.31) が捉える部分と重なり、独立の被覆は定義しない。",
   "added_info": ("確認したこと: CDI 承認リストには RATE 以外に RULE CHANGE・CLASS PLAN の filing が % Rate Chng 0 で並んでおり、"
     "料率以外の変更の発生自体はリストで追える。不足: 割引・係数の中身は filing 文書内の非構造化情報で、"
     "固定条件の支払額への換算には個別抽出と再計算が要る。フォワード側では No.33 の見積パネルが支払額として間接的に捉えるのみ。"),
   "first_release_gap": "どの割引・係数が BLS の固定条件の契約者に実際に適用されるかは filing からだけでは決まらず、未観測。"},
  "sources_checked": ["CA DOI Approval List Feb 2018 (RULE CHANGE / CLASS PLAN の記載例)"],
  "missing": "割引・係数変更の構造化抽出の可否。会社を絞った試行抽出が次の確認事項。"},
 {"no": 36, "title": "Medicare診療報酬の適用", "verdict": "C",
  "verdict_label": "取得不可・保留 (公定価格は公開、項目系列と代表性が未検証)",
  "sheet": {
   "state": "年初等の Medicare 診療報酬改定が、当月の CPI 医療サービス価格に届く月か、民間契約価格は動かない月かを区別する。",
   "coverage": ("計算できなかった。医療サービス項目の初回値系列 (fr_medcare 相当) が月別誤差表に未構築で、項目サプライズと e27 の対応を測れない。"
     "医療サービスはコア内の大きな項目だが、Medicare は支払者の一部にすぎず、公定価格の改定幅をそのまま被覆に使えない。"),
   "added_info": ("確認したこと: CMS Physician Fee Schedule は公開され、改定は年次・原則1月1日適用 (conversion factor と RVU の改定)。"
     "不足: (i) 医療サービス項目の初回値系列の構築、(ii) BLS が観測する受取額 (複数支払者の混合) に対する Medicare 価格の代表性の検証、の2点が先に要る。"),
   "first_release_gap": "公定価格 → 実際の受取額 → BLS の初回 SA 値の対応が全面的に未観測。公開料金表の数字と CPI 対象の受取額を同一視しない。"},
  "sources_checked": ["CMS Physician Fee Schedule の公開と年次改定 (1月1日適用) の制度"],
  "missing": "医療サービス項目の初回値系列。Medicare 改定の民間価格への波及の実測。"},
 {"no": 37, "title": "病院の保険者別契約価格", "verdict": "B",
  "verdict_label": "フォワード専用 (病院 MRF の継続保存)",
  "sheet": {
   "state": "病院の標準料金 (chargemaster) だけが変わった月か、保険者との契約価格も変わった月かを区別する。",
   "coverage": "病院サービスは医療サービスの一部。項目系列が未構築のため e27 に対する被覆は未計算。MRF は病院単位のデータで、CPI の標本構成への集計方法も未定。",
   "added_info": ("確認したこと: 病院の機械可読ファイル (MRF) は 2021-01-01 から保険者別交渉価格を含む形で公開され、更新は少なくとも年1回。"
     "ただし過去版は各病院のサイトで上書きされ、CMS は過去版を保存しないため、過去の系統的な復元はできない。"
     "フォワード収集仕様: 固定した病院集合 (大規模システム 20〜30施設) × 固定した処置・サービスコード × 主要保険者について、月次に MRF を保存し、ファイルのハッシュと取得日時を記録する。"
     "交渉価格が料金への率で表される場合は実額化せず、その旨を記録する。ファイル更新と価格発効は分けて記録する。"),
   "first_release_gap": "MRF の交渉価格は定義が病院ごとに揺れ、実際の受取額・出来高加重の価格とは異なる。BLS の観測 (固定した診療に対する受取額) への対応は未観測。"},
  "sources_checked": ["CMS Hospital Price Transparency (45 CFR Part 180): 2021年施行、保険者別交渉価格、少なくとも年1回更新"],
  "missing": "過去版 MRF のアーカイブは公開範囲では存在しない (第三者の有料収集は範囲外)。"},
 {"no": 38, "title": "診療所の契約改定の広がり", "verdict": "B",
  "verdict_label": "フォワード専用 (TiC MRF の部分抽出・継続保存)",
  "sheet": {
   "state": "一部の医療機関だけの契約改定か、プランのネットワーク全体へ広がる改定かを区別する。診療所を含む全 care setting が対象で、No.37 より範囲が広い。",
   "coverage": "医療サービス項目の系列が未構築のため未計算。被覆の考え方は No.37 と同じで、対象範囲は TiC の方が広い。",
   "added_info": ("確認したこと: Transparency in Coverage の in-network rate ファイルは 2022-07-01 から月次公開 (2026年10月の改正で 2027年3月から四半期化の予定)。"
     "過去版はプラン側で上書きされ復元できない。フォワード収集仕様: 大手プラン 2〜3社に絞り、固定した CPT コード集合 (初診・再診・主要検査など 20コード程度) × "
     "固定した提供者集合について、月次の index から該当部分だけを抽出して保存する (全ファイルは巨大なため全量保存はしない)。改定月を提供者×コード単位で台帳化する。"),
   "first_release_gap": "TiC の掲載価格には、提供者が実際には行わないサービスとの組み合わせまで含まれる場合があり、実際の取引価格・出来高とは対応しない。BLS の受取額への対応は未観測。"},
  "sources_checked": ["Transparency in Coverage Rule: in-network rates の月次公開 (2022-07-01 施行)、2026年改正 (四半期化・network 単位)"],
  "missing": "過去版の復元は不可。抽出パイプラインの実装と対象プランの index 形式の確認が次の作業。"},
 {"no": 39, "title": "後発医薬品の実販売開始", "verdict": "B",
  "verdict_label": "フォワード専用 (FDA 承認監視 + NADAC 週次保存)。過去の系統的復元は不可",
  "sheet": {
   "state": "後発品が「承認された」段階の月か、実際に薬局で購入可能になり価格競争が始まった月かを区別する。",
   "coverage": "処方薬はコア財の小項目で、月別誤差表に項目系列がないため e27 に対する被覆は未計算。出来事は散発的で、効く月は限られる。",
   "added_info": ("確認したこと: FDA の承認情報は公開されている (Orange Book。CGT 承認リストには一部製品に First Marketing Date の記載があるが、全 first generic を覆わない)。"
     "NADAC は CMS が週次で公開し、後発品の参入は販売者数と取得価格の動きとして観測できる (2026年の dapagliflozin では、承認の約1週間後に2番目の販売者が現れ、販売者数が増えた時点で価格が再設定された)。"
     "フォワード収集仕様: FDA の first generic 承認を監視し、対象成分について NADAC 週次ファイルを保存する。"
     "「実販売開始月」は、後発 NDC が NADAC に初めて現れた月 (補助条件: 販売者数 2以上、または価格の段差の発生) として事前に定義して台帳化する。"),
   "first_release_gap": "NADAC は薬局の取得価格で、CPI が観測する小売取引価格 (マージン込み) ではない。承認 → 市場参入 → 小売価格への反映のラグと減衰は未観測。"},
  "sources_checked": ["FDA CGT Approvals List (First Marketing Date の記載範囲)", "CMS NADAC (data.medicaid.gov、週次)"],
  "missing": "過去の実販売開始日を全製品について系統的に復元する公開台帳はない。"},
 {"no": 40, "title": "医療保険の対象範囲・給付構成", "verdict": "D",
  "verdict_label": "既存検証と重複 (第46〜57弾)。残る未検証は対象範囲の対応のみ",
  "sheet": {
   "state": "4月・10月の更新で、BLS の計算に届く範囲 (対象保険・給付構成) が既存再構成の前提とずれている月かを区別する。",
   "coverage": (f"本バッチの補助診断 (月別誤差表): 医療保険サプライズ (fr_health − 第43弾ベースライン) の二乗和の {H['surprise_sse_share_in_update_months']*100:.1f}% が"
     f"更新月 (n={H['n_update_months']}: 毎年10月 + 2024年以降の4月) に集中し、更新月の corr(e27, サプライズ) は {H['corr_e27_surprise_update']:.2f}、非更新月は {H['corr_e27_surprise_nonupdate']:.2f}。"
     f"全体では corr {R['health_surprise_w43base']['corr']:.3f}・被覆上限 {R['health_surprise_w43base']['ceiling_share_of_resid_var']*100:.1f}%。"
     "誤差との対応は更新窓に局在しており、範囲・構成の不一致が効くならまず更新窓という P2 の前提と整合する (n=9 の診断)。"),
   "added_info": ("既存検証: 第46〜57弾 (NAIC の締切前ゲート通過 EXP2-0147、BLS 公式式 L_H での再構成と移行窓の再現 EXP2-0164〜0166、"
     "財務入力の版だけの差し替え EXP2-0170〜0172、単純加算方式の不発 EXP2-0173〜0175)。結論は改訂5の文言のまま: "
     "「現行の再構成と単純加算方式では改善を確認できず、採用見送り。対象範囲・医療価格因子・差分による統合は未検証」。"
     "本バッチで新たに計算したのは上記の更新窓への局在の診断のみで、再構成の再実行はしていない。"),
   "first_release_gap": ("NAIC の A&H 統計の対象範囲と BLS が医療保険指数に使う範囲の対応は、第46〜57弾を通じて未確認のまま (改訂5の残課題)。"
     "給付別の医療価格因子の対応も未観測。本案で唯一残る未検証部分であり、検証には BLS の手法資料と NAIC 明細の突合が要る。")},
  "sources_checked": ["exp2_registry.json の EXP2-0147 / 0164〜0166 / 0170〜0175 の verdict", "改訂3〜5の記録 (PHASE2.md、編集はしていない)"],
  "missing": "NAIC↔BLS の対象範囲対応の突合 (未着手)。DMHC・A&H レポートの取得可否も EXP2-0147 時点で未確認のまま。"},
]

batch = {
 "batch": "ideas50 / 自動車保険・医療 (No.31-40)",
 "date": "2026-11-16",
 "status": "全て診断扱い。本バッチは PHASE2.md / exp2_registry.json に未登録 (ideas50 仕分け)。",
 "computed": R,
 "verdict_counts": {v: sum(1 for i in ideas if i["verdict"] == v) for v in "ABCD"},
 "ideas": ideas,
}
with open(os.path.join(OUT, "batch_insmed.json"), "w") as f:
    json.dump(batch, f, ensure_ascii=False, indent=1, default=str)

lines = ["# ideas50 バッチ: 自動車保険・医療 (No.31〜40)", "",
         "全て診断扱い。数値は run_p2_ideas_insmed.py の実計算と 2026-11-16 の一次資料確認に基づく。", "",
         "| No. | 案 | 判定 | 要点 |", "|---|---|---|---|"]
short = {
 31: "承認リスト (認可率・認可日) は 2000年〜バルク復元可と確認。適用日はリストになく filing 本体からの抽出が残る。被覆上限は基準依存で 0.1%〜16.3%。",
 32: "新規/更新別の適用日は filing 様式に存在。バルク復元は未確認で No.31 の後段。",
 33: "過去検証は不可。固定プロファイル見積の月次収集仕様を提示。",
 34: "台帳 × NAIC シェアの集計は材料が公開。拘束条件は No.31 の適用日抽出。",
 35: "RULE CHANGE / CLASS PLAN として存在は追えるが中身は非構造化。保留。",
 36: "PFS は公開・年次 1/1 適用。医療サービス項目の初回値系列がなく被覆を計算できない。",
 37: "病院 MRF は 2021年〜公開だが過去版は上書きされ復元不可。月次保存の収集仕様を提示。",
 38: "TiC MRF は月次公開・過去版は復元不可。固定 CPT×提供者×プランの部分抽出仕様を提示。",
 39: "承認は公開、実販売開始は NADAC 週次で代理観測できる。過去の系統的台帳はない。",
 40: "第46〜57弾と重複。補助診断では医療保険サプライズの二乗和の70%が更新月に集中。残る未検証は NAIC↔BLS の範囲対応のみ。",
}
for i in ideas:
    lines.append(f"| {i['no']} | {i['title']} | {i['verdict']} | {short[i['no']]} |")
lines += ["", "## 主要な実計算 (OOS 78か月、0027 残差 e27 の二乗和 = %.4f)" % SSE,
          f"- 自動車保険: RI は CPI-U の約2.82% (2025年)、コア内換算で約3.6% (医療保険の約1.1%とは別の規模)。",
          f"- 項目サプライズ (avg12基準、n={A['n']}): corr {A['corr']:.3f}、暗黙の重み {A['slope_implied_weight']:.3f}、被覆上限 {A['ceiling_share_of_resid_var']*100:.1f}%。",
          f"- 項目サプライズ (第45弾モデル基準、n={W['n']}): corr {W['corr']:.3f}、被覆上限 {W['ceiling_share_of_resid_var']*100:.1f}%。基準で結論が変わること自体が改訂15の論点。",
          f"- 医療保険サプライズ: 更新月 (n={H['n_update_months']}) に二乗和の {H['surprise_sse_share_in_update_months']*100:.1f}% が集中、corr は更新月 {H['corr_e27_surprise_update']:.2f} vs 非更新月 {H['corr_e27_surprise_nonupdate']:.2f}。",
          "", "詳細な4点シートは batch_insmed.json を参照。"]
with open(os.path.join(OUT, "batch_insmed_notes.md"), "w") as f:
    f.write("\n".join(lines) + "\n")
print("WROTE batch_insmed.json / batch_insmed_notes.md; verdicts:",
      {v: sum(1 for i in ideas if i['verdict'] == v) for v in 'ABCD'})
