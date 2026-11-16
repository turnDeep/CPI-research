# 前方収集仕様 (第81弾、2026-11-16 固定、EXP2-0231)
第80弾で取得可能と確認した4系の収集仕様。条件は変更しない。欠測は欠測として理由つきで記録し、補完しない。過去行は編集しない (追記のみ)。

## 1. 航空パネル (No.11)
- 経路: Google Flights。通貨は USD に設定して記録する。
- 路線 (固定10): JFK-LAX, LAX-ORD, ATL-DFW, DFW-DEN, DEN-PHX, SEA-SFO, BOS-MIA, ORD-LGA, IAH-DAL, LAS-LAX
- 条件: 毎週火曜に収集。出発日 = 収集日 + 21日 (火曜)、帰国日 = +23日 (木曜)。往復、エコノミー、大人1名。
- 記録: 往復合計 (税・必須手数料込み)、航空会社・便名・時刻、直行/経由、運賃種別 (ベーシックエコノミー等の制限運賃かどうか)、手荷物条件、取得日時。パネル価格の主系列は、識別できる範囲で制限運賃を除いた最安とし、制限運賃が最安の場合はそれも併記する (改訂23)。
- ファイル: airfare_panel.csv

## 2. 宿泊パネル (No.16)
- 経路: 施設の公式サイトを正とする (第80弾: Booking.com は当該日程で表示なしだった)。
- 施設 (固定30、ID順): P01 Hilton New York Midtown / P02 New York Marriott Marquis / P03 Hyatt Grand Central New York / P04 Holiday Inn Manhattan 6th Avenue Chelsea / P05 Hilton Chicago / P06 Chicago Marriott Downtown Magnificent Mile / P07 Hyatt Regency Chicago / P08 Hampton Inn Chicago Downtown N Loop / P09 The Westin Bonaventure Los Angeles / P10 Hilton Los Angeles Airport / P11 Courtyard Los Angeles LAX Century Boulevard / P12 Sheraton Grand Los Angeles / P13 Hilton Anatole (Dallas) / P14 Dallas Marriott Downtown / P15 Hyatt Regency Dallas / P16 La Quinta Inn by Wyndham Dallas Downtown / P17 Hilton Orlando Lake Buena Vista / P18 Orlando World Center Marriott / P19 Hyatt Regency Orlando / P20 Rosen Inn at Pointe Orlando / P21 Bellagio Las Vegas / P22 Caesars Palace Las Vegas / P23 MGM Grand Las Vegas / P24 Circus Circus Las Vegas / P25 Hilton Denver City Center / P26 Hyatt Regency Denver at Colorado Convention Center / P27 Sheraton Denver Downtown / P28 Hampton Inn and Suites Denver Downtown Convention Center / P29 Hilton Miami Downtown / P30 Miami Marriott Biscayne Bay
- 条件: 毎週火曜に収集。チェックイン = 収集日 + 21日 (火曜)、1泊と2泊の両方、大人2名1室、スタンダードキング (1 King Bed)、返金可レートを基本とする。
- 記録: 室料のみ価格、必須料金、税・政府課金、総額を分離して記録する (公式サイトで分離表示される範囲で)。施設の退出・条件変更は理由つきで記録し、黙って差し替えない。
- ファイル: lodging_panel.csv (1泊・2泊で1行ずつ)

## 3. Zillow 特典掲載率 (No.3)
- 経路: Zillow の月次 Rent Report 記事 (全国値)。毎月15日に最新記事を確認する。
- 記録: 対象月、特典掲載率 (%)、記事タイトル・URL・公開日時。対象月の値は、その対象月の翌月以降の origin でのみ使用する (公開が締切後になるため)。過去記事での埋め戻しはしない。
- ファイル: zillow_concessions.csv

## 4. 自動車保険 前方台帳 (No.31 の前方版)
- 経路: SERFF Filing Access (OH) と WARFF/CA SERFF (CA)、ブラウザ経由。毎月16日に前回確認以降の新規届出を確認する。
- 範囲: GEICO・Progressive・State Farm・Allstate、個人自動車 (PPA と関連 subtype)、Rate 系。
- 記録: 第72弾台帳と同じ列に加え、取得日時を記録する。改定率 (pct_overall) と保険料ベース (premium_usd、届出資料に記載がある場合) を必ず同時記録し、前方系列は exposure 加重 (保険料ドル額) で定義する (単位の混在はしない)。
- ファイル: serff_forward_ledger.csv (第72弾の serff_ledger_full.csv は凍結し、混ぜない)

## 評価の置き方 (データが貯まってから、別途事前固定する)
- 12か月分が貯まった時点 (≈2027-11) を最初の判定点とする。航空・宿泊は月次のパネル指数 (固定条件価格の前月比) を作り、項目 B0 (第43弾の項目モデル仕様) に対する B1 の差分で測り、コア統合は改訂11 §5 の差分形式 (d = B1-B0、係数は過去残差のみ、欠測月 z=0、共通月と全月の両評価) で判定する。
- Zillow 特典と自動車保険前方台帳も同じ差分形式で判定する。過去 OOS での再分類・係数探索には使わない (改訂22)。
