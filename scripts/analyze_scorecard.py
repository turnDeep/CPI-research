"""副指標スコアカード（試行・2026-11-13 本人指示「お試しでやってみて」）。
選定ルール・config・evaluator は変更しない。OOS予測を再計算し、RMSEに加えて
「追従」の副指標を併記するだけの診断レポート。

副指標の定義（結果を見る前に固定）:
- onset月: |y - y_prev| >= 0.3 の月（ナイーブからのサプライズが大きい月）
  onset_RMSE / onset_bias / onset_dir（pred-y_prev と y-y_prev の符号一致率）
- big月: |y| >= 0.5 の月。追従率 = mean((pred - mean(y)) / (y - mean(y)))（analyze_tracking.py と同一）
- 分散比: std(pred)/std(y)（1未満=圧縮）
- 2021バイアス: 2021年の mean(pred - y)
- RMSE比: RMSE / 同一月集合でのナイーブRMSE（RMSSE相当）
使い方: python analyze_scorecard.py [EXP-... ...]（省略時は主要実験セット）
"""
import json, sys
import numpy as np, pandas as pd
import engine

DEFAULT_EXPS = ['EXP-0044', 'EXP-0180', 'EXP-0194', 'EXP-0195',
                'EXP-0203', 'EXP-0207', 'EXP-0213', 'EXP-0216', 'EXP-0217']
CACHE = {t: f'/home/hatch/workspace/cpi-graphs/scorecard_preds_{t}.csv' for t in ('headline', 'core')}

def oos_preds(exp_id):
    r = json.load(open(f'experiments/{exp_id}/results.json'))
    feats = engine.features_for(r['feature_set'])
    spec = engine.STRATEGIES[r['strategy']]
    opts = spec[2] if len(spec) > 2 else {}
    build, _ = engine.MODELS[r['model']]
    out = {}
    for tname, tcol in engine.TARGETS.items():
        bp = r['targets'][tname]['best_params']
        _, df = engine.window_metrics(feats, build, bp, engine.OOS_START, '2026-10-01', tcol, **opts)
        out[tname] = df.set_index('origin')
    return r, out

def metrics(d):
    y, p, yp = d['y'].values, d['pred'].values, d['y_prev'].values
    ok = np.isfinite(y) & np.isfinite(p) & np.isfinite(yp)
    y, p, yp = y[ok], p[ok], yp[ok]
    idx = d.index[ok]
    rmse = float(np.sqrt(((p - y) ** 2).mean()))
    nrmse = float(np.sqrt(((yp - y) ** 2).mean()))
    onset = np.abs(y - yp) >= 0.3
    big = np.abs(y) >= 0.5
    ybar = y.mean()
    tr = float(((p[big] - ybar) / (y[big] - ybar)).mean()) if big.sum() else np.nan
    y21 = (idx >= '2021-01-01') & (idx <= '2021-12-01')
    return {
        'n': int(len(y)), 'rmse': rmse, 'rmse_ratio': rmse / nrmse,
        'dir_acc': float((np.sign(p - yp) == np.sign(y - yp)).mean()),
        'var_ratio': float(p.std() / y.std()),
        'n_onset': int(onset.sum()),
        'onset_rmse': float(np.sqrt(((p[onset] - y[onset]) ** 2).mean())) if onset.sum() else np.nan,
        'onset_bias': float((p[onset] - y[onset]).mean()) if onset.sum() else np.nan,
        'onset_dir': float((np.sign(p[onset] - yp[onset]) == np.sign(y[onset] - yp[onset])).mean()) if onset.sum() else np.nan,
        'n_big': int(big.sum()), 'tracking_big': tr,
        'bias_2021': float((p[y21] - y[y21]).mean()) if y21.sum() else np.nan,
    }

exps = sys.argv[1:] or DEFAULT_EXPS
rows = []
for exp_id in exps:
    try:
        r, out = oos_preds(exp_id)
    except Exception as e:
        print(f'{exp_id} skip: {e}'); continue
    for tname in ('headline', 'core'):
        m = metrics(out[tname])
        ref = r['targets'][tname]['oos']['rmse']
        m.update({'exp': exp_id, 'target': tname, 'strategy': r['strategy'],
                  'rmse_reported': ref, 'rmse_check': abs(m['rmse'] - ref)})
        rows.append(m)
        # 予測キャッシュ（次回以降の再計算を避ける）
        try:
            cur = pd.read_csv(CACHE[tname], index_col=0, parse_dates=True)
        except Exception:
            cur = pd.DataFrame({'actual': out[tname]['y'], 'y_prev': out[tname]['y_prev']})
        cur[f'{exp_id}'] = out[tname]['pred'].reindex(cur.index)
        cur.to_csv(CACHE[tname])
    print(f'{exp_id} done', flush=True)

sc = pd.DataFrame(rows)
sc.to_csv('scorecard_trial.csv', index=False)
for tname in ('headline', 'core'):
    s = sc[sc['target'] == tname].sort_values('rmse')
    print(f'\n===== SCORECARD [{tname}] （RMSE順） =====')
    cols = ['exp', 'rmse', 'rmse_ratio', 'onset_rmse', 'onset_bias', 'onset_dir', 'tracking_big', 'var_ratio', 'bias_2021', 'dir_acc']
    print(s[cols].to_string(index=False, float_format=lambda v: f'{v:.3f}'))
    s2 = sc[sc['target'] == tname].sort_values('onset_rmse')
    print(f'--- [{tname}] onset_RMSE順 ---')
    print(s2[['exp', 'onset_rmse', 'rmse', 'tracking_big']].to_string(index=False, float_format=lambda v: f'{v:.3f}'))
print('\nmax |rmse - reported| =', sc['rmse_check'].max())
