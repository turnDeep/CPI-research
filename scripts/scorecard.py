"""副指標（追従系）の計算とキャッシュ（2026-11-13 本人指示で README 併記）。
選定ルール・候補判定には使わない、表示専用の指標。

定義（analyze_scorecard.py の試行と同一、結果を見る前に固定したもの）:
- onset月: |y - y_prev| >= 0.3 の月。onset_rmse / onset_bias / onset_dir
- big月: |y| >= 0.5 の月。tracking_big = mean((pred - mean(y)) / (y - mean(y)))
- var_ratio: std(pred)/std(y)（1未満は圧縮）
- bias_2021: 2021年の mean(pred - y)
- rmse_ratio: RMSE / 同一月集合のナイーブRMSE
再計算した RMSE が results.json の公表値と 0.002 以上ずれる実験は
（旧パネル時代など）副指標を出さず None をキャッシュする。
キャッシュ: loop/scorecard_cache.json（キー "EXP-XXXX|target"）
"""
import json, os
import numpy as np

BASE = os.path.dirname(os.path.abspath(__file__))
CACHE_PATH = os.path.join(BASE, "loop", "scorecard_cache.json")


def _load_cache():
    if os.path.isfile(CACHE_PATH):
        try:
            return json.load(open(CACHE_PATH))
        except Exception:
            return {}
    return {}


def _save_cache(cache):
    tmp = CACHE_PATH + ".tmp"
    with open(tmp, "w") as f:
        json.dump(cache, f)
    os.replace(tmp, CACHE_PATH)


def _compute(result, tname):
    import engine
    feats = engine.features_for(result["feature_set"])
    build, _ = engine.MODELS[result["model"]]
    tcol = engine.TARGETS[tname]
    _, df = engine.window_metrics(feats, build, result["targets"][tname]["best_params"],
                                  engine.OOS_START, "2026-10-01", tcol,
                                  **(result.get("train_opts") or {}))
    d = df.set_index("origin")
    y, p, yp = d["y"].values, d["pred"].values, d["y_prev"].values
    ok = np.isfinite(y) & np.isfinite(p) & np.isfinite(yp)
    y, p, yp, idx = y[ok], p[ok], yp[ok], d.index[ok]
    rmse = float(np.sqrt(((p - y) ** 2).mean()))
    if abs(rmse - result["targets"][tname]["oos"]["rmse"]) > 0.002:
        return None  # 公表値と再現しない（旧パネル等）→ 副指標は出さない
    nrmse = float(np.sqrt(((yp - y) ** 2).mean()))
    onset = np.abs(y - yp) >= 0.3
    big = np.abs(y) >= 0.5
    ybar = y.mean()
    y21 = (idx >= "2021-01-01") & (idx <= "2021-12-01")
    return {
        "rmse_ratio": rmse / nrmse,
        "var_ratio": float(p.std() / y.std()),
        "n_onset": int(onset.sum()),
        "onset_rmse": float(np.sqrt(((p[onset] - y[onset]) ** 2).mean())) if onset.sum() else None,
        "onset_bias": float((p[onset] - y[onset]).mean()) if onset.sum() else None,
        "onset_dir": float((np.sign(p[onset] - yp[onset]) == np.sign(y[onset] - yp[onset])).mean()) if onset.sum() else None,
        "naive_onset_rmse": float(np.sqrt(((yp[onset] - y[onset]) ** 2).mean())) if onset.sum() else None,
        "n_big": int(big.sum()),
        "tracking_big": float(((p[big] - ybar) / (y[big] - ybar)).mean()) if big.sum() else None,
        "naive_tracking_big": float(((yp[big] - ybar) / (y[big] - ybar)).mean()) if big.sum() else None,
        "bias_2021": float((p[y21] - y[y21]).mean()) if y21.sum() else None,
    }


def metrics_for(result, tname):
    """候補実験の副指標を返す（キャッシュ優先）。再現しない実験は None。"""
    key = f"{result['exp_id']}|{tname}"
    cache = _load_cache()
    if key in cache:
        return cache[key]
    m = _compute(result, tname)
    cache[key] = m
    _save_cache(cache)
    return m
