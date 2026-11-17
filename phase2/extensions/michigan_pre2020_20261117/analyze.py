"""EXP2-0236: only extend training history; fail closed without verified DEV predictions.
Run: python analyze.py --dev /path/pred_W8_claims_v_core_dev.parquet
CSV input with origin (target month), y, pred, y_prev is also accepted.
"""
import argparse,json,pathlib,hashlib
import numpy as np
import pandas as pd
from scipy.stats import ttest_1samp
ROOT=pathlib.Path(__file__).resolve().parent
P2=ROOT.parents[1]
OLD=P2/'extensions/michigan_asof_20261117'
def metrics(d,z):
    e=d.e27.to_numpy();z=np.asarray(z);loss=(e-z)**2-e**2
    tt=ttest_1samp(loss,0)
    out=dict(n=len(d),baseline_rmse=float(np.sqrt(np.mean(e**2))),corrected_rmse=float(np.sqrt(np.mean((e-z)**2))),delta_mse=float(np.mean(loss)),mean_z2=float(np.mean(z*z)),minus2_mean_ez=float(-2*np.mean(e*z)),paired_t=float(tt.statistic),paired_p=float(tt.pvalue))
    assert abs(out['delta_mse']-out['mean_z2']-out['minus2_mean_ez'])<1e-12
    return out
def predict(oos,seed):
    history=seed.copy();rows=[]
    for r in oos.itertuples():
        tr=history[(history.month<r.month)&(history.cpi_release_date<r.origin_date)&history.gate_ok]
        assert (tr.month<r.month).all() and (tr.cpi_release_date<r.origin_date).all()
        b=float(np.dot(tr.x,tr.e27)/np.dot(tr.x,tr.x)) if len(tr)>=24 else 0.
        z=b*r.x if r.gate_ok and len(tr)>=24 else 0.
        rows.append(dict(month=r.month,beta=b,z=z,train_n=len(tr),train_dev_n=int((tr.month<pd.Timestamp('2020-01-01')).sum()),active=bool(r.gate_ok and len(tr)>=24)))
        history=pd.concat([history,oos[oos.month==r.month]],ignore_index=True)
    return pd.DataFrame(rows)
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--dev',type=pathlib.Path);args=ap.parse_args()
    raw=json.loads((ROOT/'release_snapshots.json').read_text())['release_records']
    parsed=[r for r in raw if r['status']=='parsed']
    cal=pd.read_csv(P2/'release_dates2.csv');cal['month']=pd.to_datetime(cal.month)
    cal['origin_date']=pd.to_datetime(cal.origin_date)
    # Use verified BLS dates in DEV; do not replace with ALFRED appearance dates.
    cal['cpi_release_date']=pd.to_datetime(cal.cpi_bls)
    audit=pd.DataFrame(parsed);audit['month']=pd.to_datetime(audit.observation_date)+pd.offsets.MonthBegin(1)
    audit=audit.merge(cal[['month','origin_date','cpi_release_date']],on='month',validate='one_to_one')
    audit['gate_ok']=pd.to_datetime(audit.conservative_available_date)<audit.origin_date
    audit['margin_days']=(audit.origin_date-pd.to_datetime(audit.conservative_available_date)).dt.days
    audit.to_csv(ROOT/'dev_observation_audit.csv',index=False,date_format='%Y-%m-%d')
    met=pd.read_csv(OLD/'targets_snapshot.csv',parse_dates=['month','origin_date','cpi_release_date'])
    oos=met[met.in_oos78].sort_values('month').copy();assert len(oos)==78
    snaps={r['observation_date']:r for r in json.loads((OLD/'release_snapshots.json').read_text())['release_records']}
    oos['x']=[snaps[(t-pd.offsets.MonthBegin(1)).strftime('%Y-%m-%d')]['x'] for t in oos.month]
    oos['gate_ok']=[pd.Timestamp(snaps[(t-pd.offsets.MonthBegin(1)).strftime('%Y-%m-%d')]['conservative_available_date'])<o for t,o in zip(oos.month,oos.origin_date)]
    assert abs(np.sqrt(np.mean(oos.e27**2))-.1497227502092502)<1e-12
    eq=predict(oos,oos.iloc[:0]);ctrl=pd.read_csv(OLD/'monthly_predictions.csv')
    ctrl['month']=pd.to_datetime(ctrl.month)
    eq=eq.merge(ctrl[['month','z']],on='month',suffixes=('','_saved'),validate='one_to_one')
    diff=float(np.max(np.abs(eq.z-eq.z_saved)));assert diff<1e-12
    result=dict(experiment='EXP2-0236',diagnostic=True,status='BLOCKED_MISSING_DEV_PREDICTIONS',reports_requested=144,reports_parsed=len(parsed),eligible_dev_observations=int(audit.gate_ok.sum()),control_max_abs_diff=diff,baseline_rmse=float(np.sqrt(np.mean(oos.e27**2))),treatment_results=None)
    if args.dev is None or not args.dev.exists():
        result['missing']='pred_W8_claims_v_core_dev.parquet (144 monthly rows, origin,y,pred,y_prev); baseline model and input panels are also absent from published repo.'
        (ROOT/'results.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2));return
    dev=pd.read_parquet(args.dev) if args.dev.suffix=='.parquet' else pd.read_csv(args.dev)
    dev['month']=pd.to_datetime(dev['origin']).dt.to_period('M').dt.to_timestamp()
    expected=pd.date_range('2008-01-01','2019-12-01',freq='MS')
    assert len(dev)==144 and set(dev.month)==set(expected) and dev.month.is_unique
    for c in ['y','pred','y_prev']:assert np.isfinite(dev[c]).all()
    dev['e27']=dev.y-dev.pred
    ref=json.loads((P2/'code/results_p2_wave62.json').read_text())['EXP2-0188']['dev']
    assert abs(np.sqrt(np.mean(dev.e27**2))-ref['rmse'])<1e-9
    assert abs(dev.e27.mean()-ref['resid_mean_y_minus_pred'])<1e-9
    assert abs(np.sqrt(np.mean((dev.y-dev.y_prev)**2))-ref['naive_rmse'])<1e-9
    seed=dev.merge(audit[['month','x','gate_ok','origin_date','cpi_release_date']],on='month',validate='one_to_one')
    seed=seed[seed.gate_ok & seed.cpi_release_date.notna()].copy()
    assert len(seed)>=24, 'not enough verified pre-2020 pairs'
    pred=predict(oos,seed)
    assert bool(pred.iloc[0].active), 'January 2020 correction unavailable'
    full=oos.merge(pred,on='month',validate='one_to_one').merge(eq[['month','z_saved']],on='month',validate='one_to_one')
    full['pred_corrected']=full.pred_0027_core+full.z
    full['e_corrected']=full.e27-full.z
    full.to_csv(ROOT/'monthly_predictions.csv',index=False,date_format='%Y-%m-%d')
    full_metrics=metrics(full,full.z)
    loss=(full.e27-full.z)**2-(full.e27-full.z_saved)**2;tt=ttest_1samp(loss,0)
    result.update(status='COMPLETE_DIAGNOSTIC',dev_sha256=hashlib.sha256(args.dev.read_bytes()).hexdigest(),dev_pairs=len(seed),jan2020_train_n=int(pred.iloc[0].train_n),treatment_results=full_metrics,vs_0233=dict(delta_mse=float(loss.mean()),paired_t=float(tt.statistic),paired_p=float(tt.pvalue)),early2020_2021=metrics(full[full.month<'2022-01-01'],full.loc[full.month<'2022-01-01','z']),late2022_on=metrics(full[full.month>='2022-01-01'],full.loc[full.month>='2022-01-01','z']),yearly={str(y):metrics(g,g.z) for y,g in full.groupby(full.month.dt.year)})
    (ROOT/'results.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
if __name__=='__main__':main()
