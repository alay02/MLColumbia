"""Random Forest regression: Member B 19 inputs, full bootstrap, validation and July test.

Run from this repository root: python -m member_a.run_random_forest --data PATH --output-dir results
January-June training; July final test; August excluded.
Member B features/metrics and Member D folds are unchanged; local B-only adapter selects 19 inputs.
"""
from __future__ import annotations
import argparse
import gc
import gzip
import hashlib
import json
import os
from pathlib import Path
import platform
import random
import tempfile
import time

os.environ.setdefault('MPLCONFIGDIR',str(Path(tempfile.gettempdir())/'member_a_rf_mpl'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error

from member_a.features_b_only import FEATURES,PRICE_VOL_FEATURES,load_feature_table
from member_b.metrics import baseline_log_rv,regression_metrics
from member_b.pred_io import save_predictions,load_predictions,validate_predictions
from member_d.folds import folds,inner_holdout_days,check_folds

ROOT=Path(__file__).resolve().parents[1]
SEED=42
HORIZONS=(5,15,30)


def sha256(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()


def dump_json(path,obj):
    Path(path).write_text(json.dumps(obj,indent=2,ensure_ascii=False,
        default=lambda x:x.item() if isinstance(x,(np.integer,np.floating)) else str(x)),encoding='utf-8')


def candidate_configs():
    """Exhaustive 27 configurations, fixed before seeing validation or July outcomes."""
    grid=[{'min_samples_leaf':leaf,'max_features':feature,'max_depth':depth}
          for leaf in (10,50,100) for feature in (0.33,0.67,1.0) for depth in (12,20,None)]
    return [{'config_id':i,**x} for i,x in enumerate(grid)]


def model_params(cfg,rows,args):
    return {'n_estimators':args.trees,'bootstrap':True,'max_samples':None,
            'min_samples_leaf':int(cfg['min_samples_leaf']),'max_features':float(cfg['max_features']),
            'max_depth':cfg['max_depth'],'random_state':SEED,'n_jobs':args.jobs}


def prepare_table(data,cache_dir,prepared_table=None):
    cache_dir.mkdir(parents=True,exist_ok=True)
    if prepared_table is not None:
        df=pd.read_parquet(prepared_table)
    else:
        df=load_feature_table(data)
        df.to_parquet(cache_dir/'feature_table_Jan_Jul_B19.parquet',index=False)
    assert len(FEATURES)==19 and len(set(FEATURES))==19
    assert str(df.timestamp.dt.tz)=='America/New_York'
    assert df.timestamp.ge(pd.Timestamp('2021-01-01',tz='America/New_York')).all()
    assert df.timestamp.lt(pd.Timestamp('2021-08-01',tz='America/New_York')).all()
    assert not df.duplicated(['asset','timestamp']).any()
    assert not any(c.startswith(('rv_fwd_','y_','target_valid_','source_edge_','tod_z_','asset_')) for c in FEATURES)
    if not all(c in df for c in FEATURES):raise ValueError('Shared feature columns missing')
    return df


def append_log(records,path):
    pd.DataFrame(records).to_csv(path,index=False)


def save_stage_prediction(rows,pred,h,fold,path):
    frame=pd.DataFrame({'asset':rows.asset.to_numpy(),'timestamp':rows.timestamp.to_numpy(),
        'horizon':h,'fold':str(fold),'model':'rf','setup':'pooled','variant':'b19_full','y_pred':pred})
    frame=validate_predictions(frame)
    assert np.isfinite(frame.y_pred).all() and frame.timestamp.dt.month.eq(7 if str(fold)=='test' else int(fold)+2).all()
    frame.to_parquet(path,index=False)
    return frame


def write_self_checks(table,preds,out):
    scores=[];asset_scores=[];plot_records=[]
    for h in HORIZONS:
        p=preds.loc[preds.horizon.eq(h)].copy()
        truth=table[['asset','timestamp',f'y_{h}',f'log_rv_{h}']]
        joined=p.merge(truth,on=['asset','timestamp'],validate='many_to_one')
        assert len(joined)==len(p) and joined[f'y_{h}'].notna().all()
        for split in ['1','2','3','4','all','test']:
            d=joined.loc[joined.fold.ne('test')] if split=='all' else joined.loc[joined.fold.eq(split)]
            y=d[f'y_{h}'];base=baseline_log_rv(d,h)
            for model,forecast in [('rf',d.y_pred),('baseline',base)]:
                scores.append({'horizon':h,'fold':split,'model':model,
                    **regression_metrics(y,forecast,base)})
        for (split,asset),d in joined.assign(split=np.where(joined.fold.eq('test'),'test','validation')).groupby(['split','asset']):
            base=baseline_log_rv(d,h)
            for model,forecast in [('rf',d.y_pred),('baseline',base)]:
                asset_scores.append({'horizon':h,'split':split,'asset':asset,'model':model,
                    **regression_metrics(d[f'y_{h}'],forecast,base)})
        joined=joined.loc[joined.fold.ne('test')]
        y=joined[f'y_{h}'];base=baseline_log_rv(joined,h)
        plot_records.append({'horizon':h,'rf_rmse':float(mean_squared_error(y,joined.y_pred)**.5),
                             'baseline_rmse':float(mean_squared_error(y,base)**.5)})
    result=pd.DataFrame(scores)
    result.to_csv(out/'self_check.csv',index=False)
    pd.DataFrame(asset_scores).to_csv(out/'metrics_by_asset.csv',index=False)
    pd.DataFrame(plot_records).to_csv(out/'rmse_comparison.csv',index=False)
    return result


def write_figures(out,importance):
    compare=pd.read_csv(out/'rmse_comparison.csv')
    fig,ax=plt.subplots(figsize=(8.8,5.4),layout='constrained');x=np.arange(3);w=.34
    a=ax.bar(x-w/2,compare.baseline_rmse,w,label='Historical-volatility baseline',color='#A1AAB6')
    b=ax.bar(x+w/2,compare.rf_rmse,w,label='Random Forest',color='#255F85')
    ax.bar_label(a,fmt='%.3f',padding=4);ax.bar_label(b,fmt='%.3f',padding=4)
    ax.set(xticks=x,xticklabels=[f'H = {h}' for h in compare.horizon],ylabel='RMSE of log realized volatility',
           title='March-June validation on identical rows')
    ax.set_ylim(0,float(compare.baseline_rmse.max())*1.2);ax.legend();ax.spines[['top','right']].set_visible(False)
    fig.savefig(out/'rmse_comparison.png',dpi=180);plt.close(fig)
    means=importance.groupby(['horizon','feature']).importance.agg(['mean','std']).reset_index()
    means['group']=np.where(means.feature.isin(PRICE_VOL_FEATURES),'price_volatility','trading_activity')
    means.to_csv(out/'feature_importance_summary.csv',index=False)
    group=(importance.assign(group=np.where(importance.feature.isin(PRICE_VOL_FEATURES),'price_volatility','trading_activity'))
           .groupby(['horizon','fold','group']).importance.sum().reset_index())
    group.to_csv(out/'feature_group_importance.csv',index=False)
    for h in HORIZONS:
        d=means.loc[means.horizon.eq(h)].nlargest(15,'mean').sort_values('mean')
        fig,ax=plt.subplots(figsize=(10,7),layout='constrained')
        color=np.where(d.group.eq('price_volatility'),'#255F85','#D88336')
        ax.barh(d.feature,d['mean'],xerr=d['std'],color=color,alpha=.95,error_kw={'elinewidth':1,'capsize':2})
        ax.set(xlabel='Mean impurity importance across 4 folds',title=f'Random Forest feature importance, H = {h}')
        ax.spines[['top','right']].set_visible(False)
        fig.savefig(out/f'feature_importance_H{h}.png',dpi=170);plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,required=True)
    parser.add_argument('--output-dir',type=Path,required=True)
    parser.add_argument('--cache-dir',type=Path,default=ROOT/'.rf_cache')
    parser.add_argument('--prepared-table',type=Path,help='Optional previously prepared January-July B19 table')
    parser.add_argument('--trees',type=int,default=300)
    parser.add_argument('--max-samples',type=int,default=0)
    parser.add_argument('--jobs',type=int,default=min(8,os.cpu_count() or 1))
    parser.add_argument('--save-models',action='store_true',help='Optional large model files; predictions and logs are always saved')
    args=parser.parse_args()
    if min(args.trees,args.jobs)<1 or args.max_samples!=0:parser.error('Positive trees/jobs; max-samples must be 0 (full bootstrap)')
    out=args.output_dir;out.mkdir(parents=True,exist_ok=True)
    (out/'checkpoints').mkdir(exist_ok=True)
    (out/'preds').mkdir(exist_ok=True)
    if args.save_models:(out/'models').mkdir(exist_ok=True)
    tick_run=time.perf_counter()
    data_hash=sha256(args.data)
    cfgs=candidate_configs()
    protocol={'features':FEATURES,'search':cfgs,'trees':args.trees,'bootstrap':'full training size per tree',
              'selection':'last 20% of training days; minimum RMSE; no July selection',
              'final_training_end':'2021-06-30','test_start':'2021-07-01','test_end_exclusive':'2021-08-01'}
    protocol_path=out/'frozen_protocol.json'
    if protocol_path.exists() and json.loads(protocol_path.read_text())!=protocol:
        raise ValueError('Frozen protocol mismatch')
    dump_json(protocol_path,protocol)
    settings={'base_sha256':data_hash,'trees':args.trees,'max_samples':args.max_samples,'jobs':args.jobs,
              'seed':SEED,'features':FEATURES,'candidate_configs':cfgs,'horizons':list(HORIZONS),
              'shared_source':json.loads((ROOT/'shared_source_manifest.json').read_text()),
              'scope':'B19 only; validation folds 1-4; Jan-Jun final training, July final test, August excluded'}
    settings_path=out/'run_config.json'
    if settings_path.exists() and json.loads(settings_path.read_text())!=settings:
        raise ValueError('Existing output uses different data/settings. Use a new output directory.')
    dump_json(settings_path,settings)
    table=prepare_table(args.data,args.cache_dir,args.prepared_table)
    pd.DataFrame({'feature':FEATURES,'group':['price_volatility' if f in PRICE_VOL_FEATURES else 'trading_activity' for f in FEATURES]}).to_csv(out/'feature_list.csv',index=False)
    dump_json(out/'candidate_configs.json',cfgs)
    search_path=out/'search_log.csv'
    logs=pd.read_csv(search_path).to_dict('records') if search_path.exists() else []
    selected_rows=[];split_rows=[];importance_rows=[];pred_parts=[];runtime_rows=[]
    for h in HORIZONS:
        rows=table.dropna(subset=FEATURES+[f'y_{h}']).reset_index(drop=True)
        X=rows[FEATURES].to_numpy(dtype='float32');y=rows[f'y_{h}'].to_numpy(dtype=float)
        assert np.isfinite(X).all() and np.isfinite(y).all()
        fold_check=check_folds(rows.timestamp,horizon=h,include_test=True)
        fold_check.insert(0,'horizon',h)
        fold_check.to_csv(out/f'fold_checks_H{h}.csv',index=False)
        val_n=0
        for fold,train_mask,val_mask in folds(rows.timestamp,include_test=True):
            fold=str(fold);train_days=rows.loc[train_mask,'session_date']
            fit_days,hold_days=inner_holdout_days(train_days)
            fit_mask=train_mask & rows.session_date.isin(fit_days).to_numpy()
            hold_mask=train_mask & rows.session_date.isin(hold_days).to_numpy()
            assert rows.loc[fit_mask,'timestamp'].max()+pd.Timedelta(minutes=h)<rows.loc[hold_mask,'timestamp'].min()
            assert not (train_mask & val_mask).any()
            split_rows.append({'horizon':h,'fold':fold,'train_rows':int(train_mask.sum()),'inner_fit_rows':int(fit_mask.sum()),
                'inner_holdout_rows':int(hold_mask.sum()),'validation_rows':int(val_mask.sum()),
                'fit_last':str(rows.loc[fit_mask,'timestamp'].max()),'hold_first':str(rows.loc[hold_mask,'timestamp'].min()),
                'train_last':str(rows.loc[train_mask,'timestamp'].max()),'validation_first':str(rows.loc[val_mask,'timestamp'].min()),
                'validation_last':str(rows.loc[val_mask,'timestamp'].max())})
            X_fit,X_hold=X[fit_mask],X[hold_mask];y_fit,y_hold=y[fit_mask],y[hold_mask]
            inner_base=baseline_log_rv(rows.loc[hold_mask],h).to_numpy()
            inner_base_rmse=float(mean_squared_error(y_hold,inner_base)**.5)
            for cfg in cfgs:
                prior=[r for r in logs if int(r['horizon'])==h and str(r['fold'])==fold and int(r['config_id'])==cfg['config_id']]
                if prior:continue
                params=model_params(cfg,len(y_fit),args)
                model=RandomForestRegressor(**params)
                tick=time.perf_counter();model.fit(X_fit,y_fit);fit_seconds=time.perf_counter()-tick
                tick=time.perf_counter();p=model.predict(X_hold);predict_seconds=time.perf_counter()-tick
                score=float(mean_squared_error(y_hold,p)**.5)
                row={'horizon':h,'fold':fold,**cfg,'n_estimators':args.trees,'max_samples':params['max_samples'],
                    'n_fit_rows':len(y_fit),'n_holdout_rows':len(y_hold),'n_features':19,'inner_rmse':score,
                    'inner_baseline_rmse':inner_base_rmse,'fit_seconds':fit_seconds,'predict_seconds':predict_seconds,
                    'n_jobs':args.jobs,'random_state':SEED}
                logs.append(row);append_log(logs,search_path)
                print(f'H={h} fold={fold} config={cfg["config_id"]}: inner RMSE={score:.6f}, fit={fit_seconds:.1f}s',flush=True)
                del model;gc.collect()
            candidates=[r for r in logs if int(r['horizon'])==h and str(r['fold'])==fold]
            best=min(candidates,key=lambda r:(float(r['inner_rmse']),int(r['config_id'])))
            chosen=cfgs[int(best['config_id'])]
            selected_rows.append({'horizon':h,'fold':fold,'config_id':chosen['config_id'],
                'min_samples_leaf':chosen['min_samples_leaf'],'max_features':chosen['max_features'],'max_depth':chosen['max_depth'],
                'n_estimators':args.trees,'max_samples':None,
                'inner_rmse':float(best['inner_rmse']),'inner_baseline_rmse':inner_base_rmse,
                'configs_tried':len(cfgs),'tuned_at_horizon':h,'selection':'minimum inner-holdout RMSE'})
            if fold=='test':
                assert rows.loc[train_mask,'timestamp'].lt(pd.Timestamp('2021-07-01',tz='America/New_York')).all()
                dump_json(out/f'frozen_final_parameters_H{h}.json',{'horizon':h,'parameters':model_params(chosen,int(train_mask.sum()),args),'chosen_config':chosen,'training_last':str(rows.loc[train_mask,'timestamp'].max()),'selection_uses_july':False})
            checkpoint=out/'checkpoints'/f'H{h}_fold{fold}_predictions.parquet'
            imp_path=out/'checkpoints'/f'H{h}_fold{fold}_importance.csv'
            time_path=out/'checkpoints'/f'H{h}_fold{fold}_runtime.json'
            if checkpoint.exists() and imp_path.exists() and time_path.exists():
                prediction=pd.read_parquet(checkpoint)
                importance=pd.read_csv(imp_path)
                runtime=json.loads(time_path.read_text())
            else:
                model=RandomForestRegressor(**model_params(chosen,int(train_mask.sum()),args))
                tick=time.perf_counter();model.fit(X[train_mask],y[train_mask]);seconds=time.perf_counter()-tick
                tick=time.perf_counter();p=model.predict(X[val_mask]);pred_seconds=time.perf_counter()-tick
                prediction=save_stage_prediction(rows.loc[val_mask],p,h,fold,checkpoint)
                importance=pd.DataFrame({'horizon':h,'fold':fold,'feature':FEATURES,'importance':model.feature_importances_})
                importance.to_csv(imp_path,index=False)
                runtime={'horizon':h,'fold':fold,'refit_seconds':seconds,'validation_predict_seconds':pred_seconds,
                         'train_rows':int(train_mask.sum()),'validation_rows':int(val_mask.sum()),'config_id':chosen['config_id']}
                dump_json(time_path,runtime)
                if args.save_models and fold=='test':
                    import joblib
                    joblib.dump(model,out/'models'/f'rf_H{h}_fold{fold}.joblib',compress=3)
                del model;gc.collect()
            assert len(prediction)==int(val_mask.sum())
            pd.testing.assert_frame_equal(prediction[['asset','timestamp']].reset_index(drop=True),
                rows.loc[val_mask,['asset','timestamp']].reset_index(drop=True),check_dtype=False)
            val_n+=len(prediction);pred_parts.append(prediction);importance_rows.append(importance);runtime_rows.append(runtime)
            append_log(selected_rows,out/'selected_parameters.csv');append_log(split_rows,out/'split_summary.csv')
            summary=regression_metrics(y[val_mask],prediction.y_pred,baseline_log_rv(rows.loc[val_mask],h))
            print(f'H={h} fold={fold} COMPLETE: validation RMSE={summary["rmse"]:.6f}, R2={summary["r2_vs_baseline"]:.4f}',flush=True)
        horizon_preds=pd.concat([p for p in pred_parts if int(p.horizon.iloc[0])==h],ignore_index=True)
        save_predictions(horizon_preds.loc[horizon_preds.fold.ne('test')],out/'preds',member='A')
        save_predictions(horizon_preds.loc[horizon_preds.fold.eq('test')],out/'test_preds',member='A')
        print(f'H={h} saved {val_n:,} validation and test predictions',flush=True)
        del X,y,rows;gc.collect()
    preds=pd.concat([load_predictions(out/'preds'),load_predictions(out/'test_preds')],ignore_index=True)
    assert set(preds['fold'])=={'1','2','3','4','test'}
    assert preds.loc[preds.fold.eq('test'),'timestamp'].dt.month.eq(7).all()
    scores=write_self_checks(table,preds,out)
    importance=pd.concat(importance_rows,ignore_index=True)
    importance.to_csv(out/'feature_importance_by_fold.csv',index=False)
    write_figures(out,importance.loc[importance.fold.ne('test')])
    pd.DataFrame(runtime_rows).to_csv(out/'refit_runtime.csv',index=False)
    assert sha256(args.data)==data_hash
    manifest={**settings,'run_wall_seconds':time.perf_counter()-tick_run,'completed_search_fits':len(logs),
        'search_fit_seconds':float(sum(float(r['fit_seconds']) for r in logs)),
        'search_predict_seconds':float(sum(float(r['predict_seconds']) for r in logs)),
        'refit_seconds':float(sum(r['refit_seconds'] for r in runtime_rows)),
        'validation_predict_seconds':float(sum(r['validation_predict_seconds'] for r in runtime_rows)),
        'validation_predictions':int(preds.fold.ne('test').sum()),'july_test_predictions':int(preds.fold.eq('test').sum()),'july_training_rows':0,'scored_date_min':str(preds.timestamp.min()),'scored_date_max':str(preds.timestamp.max()),
        'feature_table_rows_Jan_Jul':len(table),'feature_count':19,'price_vol_features':19,'activity_features':0,
        'no_extra_features':True,'no_feature_imputation':True,'metrics_status':'Shared member_b metrics; Ricky confirmation pending in team plan',
        'outcome_filter':'shared drop_zero_volatility excludes zero future/past RV; evaluation conditional on retained outcomes',
        'versions':{'python':platform.python_version(),'sklearn':sklearn.__version__,'numpy':np.__version__,'pandas':pd.__version__,'matplotlib':matplotlib.__version__},
        'machine':{'platform':platform.platform(),'architecture':platform.machine(),'logical_cpus':os.cpu_count()},
        'runner_sha256':sha256(__file__),'prepared_table_sha256':sha256(args.prepared_table) if args.prepared_table else None,
        'model_files_saved':args.save_models,'prepared_table_path':str(args.prepared_table) if args.prepared_table else None}
    dump_json(out/'manifest.json',manifest)
    print(scores.loc[scores.fold.isin(['all','test'])].to_string(index=False),flush=True)
    print('COMPLETE: 3 validation files, 3 July test files; 405 search fits and 15 refits.',flush=True)


if __name__=='__main__':main()
