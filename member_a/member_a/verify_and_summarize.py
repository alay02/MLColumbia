"""Independent read-back checks and the B-only validation / final-test summary."""
import argparse
import hashlib
import json
from pathlib import Path
import zipfile
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from member_a.features_b_only import FEATURES
from member_b.pred_io import load_predictions
from member_b.metrics import baseline_log_rv, regression_metrics
from member_d.folds import folds

def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--table',type=Path,required=True)
    ap.add_argument('--data',type=Path,required=True);ap.add_argument('--output-dir',type=Path,default=Path('results'))
    args=ap.parse_args();out=args.output_dir
    table=pd.read_parquet(args.table)
    manifest=json.loads((out/'manifest.json').read_text())
    assert digest(args.data)==manifest['base_sha256']
    assert digest(args.table)==manifest['prepared_table_sha256']
    assert digest(Path(__file__).with_name('run_random_forest.py'))==manifest['runner_sha256']
    assert manifest['feature_count']==19 and manifest['activity_features']==0
    assert manifest['completed_search_fits']==405
    assert manifest['july_training_rows']==0
    root=Path(__file__).resolve().parents[1]
    sources=json.loads((root/'shared_source_manifest.json').read_text())
    for p,h in sources['sha256'].items():assert digest(root/p)==h
    assert not (root/'member_c').exists()
    assert len(FEATURES)==19 and not any(c.startswith('act_') for c in FEATURES)
    actual_features=pd.read_csv(out/'feature_list.csv').feature.tolist()
    assert actual_features==FEATURES
    val=load_predictions(out/'preds');test=load_predictions(out/'test_preds')
    assert len(list((out/'preds').glob('*.parquet')))==3
    assert len(list((out/'test_preds').glob('*.parquet')))==3
    assert set(val.fold)=={'1','2','3','4'} and set(test.fold)=={'test'}
    assert val.timestamp.dt.month.between(3,6).all() and test.timestamp.dt.month.eq(7).all()
    assert np.isfinite(val.y_pred).all() and np.isfinite(test.y_pred).all()
    preds=pd.concat([val,test],ignore_index=True)
    search=pd.read_csv(out/'search_log.csv',dtype={'fold':str})
    selected=pd.read_csv(out/'selected_parameters.csv',dtype={'fold':str})
    assert len(search)==405 and len(selected)==15
    assert not search.duplicated(['horizon','fold','config_id']).any()
    assert search.n_features.eq(19).all() and search.n_estimators.eq(300).all()
    assert search.max_samples.isna().all()
    score_rows=[];coverage=[];imp_rows=[]
    for h in (5,15,30):
        eligible=table.dropna(subset=FEATURES+[f'y_{h}']).reset_index(drop=True)
        for fold,tr,va in folds(eligible.timestamp,include_test=True):
            d=preds.loc[preds.horizon.eq(h)&preds.fold.eq(fold)].copy()
            expected=eligible.loc[va,['asset','timestamp']].sort_values(['asset','timestamp']).reset_index(drop=True)
            actual=d[['asset','timestamp']].sort_values(['asset','timestamp']).reset_index(drop=True)
            pd.testing.assert_frame_equal(expected,actual,check_dtype=False)
            assert eligible.loc[tr,'timestamp'].dt.month.le(6).all()
            subset=search.loc[search.horizon.eq(h)&search.fold.eq(fold)]
            assert len(subset)==27 and set(subset.config_id)==set(range(27))
            winner=subset.sort_values(['inner_rmse','config_id']).iloc[0]
            chosen=selected.loc[selected.horizon.eq(h)&selected.fold.eq(fold)].iloc[0]
            assert int(winner.config_id)==int(chosen.config_id)
            assert np.isclose(winner.inner_rmse,chosen.inner_rmse,rtol=1e-12)
            coverage.append({'horizon':h,'fold':fold,'training_rows':int(tr.sum()),'scored_rows':len(d),
                'last_training_timestamp':str(eligible.loc[tr,'timestamp'].max()),
                'first_scored_timestamp':str(d.timestamp.min()),'last_scored_timestamp':str(d.timestamp.max())})
            if fold=='test':
                freeze=json.loads((out/f'frozen_final_parameters_H{h}.json').read_text())
                assert not freeze['selection_uses_july']
                model=joblib.load(out/'models'/f'rf_H{h}_foldtest.joblib')
                assert model.n_features_in_==19 and len(model.estimators_)==300
                assert model.max_samples is None and model.random_state==42
                for key in ['min_samples_leaf','max_features','max_depth','n_estimators','bootstrap']:
                    assert model.get_params()[key]==freeze['parameters'][key]
                july=eligible.loc[va].copy()
                july['readback_prediction']=model.predict(july[FEATURES].to_numpy('float32'))
                check=d.merge(july[['asset','timestamp','readback_prediction']],on=['asset','timestamp'],validate='one_to_one')
                np.testing.assert_allclose(check.y_pred,check.readback_prediction,rtol=1e-12,atol=1e-12)
                imp_rows.extend({'horizon':h,'feature':f,'importance':float(v)} for f,v in zip(FEATURES,model.feature_importances_))
        joined=preds.loc[preds.horizon.eq(h)].merge(eligible[['asset','timestamp',f'y_{h}',f'log_rv_{h}']],on=['asset','timestamp'],validate='many_to_one')
        for name in ['1','2','3','4','all','test']:
            d=joined.loc[joined.fold.ne('test')] if name=='all' else joined.loc[joined.fold.eq(name)]
            for model,pred in [('rf',d.y_pred),('baseline',baseline_log_rv(d,h))]:
                score_rows.append({'horizon':h,'fold':name,'model':model,
                                   **regression_metrics(d[f'y_{h}'],pred,baseline_log_rv(d,h))})
    computed=pd.DataFrame(score_rows)
    saved=pd.read_csv(out/'self_check.csv',dtype={'fold':str})
    columns=['n','mae','rmse','qlike','rank_corr','r2_vs_baseline']
    for _,r in computed.iterrows():
        row=saved.loc[saved.horizon.eq(r.horizon)&saved.fold.eq(r.fold)&saved.model.eq(r.model)].iloc[0]
        np.testing.assert_allclose(row[columns].astype(float),r[columns].astype(float),rtol=1e-10,atol=1e-12)
    wide=computed.pivot(index=['horizon','fold'],columns='model',values=columns)
    wide.columns=[f'{model}_{metric}' for metric,model in wide.columns]
    wide.reset_index().to_csv(out/'self_check_side_by_side.csv',index=False)
    pd.DataFrame(coverage).to_csv(out/'independent_split_check.csv',index=False)
    final_imp=pd.DataFrame(imp_rows)
    final_imp.to_csv(out/'final_model_feature_importance.csv',index=False)
    for h,g in final_imp.groupby('horizon'):
        assert np.isclose(g.importance.sum(),1)
        g=g.nlargest(12,'importance').sort_values('importance')
        fig,ax=plt.subplots(figsize=(9,6),layout='constrained')
        ax.barh(g.feature,g.importance,color='#255F85')
        ax.set(title=f'Final January-June RF: H = {h}',xlabel='Impurity importance (not a causal effect)')
        ax.spines[['top','right']].set_visible(False)
        fig.savefig(out/f'final_feature_importance_H{h}.png',dpi=170);plt.close(fig)
    compact=computed.loc[computed.fold.isin(['all','test'])]
    report={'status':'passed','features':19,'member_c_features':0,'search_fits':405,'refits':15,
        'three_validation_files':True,'three_july_test_files':True,'validation_predictions':len(val),
        'test_predictions':len(test),'all_predictions_match_shared_eligible_rows':True,
        'july_training_or_selection_rows':0,'all_metrics_recomputed':True,
        'all_winners_minimum_inner_rmse':True,'final_model_reload_predictions_identical':True,
        'full_bootstrap_no_20000_cap':True,'unchanged_shared_modules':True,'input_sha256_unchanged':True}
    (out/'verification_report.json').write_text(json.dumps(report,indent=2))
    lines=['Member A: B-only Random Forest final experiment','='*45,'',
        'Inputs: only the 19 columns returned by member_b.features_price_vol.model_features().',
        'No Member C inputs, no activity columns, no stock identifiers or extra features.',
        '300 trees, full-size bootstrap per tree. All 27 combinations searched separately for',
        'each of 3 horizons and 5 training periods: 405 candidate fits and 15 refits.',
        'Four expanding validation folds (March-June). Final fit: January-June; test: July.',
        'Select only on the last 20% of the relevant training days (minimum 5 days).',
        'July is not used for parameter choice. August is excluded.','',
        'Scores: baseline and Random Forest use identical rows. "all" means four validation folds pooled.',
        compact.to_string(index=False),'',
        f"Main-run wall time: {manifest['run_wall_seconds']:.1f} seconds ({manifest['run_wall_seconds']/60:.1f} minutes).",'',
        'Keep the original 5-minute fill limit, unknown volume remains unknown, and unknown',
        'future prices invalidate targets. B-only models do not require volume features.',
        'The shared zero-future/past-volatility exclusion is preserved; future-zero exclusion',
        'uses the outcome, so evaluation is conditional on retained rows.',
        'Metrics follow the saved Member B implementation and remain subject to team confirmation.',
        'This run changes both the feature set AND the bootstrap/search budget relative to',
        'the older 45-input run. Their score difference is not a controlled feature ablation.',
        'The July holdout has now been used. Further model changes require a new untouched',
        'holdout to support another genuinely final evaluation.']
    (root/'RESULTS_SUMMARY_EN.txt').write_text('\n'.join(lines)+'\n')
    payload={'results':compact.to_dict('records'),'runtime_minutes':manifest['run_wall_seconds']/60,
             'feature_list':FEATURES,'final_importance':final_imp.to_dict('records')}
    (root/'presentation_data.json').write_text(json.dumps(payload,indent=2))
    print(compact.to_string(index=False));print(json.dumps(report,indent=2))

if __name__=='__main__':main()
