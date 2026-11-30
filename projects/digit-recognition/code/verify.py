"""Submission checks: recompute every saved metric, reload all final models,
validate train/test identities, group boundaries and prohibit estimator imports.
"""
from pathlib import Path
import json,hashlib,pickle,ast,time
import numpy as np
from threadpoolctl import threadpool_limits
from data import ROOT,digest,json_write
from features import extract


def check_metrics(row,y,pred):
    from experiments import metrics
    actual=metrics(y,pred)
    for key in ['accuracy','macro_f1','balanced_accuracy']:
        assert abs(row[key]-actual[key])<1e-12,(row.get('name'),key)
    assert row['correct']==actual['correct'] and row['n']==actual['n']
    assert row['confusion']==actual['confusion']


def run():
    from experiments import SEED,metrics
    read=lambda n:json.loads((ROOT/'results'/(n+'.json')).read_text(encoding='utf8'))
    manifest=read('manifest');labelled=[r for r in manifest if r['label'] is not None]
    for r in manifest:assert digest(ROOT/r['path'])==r['file_sha256'],r['path']
    sp=read('split_'+str(SEED));parts={k:[r for r in sp if r['split']==k] for k in ['train','validation','test']}
    sets=[{r['pixel_sha256'] for r in parts[k]} for k in parts]
    assert not (sets[0]&sets[1] or sets[0]&sets[2] or sets[1]&sets[2])
    d=np.load(ROOT/'data'/'teacher_processed.npz');y=d['y'];features={k:extract(d['center'],k) for k in ['hog','pixels']}
    count=0;model_count=0
    benchmark=read('benchmark');rows={r['name']:r for r in benchmark}
    for name,row in rows.items():
        if name=='Validation_Vote_Ensemble':continue
        saved=np.load(ROOT/'results'/(name+'_predictions.npz'));check_metrics(row,saved['y'],saved['prediction']);count+=1
        assert np.array_equal(y[saved['index']],saved['y'])
        with (ROOT/'models'/(name+'.pkl')).open('rb') as f:p=pickle.load(f)
        x=features[p.feature][saved['index']];x=p.pca.transform(x) if p.pca else x
        assert np.array_equal(p.model.predict(x),saved['prediction']),name;model_count+=1
    members=read('ensemble_members');saved=[np.load(ROOT/'results'/(n+'_predictions.npz')) for n in members]
    pred=np.array([np.bincount([s['prediction'][i] for s in saved],minlength=10).argmax() for i in range(len(saved[0]['y']))])
    check_metrics(rows['Validation_Vote_Ensemble'],saved[0]['y'],pred);count+=1
    for row in read('stability'):
        saved=np.load(ROOT/'results'/f"stability_{row['seed']}_{row['name']}.npz");check_metrics(row,saved['y'],saved['prediction']);count+=1
    for row in read('grouped_results'):
        saved=np.load(ROOT/'results'/f"grouped_{row['threshold']}_{row['name']}.npz");check_metrics(row,saved['y'],saved['prediction']);count+=1
    # Verify every geometric group remains in a single partition, with no gaps.
    for plan in read('grouped_plan'):
        parts=plan['split_indices'];allids=[i for v in parts.values() for i in v];assert len(allids)==len(set(allids))==1260
        lookup={i:k for k,v in parts.items() for i in v};groups=read('similarity_components_'+str(plan['threshold']))
        assert all(len({lookup[i] for i in g})==1 for g in groups)
    md=np.load(ROOT/'data'/'mnist_subset_processed.npz');x=extract(md['test'],'hog')
    for row in read('mnist_benchmark')+[read('mnist_full_scale')]:
        name='mnist_full_MLP' if 'train_size' in row else 'mnist_'+row['name']
        saved=np.load(ROOT/'results'/(name+'_predictions.npz'));check_metrics(row,saved['y'],saved['prediction']);count+=1
        with (ROOT/'models'/(name+'.pkl')).open('rb') as f:p=pickle.load(f)
        assert np.array_equal(p.model.predict(p.pca.transform(x)),saved['prediction']),name;model_count+=1
    # Confirm all official raw source hashes and the exact-content separation.
    from mnist_extension import download
    raw,labels,test,ty=download();ids=np.load(ROOT/'results'/'mnist_indices.npz')
    train_ids=ids['train'];val_ids=ids['validation'];assert not(set(train_ids)&set(val_ids))
    trainhash={hashlib.sha256(a.tobytes()).hexdigest() for a in raw[np.r_[train_ids,val_ids]]}
    testhash={hashlib.sha256(a.tobytes()).hexdigest() for a in test};assert not trainhash&testhash
    # Derived research records must be traced back to unchanged saved artefacts.
    histories=read('training_histories')
    for record in histories:
        path=ROOT/'models'/(record['name']+'.pkl');assert digest(path)==record['source_sha256']
        with path.open('rb') as f:p=pickle.load(f)
        assert np.array_equal(np.asarray(p.model.history),record['values'])
    paired=read('mnist_paired_scale')
    small=np.load(ROOT/'results'/'mnist_MLP_predictions.npz');full=np.load(ROOT/'results'/'mnist_full_MLP_predictions.npz')
    assert np.array_equal(small['y'],full['y'])
    ca=small['y']==small['prediction'];cb=full['y']==full['prediction']
    for key,value in {'both_correct':(ca&cb).sum(),'both_wrong':(~ca&~cb).sum(),
                      'recovered':(~ca&cb).sum(),'regressed':(ca&~cb).sum()}.items():assert paired[key]==value
    assert abs(paired['accuracy_difference']-(cb.mean()-ca.mean()))<1e-12
    for filename,sha in paired['source_sha256'].items():assert digest(ROOT/'results'/filename)==sha
    from math import comb
    win,loss=paired['recovered'],paired['regressed'];discordant=win+loss
    pval=min(1.,2*sum(comb(discordant,k) for k in range(min(win,loss)+1))/2**discordant)
    assert abs(pval-paired['exact_mcnemar_two_sided_p'])<1e-15
    rng=np.random.default_rng(paired['seed']);delta=cb.astype(int)-ca.astype(int);n=len(delta)
    bs=np.concatenate([delta[rng.integers(n,size=(100,n))].mean(1) for _ in range(50)])
    assert np.array_equal(np.quantile(bs,[.025,.975]),paired['paired_bootstrap95'])
    case=read('cart_decision_case');train=np.array([r['index'] for r in sp if r['split']!='test'])
    with (ROOT/'models'/'CART.pkl').open('rb') as f:p=pickle.load(f)
    z=p.pca.transform(features['hog'][[case['index']]])[0];zt=p.pca.transform(features['hog'][train])
    node=p.model.root;mask=np.ones(len(train),dtype=bool)
    for step in case['path']:
        f,t=node['feature'],node['threshold'];left=z[f]<=t
        assert step['pc']==f+1 and abs(step['value']-z[f])<1e-12 and step['threshold']==t
        assert step['branch']==('left' if left else 'right')
        condition=zt[:,f]<=t;mask &= condition if left else ~condition;node=node['left'] if left else node['right']
    counts=np.bincount(y[train][mask],minlength=10)
    assert 'feature' not in node and np.array_equal(counts,case['leaf_counts'])
    assert np.allclose(node['probs'],case['leaf_smoothed_scores'])
    # Exact source-level ban: never accept a ready-made estimator import.
    forbidden={'sklearn','tensorflow','torch','keras','xgboost','lightgbm','catboost'}
    source_files=[p for p in ROOT.rglob('*.py') if not any(x in ['cache','qa','vendor'] for x in p.relative_to(ROOT).parts)]
    for f in source_files:
        tree=ast.parse(f.read_text(encoding='utf8'))
        for node in ast.walk(tree):
            if isinstance(node,ast.Import):assert not {a.name.split('.')[0] for a in node.names}&forbidden,f
            elif isinstance(node,ast.ImportFrom):assert (node.module or '').split('.')[0] not in forbidden,f
    result={'passed':True,'metric_records_recomputed':count,'final_models_predictions_reloaded':model_count,
      'teacher_original_files_checked':len(manifest),'teacher_main_hash_overlap':0,'MNIST_sample_train_test_hash_overlap':0,
      'group_partition_integrity':True,'source_estimator_import_check':True,
      'training_history_records_verified':len(histories),'MNIST_paired_analysis_recomputed':True,
      'actual_CART_path_and_training_leaf_verified':True,
      'source_sha256':{str(p.relative_to(ROOT)).replace('\\','/'):digest(p) for p in source_files},
      'note':'timings are observational and not required to match between runs; floating-point differences may vary with platform'}
    json_write(ROOT/'results'/'verification.json',result);print(json.dumps({k:v for k,v in result.items() if k!='source_sha256'},ensure_ascii=False))


if __name__=='__main__':
    with threadpool_limits(2):run()
