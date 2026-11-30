"""Predeclared validation-only tuning, sealed primary test, real raw records.

Run: python experiments.py [--stage primary|stability|mnist|all]
Random seeds and candidate grids are written before any primary test access.
"""
import os
os.environ.setdefault('MPLCONFIGDIR',str(__import__('pathlib').Path(__file__).resolve().parent/'cache'/'matplotlib'))
import argparse,csv,json,pickle,time,platform,sys,hashlib,inspect
from pathlib import Path
from datetime import datetime,timezone,timedelta
import numpy as np
from threadpoolctl import threadpool_limits,threadpool_info
from algorithms import (Centroid,KNN,GaussianNB,BernoulliNB,GaussianDA,FisherOVO,Perceptron,LMSE,
                        HoKashyap,SoftmaxRegression,LinearSVM,RBFSVM,Parzen,KernelRidge,CART,RandomForest,MLP,VoteEnsemble)
from features import Pipeline,extract,PCA,shift
from data import ROOT,prepare,split,write_split,json_write,digest

SEED=20261014
RESULTS=ROOT/'results'; MODELS=ROOT/'models'
RESULTS.mkdir(exist_ok=True); MODELS.mkdir(exist_ok=True)


def specifications():
    # Names distinguish substantive algorithms from deliberate ablation variants.
    return [
      ('Centroid',Centroid,[{}]),('1NN',KNN,[{'k':1}]),
      ('kNN',KNN,[{'k':k} for k in [3,5,7,11]]),
      ('Weighted_kNN',KNN,[{'k':k,'weighted':True} for k in [3,5,7,11]]),
      ('Gaussian_NB',GaussianNB,[{'smoothing':a} for a in [.001,.01,.1]]),
      ('Bernoulli_NB',BernoulliNB,[{'threshold':a} for a in [.1,.2,.35]]),
      ('Gaussian_LDA',GaussianDA,[{'shrink':a} for a in [.01,.1,.3]]),
      ('Gaussian_QDA',GaussianDA,[{'quadratic':True,'shrink':a} for a in [.1,.3,.6]]),
      ('Fisher_OVO',FisherOVO,[{'shrink':a} for a in [.01,.1,.3]]),
      ('Perceptron',Perceptron,[{'averaged':False,'epochs':e} for e in [30,60]]),
      ('Averaged_Perceptron',Perceptron,[{'epochs':e} for e in [30,60]]),
      ('LMSE',LMSE,[{'reg':a} for a in [.01,.1,1.,10.]]),
      ('Ho_Kashyap',HoKashyap,[{'epochs':e} for e in [100,200]]),
      ('Softmax',SoftmaxRegression,[{'reg':a} for a in [.0001,.001,.01]]),
      ('Linear_SVM',LinearSVM,[{'reg':a} for a in [.0001,.001,.01]]),
      ('RBF_SVM_SMO',RBFSVM,[{'C':c,'gamma':g} for c in [1.,5.] for g in [.25,.5,1.]]),
      ('Parzen',Parzen,[{'bandwidth':a} for a in [.15,.3,.6,1.]]),
      ('RBF_Kernel_Ridge',KernelRidge,[{'reg':r,'gamma':g} for r in [.001,.01,.1] for g in [.5,1.]]),
      ('CART',CART,[{'max_depth':d} for d in [5,10,15]]),
      ('Random_Forest',RandomForest,[{'trees':t} for t in [15,31]]),
      ('MLP',MLP,[{'hidden':h,'reg':r} for h in [48,96] for r in [.0001,.001]])]


def metrics(y,p):
    c=np.zeros((10,10),dtype=int); np.add.at(c,(y.astype(int),p.astype(int)),1)
    tp=np.diag(c); precision=tp/np.maximum(c.sum(0),1); recall=tp/np.maximum(c.sum(1),1)
    f1=2*precision*recall/np.maximum(precision+recall,1e-15)
    n=len(y); acc=float((y==p).mean()); z=1.959963984540054
    mid=(acc+z*z/(2*n))/(1+z*z/n); half=z*np.sqrt(acc*(1-acc)/n+z*z/(4*n*n))/(1+z*z/n)
    return {'accuracy':acc,'correct':int((y==p).sum()),'n':n,'macro_f1':float(f1.mean()),
            'balanced_accuracy':float(recall.mean()),'wilson95':[float(mid-half),float(mid+half)],
            'confusion':c.tolist(),'precision':precision.tolist(),'recall':recall.tolist(),'f1':f1.tolist()}


def pipeline(name,cls,params):
    return Pipeline(cls(**params),'pixels' if name=='Bernoulli_NB' else 'hog',None if name=='Bernoulli_NB' else 48)


def tune(name,cls,grid,images,y,tr,va,seed=SEED):
    rows=[]; best=None
    prototype=pipeline(name,cls,grid[0]);xtr=extract(images[tr],prototype.feature);xva=extract(images[va],prototype.feature)
    pca=PCA(prototype.dim).fit(xtr) if prototype.dim else None
    if pca:xtr,xva=pca.transform(xtr),pca.transform(xva)
    for index,params in enumerate(grid):
        # Each fit derives PCA solely from training observations.
        params=dict(params)
        if 'seed' in inspect.signature(cls).parameters: params['seed']=seed
        p=pipeline(name,cls,params);p.pca=pca
        start=time.perf_counter();p.model.fit(xtr,y[tr]);elapsed=time.perf_counter()-start
        pred=p.model.predict(xva); m=metrics(y[va],pred)
        row={'name':name,'candidate':index,'params':params,'seed':seed,'validation_accuracy':m['accuracy'],
             'validation_macro_f1':m['macro_f1'],'fit_seconds':elapsed}
        rows.append(row)
        # Fixed first-candidate rule resolves all exact validation accuracy ties.
        if best is None or m['accuracy']>best[0]: best=(m['accuracy'],params,p)
    return best,rows


def csv_write(path,rows):
    if not rows: return
    keys=list(rows[0]); Path(path).parent.mkdir(exist_ok=True,parents=True)
    with Path(path).open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=keys); w.writeheader()
        for row in rows: w.writerow({k:json.dumps(v,ensure_ascii=False) if isinstance(v,(dict,list)) else v for k,v in row.items()})


def primary():
    images,raw,deskew,y,manifest,allrows=prepare(); tr,va,te=split(y,SEED)
    write_split(manifest,(tr,va,te),SEED)
    spec=specifications()
    plan={'seed':SEED,'train_per_class':76,'validation_per_class':25,'test_per_class':25,
          'primary_feature':'centered HOG -> train-fitted PCA48 -> single global RMS scaling',
          'candidate_grids':[{ 'name':n,'class':c.__name__,'grid':g} for n,c,g in spec],
          'selection':'maximum validation accuracy; exact ties use first candidate; refit train+validation',
          'feature_ablation':'validation only; kNN k3 fixed; does not change primary benchmark',
          'robustness':['shift right 2 pixels','rotation +15 degrees','Gaussian noise sigma .15', 'central 6x6 occlusion'],
          'stability_seeds':[20261015,20261016,20261017,20261018,20261019],
          'stability_models':['Weighted_kNN','Gaussian_LDA','Linear_SVM','RBF_SVM_SMO','MLP'],
          'ensemble':'top 3 validation-ranked distinct primary models, excluding 1NN/kNN duplicate variants; hard vote',
          'MNIST_extension':'separate official IDX source, stratified 5000 train 1000 validation, official 10000 test; no teacher mixing'}
    json_write(RESULTS/'experiment_plan.json',plan)
    configs=[]; validation_models={}; chosen={}
    print('PRIMARY TUNING',len(images),'train/val/test',len(tr),len(va),len(te),flush=True)
    for name,cls,grid in spec:
        best,rows=tune(name,cls,grid,images,y,tr,va)
        configs.extend(rows); chosen[name]={'params':best[1],'validation_accuracy':best[0]};validation_models[name]=best[2]
        json_write(RESULTS/'tuning.json',configs);json_write(RESULTS/'selected.json',chosen)
        print('TUNED',name,round(best[0],4),best[1],flush=True)
    # All feature and parameter choices happen before primary test evaluation.
    ablations=[]
    for mode,ims in [('raw',raw),('center',images),('deskew',deskew)]:
        for feat in ['pixels','zoning','hog','combined']:
            p=Pipeline(KNN(3),feat,48).fit(ims[tr],y[tr]); m=metrics(y[va],p.predict(ims[va]))
            ablations.append({'mode':mode,'feature':feat,'dim':48,'validation_accuracy':m['accuracy'],'macro_f1':m['macro_f1']})
    for dim in [8,16,32,64,96,128]:
        p=Pipeline(KNN(3),'hog',dim).fit(images[tr],y[tr]); m=metrics(y[va],p.predict(images[va]))
        ablations.append({'mode':'center','feature':'hog','dim':dim,'validation_accuracy':m['accuracy'],'macro_f1':m['macro_f1']})
    json_write(RESULTS/'ablations.json',ablations);csv_write(RESULTS/'ablations.csv',ablations)
    # Select ensemble members from validation only; do not alter choices later.
    eligible=[n for n in chosen if n not in ['1NN','kNN','Perceptron']]
    members=sorted(eligible,key=lambda n:-chosen[n]['validation_accuracy'])[:3]
    json_write(RESULTS/'ensemble_members.json',members)
    train=np.r_[tr,va]; results=[]; predictions={}; models={}
    for name,cls,grid in spec:
        p=pipeline(name,cls,chosen[name]['params'])
        start=time.perf_counter();p.fit(images[train],y[train]); fit_time=time.perf_counter()-start
        # Time prediction on transformed features separately from shared extraction.
        transformed=p.transform(images[te]); start=time.perf_counter();pred=p.model.predict(transformed);pred_time=time.perf_counter()-start
        scores=p.model.scores(transformed); m=metrics(y[te],pred)
        row=dict(name=name,validation_accuracy=chosen[name]['validation_accuracy'],params=chosen[name]['params'],
                 feature=p.feature,dim=p.dim,fit_seconds=fit_time,predict_ms_per_image=pred_time*1000/len(te),
                 train_accuracy=float((p.predict(images[train])==y[train]).mean()),**m)
        if hasattr(p.model,'diagnostics'): row['diagnostics']=p.model.diagnostics
        results.append(row); models[name]=p; predictions[name]=pred
        with (MODELS/(name+'.pkl')).open('wb') as f:pickle.dump(p,f,protocol=4)
        np.savez_compressed(RESULTS/(name+'_predictions.npz'),index=te,y=y[te],prediction=pred,scores=scores)
        json_write(RESULTS/'benchmark.json',results)
        print('TEST',name,m['correct'], '/',m['n'],round(m['macro_f1'],4),'sec',round(fit_time,2),flush=True)
    # Hard voting on separately transformed pipelines.
    ensemble_pred=np.array([np.bincount([predictions[n][i] for n in members],minlength=10).argmax() for i in range(len(te))])
    results.append(dict(name='Validation_Vote_Ensemble',members=members,**metrics(y[te],ensemble_pred)))
    predictions['Validation_Vote_Ensemble']=ensemble_pred
    json_write(RESULTS/'benchmark.json',results)
    csv_write(RESULTS/'benchmark.csv',[{k:r.get(k,'') for k in ['name','validation_accuracy','accuracy','macro_f1','balanced_accuracy','correct','n','fit_seconds','predict_ms_per_image','train_accuracy','params']} for r in results])
    predrows=[{'index':int(i),'path':manifest[i]['path'],'label':int(y[i]),**{n:int(p[j]) for n,p in predictions.items()}} for j,i in enumerate(te)]
    csv_write(RESULTS/'test_predictions.csv',predrows)
    bestname=max(chosen,key=lambda n:chosen[n]['validation_accuracy'])
    robustness=[]; rng=np.random.default_rng(SEED)
    from PIL import Image
    clean=images[te]
    rotated=np.array([np.asarray(Image.fromarray(np.uint8(a*255)).rotate(15,resample=Image.Resampling.BILINEAR),dtype=float)/255 for a in clean])
    occluded=clean.copy();occluded[:,11:17,11:17]=0
    perturbations={'clean':clean,'shift_2px':np.array([shift(a,2,0) for a in clean]),
                   'rotation_15deg':rotated,'noise_sigma_015':np.clip(clean+rng.normal(0,.15,clean.shape),0,1),'occlusion_6px':occluded}
    for name in ['Weighted_kNN','Gaussian_LDA','Linear_SVM','RBF_SVM_SMO','MLP']:
        for condition,ims in perturbations.items():
            pr=models[name].predict(ims);m=metrics(y[te],pr)
            robustness.append({'name':name,'condition':condition,**m})
    json_write(RESULTS/'robustness.json',robustness)
    # Training-only augmentation ablation, validation to choose nothing else.
    augment=[]
    for enabled in [False,True]:
        ims=images[tr];labels=y[tr]
        if enabled:
            ims=np.concatenate([ims]+[np.array([shift(a,dx,dy) for a in ims]) for dx,dy in [(-2,0),(2,0),(0,-2),(0,2)]])
            labels=np.tile(labels,5)
        p=Pipeline(KNN(3,True),'hog',48).fit(ims,labels)
        for condition,imsval in [('clean',images[va]),('shift_2px',np.array([shift(a,2,0) for a in images[va]]))]:
            augment.append({'augmentation':enabled,'condition':condition,'train_size':len(labels),**metrics(y[va],p.predict(imsval))})
    json_write(RESULTS/'augmentation.json',augment)
    # Learning curves keep validation fixed and sample nested class subsets.
    curves=[]
    for count in [10,20,40,60,76]:
        subset=np.concatenate([tr[y[tr]==k][:count] for k in range(10)])
        for name in ['Weighted_kNN','Gaussian_LDA','MLP']:
            cls=next(c for n,c,g in spec if n==name);p=pipeline(name,cls,chosen[name]['params']).fit(images[subset],y[subset])
            curves.append({'name':name,'train_per_class':count,**metrics(y[va],p.predict(images[va]))})
    json_write(RESULTS/'learning_curves.json',curves)
    # Demonstrate contamination on original unlabelled duplicates explicitly.
    lookup={r['pixel_sha256']:i for i,r in enumerate(manifest)}
    duplicates=[r for r in allrows if r['label'] is None];idx=np.array([lookup[r['pixel_sha256']] for r in duplicates])
    leaked=Pipeline(KNN(1),'pixels',None).fit(images,y)
    contamination={'description':'all 1260 labelled images used for training; 150 matched duplicate images used as alleged test',
       'n':len(idx),'exact_training_matches':len(idx),'inferred_labels_from_duplicate_hash':True,
       'apparent_accuracy':float((leaked.predict(images[idx])==y[idx]).mean()),
       'clean_1nn_accuracy':next(r['accuracy'] for r in results if r['name']=='1NN')}
    json_write(RESULTS/'leakage_demonstration.json',contamination)
    # Paired bootstrap on fixed test rows, exact McNemar binomial test (manual).
    selected=['Weighted_kNN','Gaussian_LDA','RBF_SVM_SMO','MLP']; comparisons=[]
    from math import comb
    for ai,a in enumerate(selected):
        for b in selected[ai+1:]:
            ca=predictions[a]==y[te];cb=predictions[b]==y[te]
            win=int((ca&~cb).sum());loss=int((~ca&cb).sum());n=win+loss
            pval=min(1.,2*sum(comb(n,k) for k in range(min(win,loss)+1))/2**n) if n else 1.
            rr=np.random.default_rng(SEED); ix=rr.integers(len(te),size=(5000,len(te)))
            delta=(ca.astype(float)-cb.astype(float))[ix].mean(1)
            comparisons.append({'a':a,'b':b,'a_only_correct':win,'b_only_correct':loss,'mcnemar_exact_p':pval,
                                'accuracy_difference':float(ca.mean()-cb.mean()),'paired_bootstrap95':np.quantile(delta,[.025,.975]).tolist()})
    # Holm adjustment avoids declaring wins after many pairwise tests.
    order=np.argsort([r['mcnemar_exact_p'] for r in comparisons]);prev=0.
    for rank,j in enumerate(order):
        prev=max(prev,min(1.,comparisons[j]['mcnemar_exact_p']*(len(order)-rank)));comparisons[j]['holm_p']=prev
    json_write(RESULTS/'paired_comparisons.json',comparisons)
    env={'time_local':datetime.now(timezone(timedelta(hours=8))).isoformat(),'python':sys.version,'executable':sys.executable,
         'numpy':np.__version__,'platform':platform.platform(),'processor':platform.processor(),'thread_limit':2,
         'threadpool':threadpool_info(),'source_sha256':{f.name:digest(f) for f in ROOT.glob('*.py')}}
    json_write(RESULTS/'environment.json',env)
    print('PRIMARY COMPLETE',flush=True)


def stability():
    d=np.load(ROOT/'data'/'teacher_processed.npz');images,y=d['center'],d['y']
    manifest=json.loads((RESULTS/'manifest.json').read_text(encoding='utf8'));manifest=[r for r in manifest if r['label'] is not None]
    plan=json.loads((RESULTS/'experiment_plan.json').read_text(encoding='utf8')); records=[];tuning=[]
    for seed in plan['stability_seeds']:
        tr,va,te=split(y,seed);write_split(manifest,(tr,va,te),seed)
        for name,cls,grid in specifications():
            if name not in plan['stability_models']:continue
            best,rows=tune(name,cls,grid,images,y,tr,va,seed);tuning.extend(rows)
            p=pipeline(name,cls,best[1]).fit(images[np.r_[tr,va]],y[np.r_[tr,va]])
            pred=p.predict(images[te]);records.append({'seed':seed,'name':name,'params':best[1],'validation_accuracy':best[0],**metrics(y[te],pred)})
            np.savez_compressed(RESULTS/f'stability_{seed}_{name}.npz',index=te,y=y[te],prediction=pred)
            json_write(RESULTS/'stability.json',records);json_write(RESULTS/'stability_tuning.json',tuning)
            print('STABILITY',seed,name,records[-1]['accuracy'],flush=True)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--stage',choices=['primary','stability','mnist','all'],default='all');args=ap.parse_args()
    with threadpool_limits(limits=2):
        if args.stage in ['primary','all']:primary()
        if args.stage in ['stability','all']:stability()
        if args.stage in ['mnist','all']:
            from mnist_extension import run
            run()


if __name__=='__main__':main()
