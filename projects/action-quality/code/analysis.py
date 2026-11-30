"""Nested person generalization, feature ablations, grouping and viewpoint studies."""
import pickle
import time
import numpy as np
from threadpoolctl import threadpool_limits
from data import ROOT,SEED,load,read_json,save_json
from features import EXERCISES,Standardize
from experiments import Pipeline,metrics,select
from clustering import KMeans,FuzzyCMeans,DiagonalGMM
from metrics import clustering as cluster_metrics


def run():
    d=load();study=read_json('studies.json') if (ROOT/'results/studies.json').exists() else {}
    f=np.isin(d['person'],[0,1,2]);v=d['person']==3;t=d['person']<4;e=d['person']==4
    if 'ablation' not in study:
        rows=[]
        for ex in EXERCISES:
            for name,rep,components in [('静态均值','static',None),('时序统计与空间结构','x',32),
                    ('未旋转的相机坐标','camera',32),('完整特征不降维','x',None)]:
                train=t&(d['exercise']==ex);test=e&(d['exercise']==ex)
                p=Pipeline('lda',{'shrink':.1},rep,components).fit(d[rep][train],d['y'][train])
                rows.append({'exercise':ex,'name':name,'representation':rep,'components':components,
                            'train_n':int(train.sum()),'test':metrics(d['y'][test],p.predict(d[rep][test]))})
        study['ablation']=rows;save_json('studies.json',study);print('Feature ablations saved',flush=True)
    if 'pca' not in study:
        rows=[]
        for ex in EXERCISES:
            for k in [8,16,32,64,None]:
                fit=f&(d['exercise']==ex);val=v&(d['exercise']==ex)
                p=Pipeline('lda',{'shrink':.1},'x',k).fit(d['x'][fit],d['y'][fit])
                rows.append({'exercise':ex,'components':k,'validation':metrics(d['y'][val],p.predict(d['x'][val]))})
        study['pca']=rows;save_json('studies.json',study)
    if 'loso' not in study:
        study['loso']=[]
    done={(r['exercise'],r['test_person'],r['key']) for r in study['loso']}
    for ex in EXERCISES:
        for person in range(5):
            val_person=(person+1)%5
            fit=(d['person']!=person)&(d['person']!=val_person)&(d['exercise']==ex)
            val=(d['person']==val_person)&(d['exercise']==ex)
            train=(d['person']!=person)&(d['exercise']==ex);test=(d['person']==person)&(d['exercise']==ex)
            for key in ['lda','svm','mlp']:
                if (ex,person,key) in done:continue
                best,_,rep=select(key,d,fit,val)
                start=time.perf_counter();p=Pipeline(key,best['params'],rep,32,best.get('epochs')).fit(d[rep][train],d['y'][train])
                pred=p.predict(d[rep][test])
                row={'exercise':ex,'key':key,'test_person':person,'validation_person':val_person,
                     'params':best['params'],'epochs':best.get('epochs'),'test':metrics(d['y'][test],pred),
                     'seconds':time.perf_counter()-start}
                study['loso'].append(row);save_json('studies.json',study)
                np.savez_compressed(ROOT/'results'/f'loso_{ex}_{person}_{key}.npz',indices=np.flatnonzero(test),prediction=pred,truth=d['y'][test])
                print('LOSO',ex,person,key,round(row['test']['accuracy'],3),flush=True)
    if 'grouping' not in study:
        rows=[];rng=np.random.default_rng(SEED)
        for ex in EXERCISES:
            ix=np.flatnonzero(d['exercise']==ex)
            shuffled=rng.permutation(ix);cut=int(len(ix)*.8)
            groups=rng.permutation(np.unique(d['group'][ix]));group_train=set(groups[:int(len(groups)*.8)])
            for name,train,test in [('按视角样本随机划分',shuffled[:cut],shuffled[cut:]),
                 ('按动作重复分组划分',ix[np.isin(d['group'][ix],list(group_train))],ix[~np.isin(d['group'][ix],list(group_train))]),
                 ('按人员隔离划分',ix[d['person'][ix]<4],ix[d['person'][ix]==4])]:
                p=Pipeline('lda',{'shrink':.1}).fit(d['x'][train],d['y'][train])
                rows.append({'exercise':ex,'name':name,'train_n':len(train),
                             'shared_people':len(set(d['person'][train])&set(d['person'][test])),
                             'shared_groups':len(set(d['group'][train])&set(d['group'][test])),
                             'test':metrics(d['y'][test],p.predict(d['x'][test]))})
        study['grouping']=rows;save_json('studies.json',study)
    if 'viewpoint' not in study:
        rows=[];benchmark=read_json('benchmark.json')
        for ex in EXERCISES:
            selected=max((r for r in benchmark if r['exercise']==ex),key=lambda r:r['validation']['macro_f1'])
            p=pickle.loads((ROOT/'models'/f"{selected['id']}.pkl").read_bytes())
            for lo,hi in [(0,20),(21,50),(51,90)]:
                test=e&(d['exercise']==ex)&(np.abs(d['angle'])>=lo)&(np.abs(d['angle'])<=hi)
                rows.append({'exercise':ex,'model':selected['key'],'angle_min':lo,'angle_max':hi,
                             'test':metrics(d['y'][test],p.predict(d[p.representation][test]))})
        study['viewpoint']=rows;save_json('studies.json',study)
    if 'clustering' not in study:
        rows=[]
        for ex in EXERCISES:
            train=t&(d['exercise']==ex);test=e&(d['exercise']==ex)
            transform=Standardize(16).fit(d['x'][train]);x=transform.transform(d['x'][train]);z=transform.transform(d['x'][test])
            for name,estimator in [('K-means',KMeans(k=2,seed=SEED)),('FCM',FuzzyCMeans(k=2,seed=SEED)),('对角GMM',DiagonalGMM(k=2,seed=SEED))]:
                estimator.fit(x);labels=estimator.predict(z)
                rows.append({'exercise':ex,'name':name,'test':cluster_metrics(d['y'][test],labels)})
        study['clustering']=rows;save_json('studies.json',study)
    if 'uncertainty' not in study:
        rows=[];rng=np.random.default_rng(SEED)
        for row in read_json('benchmark.json'):
            r=np.load(ROOT/'results'/f"{row['id']}_predictions.npz");ix=r['indices'];ok=r['truth']==r['prediction'];groups=np.unique(d['group'][ix])
            means=np.array([ok[d['group'][ix]==g].mean() for g in groups])
            draws=means[rng.integers(len(means),size=(3000,len(means)))].mean(1)
            rows.append({'id':row['id'],'groups':len(groups),'accuracy_ci95':np.quantile(draws,[.025,.975]).tolist(),
                         'scope':'fixed held-out person, resample physical repetitions with all views together'})
        study['uncertainty']=rows;save_json('studies.json',study)
    print('All recorded studies finished',flush=True)


if __name__=='__main__':
    with threadpool_limits(2):run()
