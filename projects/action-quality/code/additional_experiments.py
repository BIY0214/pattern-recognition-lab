"""Additional methods: fixed existing person split, validation selection, separate records."""
from pathlib import Path
import sys,json,pickle,time,hashlib
import numpy as np
from threadpoolctl import threadpool_limits
from data import ROOT,SEED,load,read_json,save_json
from features import Standardize,EXERCISES
from experiments import Pipeline,metrics
from additional_classifiers import (LVQ,SOMClassifier,NearestSubspace,GaussianMixtureClassifier,
    StudentTClassifier,PassiveAggressive,KernelPerceptron,KernelFisher,AdaBoostStumps,
    LogisticGradientBoosting,ExtraTrees,SparseRepresentation,CollaborativeRepresentation,SimpleRNN)

if __name__=='__main__':sys.modules['additional_experiments']=sys.modules[__name__]
NAMES={'lvq':'学习向量量化LVQ','som':'自组织映射分类','subspace':'最近类子空间',
       'gmm_classifier':'类条件高斯混合','student_t':'重尾Student-t判别','pa':'被动攻击PA-I',
       'kernel_perceptron':'RBF核感知机','kernel_fisher':'RBF核Fisher判别',
       'adaboost':'AdaBoost决策桩','gradient_boost':'逻辑梯度提升树','extra_trees':'极端随机树',
       'src':'稀疏表示分类SRC','crc':'协同表示分类CRC','rnn':'简单循环神经网络'}
VARIANTS={'kernel_perceptron','kernel_fisher','extra_trees'}
PARAMETERS={'lvq':[{'prototypes':3},{'prototypes':6}], 'som':[{'side':5},{'side':7}],
 'subspace':[{'rank':2},{'rank':6}], 'gmm_classifier':[{'components':2},{'components':3}],
 'student_t':[{'df':4},{'df':8}], 'pa':[{'aggressiveness':.01},{'aggressiveness':.1}],
 'kernel_perceptron':[{'gamma':.01},{'gamma':.05}], 'kernel_fisher':[{'gamma':.01},{'gamma':.05}],
 'adaboost':[{'estimators':30},{'estimators':60}], 'gradient_boost':[{'depth':1},{'depth':2}],
 'extra_trees':[{'depth':6},{'depth':9}], 'src':[{'reg':.02},{'reg':.08}],
 'crc':[{'reg':.01},{'reg':.1}], 'rnn':[{'hidden':12},{'hidden':24}]}
CONSTRUCTORS=dict(zip(NAMES,[LVQ,SOMClassifier,NearestSubspace,GaussianMixtureClassifier,
 StudentTClassifier,PassiveAggressive,KernelPerceptron,KernelFisher,AdaBoostStumps,
 LogisticGradientBoosting,ExtraTrees,SparseRepresentation,CollaborativeRepresentation,SimpleRNN]))

class ExpandedPipeline(Pipeline):
    def fit(self,x,y,validation=None):
        self.transform=Standardize().fit(x.reshape(-1,x.shape[-1])) if x.ndim==3 else Standardize(self.components).fit(x)
        params=dict(self.params)
        if self.key=='rnn':params.update(epochs=self.epochs or 60,seed=self.seed)
        self.estimator=CONSTRUCTORS[self.key](**params)
        vx=None if validation is None else (self.encode(validation[0]),validation[1])
        if self.key=='rnn':self.estimator.fit(self.encode(x),y,validation=vx)
        else:self.estimator.fit(self.encode(x),y)
        return self

ExpandedPipeline.__module__='additional_experiments'

def run():
    d=load();rows=read_json('additional_benchmark.json') if (ROOT/'results/additional_benchmark.json').exists() else []
    trials=read_json('additional_search.json') if (ROOT/'results/additional_search.json').exists() else []
    old=read_json('benchmark.json');paths=[ROOT/'models'/f"{r['id']}.pkl" for r in old]
    paths +=[ROOT/'results'/n for n in ['benchmark.json','search.json','studies.json','protocol.json']]
    digest=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();frozen={p:digest(p) for p in paths}
    for ex in EXERCISES:
        mask=d['exercise']==ex;f=mask&(d['person']<3);v=mask&(d['person']==3);t=mask&(d['person']<4);e=mask&(d['person']==4)
        assert not set(d['group'][t])&set(d['group'][e])
        for key,name in NAMES.items():
            recid=f'{ex}_{key}'
            if any(r['id']==recid for r in rows):continue
            rep='seq' if key=='rnn' else 'x';best=None
            for params in PARAMETERS[key]:
                before=time.perf_counter();pipe=ExpandedPipeline(key,params,rep,32,seed=SEED).fit(d[rep][f],d['y'][f],(d[rep][v],d['y'][v]))
                result=metrics(d['y'][v],pipe.predict(d[rep][v]));trial={'id':recid,'params':params,'validation':result,'seconds':time.perf_counter()-before}
                if key=='rnn':trial.update(epochs=int(pipe.estimator.best_epoch),history=pipe.estimator.history)
                trials.append(trial)
                if best is None or result['macro_f1']>best['validation']['macro_f1']:best=trial
            before=time.perf_counter();pipe=ExpandedPipeline(key,best['params'],rep,32,best.get('epochs'),SEED).fit(d[rep][t],d['y'][t]);elapsed=time.perf_counter()-before
            before=time.perf_counter();pred=pipe.predict(d[rep][e]);infer=time.perf_counter()-before;result=metrics(d['y'][e],pred)
            model=ROOT/'models'/f'{recid}.pkl'
            if model.exists():raise RuntimeError('Unindexed model already exists: '+str(model))
            model.write_bytes(pickle.dumps(pipe,protocol=4))
            np.savez_compressed(ROOT/'results'/f'{recid}_predictions.npz',indices=np.flatnonzero(e),truth=d['y'][e],prediction=pred)
            rows.append({'id':recid,'exercise':ex,'key':key,'name':name,'representation':rep,'params':best['params'],
                'epochs':best.get('epochs'),'validation':best['validation'],'fit_n':int(f.sum()),'validation_n':int(v.sum()),
                'train_n':int(t.sum()),'test':result,'train_seconds':elapsed,'prediction_seconds':infer,'kind':'variant' if key in VARIANTS else 'independent'})
            save_json('additional_benchmark.json',rows);save_json('additional_search.json',trials)
            print(recid,f"valF1={best['validation']['macro_f1']:.4f} test={100*result['accuracy']:.2f}% macroF1={result['macro_f1']:.4f}",flush=True)
    assert all(digest(p)==value for p,value in frozen.items()),'Original model or result changed'
    save_json('additional_protocol.json',{'fit_people':[0,1,2],'validation_people':[3],'refit_people':[0,1,2,3],'test_people':[4],
        'selection':'validation macro-F1, first tie wins','seed':SEED,'components':32,'sequence':'32x18 for RNN',
        'dictionary_atoms_per_class':100,'original_models_preserved':len(old),'base_families_added':11,'variants_added':3,
        'methods':NAMES,'parameters':PARAMETERS})
    print('Additional experiments complete; original 45 models and original records unchanged.',flush=True)

if __name__=='__main__':
    with threadpool_limits(2):run()
