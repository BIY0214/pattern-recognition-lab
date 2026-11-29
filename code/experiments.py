"""Person-disjoint model selection and repetition-level quality classification."""
import argparse
import sys
import copy
import json
import pickle
import time
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
from classifiers import (Centroid,KNN,GaussianNB,GaussianDA,Perceptron,LMSE,
                         SoftmaxRegression,LinearSVM,CART,RandomForest,softmax)
from neural import MLP,CNN1D,ELM,RBFNetwork
from features import Standardize,extract,EXERCISES
from data import ROOT,SEED,prepare,load,save_json,read_json

if __name__=='__main__':sys.modules['experiments']=sys.modules[__name__]

NAMES={'centroid':'最近类均值','knn':'距离加权kNN','nb':'高斯朴素贝叶斯',
       'lda':'共享协方差高斯判别','qda':'独立协方差高斯判别','perceptron':'平均感知机',
       'ridge':'岭回归分类','softmax':'Softmax逻辑回归','svm':'线性支持向量机',
       'tree':'CART决策树','forest':'随机森林','elm':'极限学习机','rbf':'RBF神经网络',
       'mlp':'BP多层感知机','cnn':'一维时序卷积网络'}


def metrics(y,p):
    cm=np.zeros((2,2),dtype=int);np.add.at(cm,(y,p),1)
    recall=np.diag(cm)/np.maximum(cm.sum(1),1);precision=np.diag(cm)/np.maximum(cm.sum(0),1)
    f1=2*precision*recall/np.maximum(precision+recall,1e-15)
    return {'n':int(len(y)),'correct':int((y==p).sum()),'accuracy':float((y==p).mean()),
            'balanced_accuracy':float(recall.mean()),'macro_f1':float(f1.mean()),
            'precision':precision.tolist(),'recall':recall.tolist(),'f1':f1.tolist(),'confusion':cm.tolist()}


def parameters(key):
    return {'knn':[{'k':3},{'k':9},{'k':21}],
            'lda':[{'shrink':.1},{'shrink':.5}], 'qda':[{'shrink':.3},{'shrink':.7}],
            'svm':[{'reg':.001},{'reg':.01},{'reg':.1}],
            'tree':[{'max_depth':4},{'max_depth':8}],
            'mlp':[{'hidden':32},{'hidden':64}], 'cnn':[{'channels':6},{'channels':12}],
            'ridge':[{'reg':.1},{'reg':1.}], 'softmax':[{'reg':.001},{'reg':.01}],
            'elm':[{'hidden':64},{'hidden':128}], 'rbf':[{'gamma':.1},{'gamma':1.}]}.get(key,[{}])


def make_model(key,params,epochs=None,seed=SEED):
    p=dict(params)
    constructors={'centroid':lambda:Centroid(), 'knn':lambda:KNN(weighted=True,**p),
     'nb':lambda:GaussianNB(), 'lda':lambda:GaussianDA(**p),'qda':lambda:GaussianDA(quadratic=True,**p),
     'perceptron':lambda:Perceptron(epochs=50,seed=seed), 'ridge':lambda:LMSE(**p),
     'softmax':lambda:SoftmaxRegression(epochs=180,seed=seed,**p),
     'svm':lambda:LinearSVM(epochs=180,seed=seed,**p),
     'tree':lambda:CART(min_leaf=8,seed=seed,**p), 'forest':lambda:RandomForest(trees=25,max_depth=9,seed=seed),
     'elm':lambda:ELM(seed=seed,**p), 'rbf':lambda:RBFNetwork(centers=48,seed=seed,**p),
     'mlp':lambda:MLP(epochs=epochs or 100,patience=12,reg=.001,seed=seed,**p),
     'cnn':lambda:CNN1D(epochs=epochs or 65,patience=10,reg=.001,seed=seed,**p)}
    return constructors[key]()


class Pipeline:
    def __init__(self,key,params,representation='x',components=32,epochs=None,seed=SEED):
        self.key,self.params,self.representation=key,params,representation
        self.components,self.epochs,self.seed=components,epochs,seed
    def fit(self,x,y,validation=None):
        if x.ndim==3:
            self.transform=Standardize().fit(x.reshape(-1,x.shape[-1]))
        else: self.transform=Standardize(self.components).fit(x)
        self.estimator=make_model(self.key,self.params,self.epochs,self.seed)
        vx=None if validation is None else (self.encode(validation[0]),validation[1])
        if self.key in ['mlp','cnn']:self.estimator.fit(self.encode(x),y,validation=vx)
        else:self.estimator.fit(self.encode(x),y)
        return self
    def encode(self,x):
        return self.transform.transform(x.reshape(-1,x.shape[-1])).reshape(x.shape) if x.ndim==3 else self.transform.transform(x)
    def predict(self,x): return self.estimator.predict(self.encode(x))
    def scores(self,x): return self.estimator.scores(self.encode(x))
    def predict_sequence(self,raw):
        x,s,a=extract(raw)
        value={'x':x,'seq':s,'static':a}[self.representation]
        scores=self.scores(value[None])[0]
        return int(self.estimator.classes[scores.argmax()]),scores


Pipeline.__module__='experiments'


def select(key,d,fit,val,representation=None,components=32):
    rep=representation or ('seq' if key=='cnn' else 'x')
    trials=[];best=None
    for param in parameters(key):
        start=time.perf_counter();pipe=Pipeline(key,param,rep,components).fit(d[rep][fit],d['y'][fit],(d[rep][val],d['y'][val]))
        result=metrics(d['y'][val],pipe.predict(d[rep][val]))
        row={'params':param,'validation':result,'seconds':time.perf_counter()-start}
        if hasattr(pipe.estimator,'best_epoch'):
            row['epochs']=int(pipe.estimator.best_epoch);row['history']=pipe.estimator.history
        trials.append(row)
        if best is None or result['macro_f1']>best['validation']['macro_f1']:best=row
    return best,trials,rep


def main_comparison():
    d=prepare();fit=np.isin(d['person'],[0,1,2]);val=d['person']==3;test=d['person']==4
    train=fit|val
    # Person membership also isolates every synchronized multi-camera repetition.
    assert not set(d['group'][train])&set(d['group'][test])
    rows=[];trials=[];(ROOT/'models').mkdir(exist_ok=True)
    existing=read_json('benchmark.json') if (ROOT/'results/benchmark.json').exists() else []
    existing_trials=read_json('search.json') if (ROOT/'results/search.json').exists() else []
    for ex in EXERCISES:
        for key in NAMES:
            recid=f'{ex}_{key}'
            prev=next((r for r in existing if r['id']==recid),None)
            if prev:
                rows.append(prev);trials.extend(r for r in existing_trials if r['id']==recid);continue
            masks=[m&(d['exercise']==ex) for m in [fit,val,train,test]]
            f,v,t,e=masks
            best,search,rep=select(key,d,f,v)
            start=time.perf_counter();pipe=Pipeline(key,best['params'],rep,32,best.get('epochs')).fit(d[rep][t],d['y'][t]);elapsed=time.perf_counter()-start
            before=time.perf_counter();pred=pipe.predict(d[rep][e]);infer=time.perf_counter()-before
            result=metrics(d['y'][e],pred)
            row={'id':recid,'exercise':ex,'key':key,'name':NAMES[key],'representation':rep,
                 'params':best['params'],'epochs':best.get('epochs'),'validation':best['validation'],
                 'train_n':int(t.sum()),'fit_n':int(f.sum()),'validation_n':int(v.sum()),
                 'test':result,'train_seconds':elapsed,'prediction_seconds':infer}
            (ROOT/'models'/f'{recid}.pkl').write_bytes(pickle.dumps(pipe,protocol=4))
            np.savez_compressed(ROOT/'results'/f'{recid}_predictions.npz',indices=np.flatnonzero(e),prediction=pred,truth=d['y'][e])
            rows.append(row);trials.extend({'id':recid,**r} for r in search)
            save_json('benchmark.json',rows);save_json('search.json',trials)
            print(recid,NAMES[key],f"valF1={best['validation']['macro_f1']:.3f} test={result['accuracy']:.3f}",flush=True)
    save_json('protocol.json',{'fit_people':[0,1,2],'validation_people':[3],'refit_people':[0,1,2,3],
              'test_people':[4],'selection':'validation macro-F1, first configuration wins ties',
              'early_stopping':'minimum validation cross-entropy; refit fixed selected epochs',
              'seed':SEED,'test_group_overlap':0,'camera_observation_counts':{
                  'fit':int(fit.sum()),'validation':int(val.sum()),'refit':int(train.sum()),'test':int(test.sum())}})


if __name__=='__main__':
    with threadpool_limits(2):main_comparison()
