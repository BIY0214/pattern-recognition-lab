"""Fixed scale-up experiment: use previously validation-selected MLP parameters.
No test-based parameter search. All unique official train images not matching
the official test are fitted; raw sample identities and predictions are saved.
"""
import json,hashlib,time,pickle
import numpy as np
from PIL import Image
from data import ROOT,json_write
from mnist_extension import download
from features import normalize,Pipeline
from algorithms import MLP


def run():
    from experiments import metrics
    raw,y,testraw,ty=download();records=json.loads((ROOT/'results'/'mnist_tuning.json').read_text(encoding='utf8'))
    candidates=[r for r in records if r['name']=='MLP'];best=max(candidates,key=lambda r:r['validation_accuracy'])
    params=best['params'];testhash={hashlib.sha256(a.tobytes()).hexdigest() for a in testraw}
    seen=set();accepted=[];excluded=[]
    for i,a in enumerate(raw):
        h=hashlib.sha256(a.tobytes()).hexdigest()
        if h in seen or h in testhash:excluded.append(i);continue
        seen.add(h);accepted.append(i)
    json_write(ROOT/'results'/'mnist_full_plan.json',{'algorithm':'MLP','params':params,
        'parameter_source':'highest validation accuracy in the separate 5000/1000 extension; first candidate wins ties',
        'accepted_train_indices':accepted,'excluded_duplicate_indices':excluded,'test_size':10000,
        'train_test_hash_overlap':0,'new_parameter_search':False})
    print('FULL MNIST NORMALIZATION',len(accepted),flush=True)
    images=np.array([normalize(Image.fromarray(raw[i])) for i in accepted])
    d=np.load(ROOT/'data'/'mnist_subset_processed.npz');test=d['test']
    print('FULL MNIST FIT',params,flush=True)
    p=Pipeline(MLP(**params),'hog',48);start=time.perf_counter();p.fit(images,y[accepted]);fit=time.perf_counter()-start
    pred=p.predict(test)
    result={'name':'MLP','train_size':len(accepted),'excluded_duplicates':len(excluded),'params':params,'fit_seconds':fit,
        'train_test_hash_overlap':0,**metrics(ty,pred)}
    json_write(ROOT/'results'/'mnist_full_scale.json',result)
    np.savez_compressed(ROOT/'results'/'mnist_full_MLP_predictions.npz',y=ty,prediction=pred)
    with (ROOT/'models'/'mnist_full_MLP.pkl').open('wb') as f:pickle.dump(p,f,protocol=4)
    print('FULL MNIST COMPLETE',result['accuracy'],fit,flush=True)


if __name__=='__main__':
    from threadpoolctl import threadpool_limits
    with threadpool_limits(2):run()
