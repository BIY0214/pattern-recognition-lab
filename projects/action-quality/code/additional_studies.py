"""Nested person-held-out checks for three distinct additional learning mechanisms."""
import time
import numpy as np
from threadpoolctl import threadpool_limits
from data import ROOT,load,read_json,save_json,SEED
from features import EXERCISES
from experiments import metrics
from additional_experiments import ExpandedPipeline,PARAMETERS


def run():
    data=load();rows=read_json('additional_studies.json') if (ROOT/'results/additional_studies.json').exists() else []
    done={(r['exercise'],r['test_person'],r['key']) for r in rows}
    for ex in EXERCISES:
        for person in range(5):
            val_person=(person+1)%5;mask=data['exercise']==ex
            fit=mask&(data['person']!=person)&(data['person']!=val_person)
            val=mask&(data['person']==val_person);train=mask&(data['person']!=person);test=mask&(data['person']==person)
            assert not set(data['group'][train])&set(data['group'][test])
            for key in ['lvq','student_t','crc']:
                if (ex,person,key) in done:continue
                start=time.perf_counter();best=None
                for params in PARAMETERS[key]:
                    pipe=ExpandedPipeline(key,params,'x',32,seed=SEED).fit(data['x'][fit],data['y'][fit])
                    score=metrics(data['y'][val],pipe.predict(data['x'][val]))
                    if best is None or score['macro_f1']>best['validation']['macro_f1']:best={'params':params,'validation':score}
                pipe=ExpandedPipeline(key,best['params'],'x',32,seed=SEED).fit(data['x'][train],data['y'][train]);pred=pipe.predict(data['x'][test])
                row={'exercise':ex,'test_person':person,'validation_person':val_person,'key':key,'params':best['params'],'validation':best['validation'],
                     'train_n':int(train.sum()),'test':metrics(data['y'][test],pred),'seconds':time.perf_counter()-start}
                rows.append(row);save_json('additional_studies.json',rows)
                np.savez_compressed(ROOT/'results'/f'additional_loso_{ex}_{person}_{key}.npz',indices=np.flatnonzero(test),truth=data['y'][test],prediction=pred)
                print(ex,person,key,round(row['test']['accuracy'],4),flush=True)
    print('45 additional nested person-held-out records complete.',flush=True)

if __name__=='__main__':
    with threadpool_limits(2):run()
