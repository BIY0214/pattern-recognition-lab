"""Exploratory cosine-graph group holdout, independently retuned validation."""
import numpy as np,json
from data import ROOT,json_write
from features import Pipeline


def run():
    from experiments import specifications,tune,metrics,SEED
    d=np.load(ROOT/'data'/'teacher_processed.npz');ims,y=d['center'],d['y'];records=[];plans=[];tuning=[]
    for threshold in [.97,.99]:
        groups=json.loads((ROOT/'results'/f'similarity_components_{threshold}.json').read_text())
        rng=np.random.default_rng(SEED);parts=[[],[],[]];counts=np.zeros((3,10),int);targets=np.array([76,25,25])
        for k in range(10):
            subset=[g for g in groups if y[g[0]]==k]
            assert all(len(set(y[g]))==1 for g in subset)
            rng.shuffle(subset);subset.sort(key=len,reverse=True)
            for g in subset:
                j=int(np.argmax(targets-counts[:,k]));parts[j].extend(g);counts[j,k]+=len(g)
        tr,va,te=map(np.array,parts)
        # All pairwise edges lie in one partition by construction.
        plans.append({'threshold':threshold,'counts_per_class':counts.tolist(),'split_indices':{'train':tr.tolist(),'validation':va.tolist(),'test':te.tolist()},
                      'group_definition':'label-blind graph of canonical-raster cosine > threshold, connected components',
                      'writer_identity_known':False,'exploratory':True})
        json_write(ROOT/'results'/'grouped_plan.json',plans)
        for name,cls,grid in specifications():
            if name not in ['Weighted_kNN','Gaussian_LDA','RBF_SVM_SMO','MLP']:continue
            best,rows=tune(name,cls,grid,ims,y,tr,va);tuning.extend([dict(threshold=threshold,**r) for r in rows])
            p=Pipeline(cls(**best[1]),'hog',48).fit(ims[np.r_[tr,va]],y[np.r_[tr,va]])
            pred=p.predict(ims[te]);records.append({'threshold':threshold,'name':name,'validation_accuracy':best[0],'params':best[1],**metrics(y[te],pred)})
            np.savez_compressed(ROOT/'results'/f'grouped_{threshold}_{name}.npz',index=te,y=y[te],prediction=pred)
            json_write(ROOT/'results'/'grouped_results.json',records);json_write(ROOT/'results'/'grouped_tuning.json',tuning)
            print('GROUP HOLDOUT',threshold,name,records[-1]['accuracy'],len(te),flush=True)


if __name__=='__main__':
    from threadpoolctl import threadpool_limits
    with threadpool_limits(2):run()
