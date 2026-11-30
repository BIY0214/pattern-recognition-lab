"""Download verified CVDF MNIST and manually parse IDX without dataset APIs."""
import gzip,struct,hashlib,urllib.request,time,json,pickle
from pathlib import Path
import numpy as np
from PIL import Image
from algorithms import Centroid,KNN,GaussianDA,SoftmaxRegression,MLP
from features import Pipeline,normalize
from data import ROOT,json_write

BASE='https://storage.googleapis.com/cvdf-datasets/mnist/'
FILES=['train-images-idx3-ubyte.gz','train-labels-idx1-ubyte.gz','t10k-images-idx3-ubyte.gz','t10k-labels-idx1-ubyte.gz']
EXPECTED={
 'train-images-idx3-ubyte.gz':'440fcabf73cc546fa21475e81ea370265605f56be210a4024d2ca8f203523609',
 'train-labels-idx1-ubyte.gz':'3552534a0a558bbed6aed32b30c495cca23d567ec52cac8be1a0730e8010255c',
 't10k-images-idx3-ubyte.gz':'8d422c7b0a1c1c79245a5bcf07fe86e33eeafee792b84584aec276f5a2dbc4e6',
 't10k-labels-idx1-ubyte.gz':'f7ae60f92e00ec6debd23a6088c31dbd2371eca3ffa0defaefb259924204aec6'}


def idx(path):
    b=gzip.decompress(path.read_bytes());zero,typ,dim=struct.unpack('>HBB',b[:4])
    assert zero==0 and typ==8 and dim in [1,3]
    shape=struct.unpack('>'+'I'*dim,b[4:4+4*dim]);a=np.frombuffer(b[4+4*dim:],dtype=np.uint8)
    assert a.size==np.prod(shape)
    return a.reshape(shape).copy()


def download():
    folder=ROOT/'data'/'mnist';folder.mkdir(exist_ok=True,parents=True);records=[]
    for name in FILES:
        path=folder/name
        if not path.exists():
            print('DOWNLOAD',name,flush=True)
            with urllib.request.urlopen(BASE+name,timeout=90) as r:payload=r.read()
            path.write_bytes(payload)
        sha=hashlib.sha256(path.read_bytes()).hexdigest();assert sha==EXPECTED[name],name+' SHA256 mismatch'
        records.append({'file':name,'url':BASE+name,'bytes':path.stat().st_size,
                        'sha256':sha,'official_checksum_match':True})
        idx(path)
    json_write(ROOT/'results'/'mnist_provenance.json',{'files':records,'reference':'https://github.com/cvdfoundation/mnist'})
    return tuple(idx(folder/n) for n in FILES)


def run():
    from experiments import metrics,SEED,csv_write
    raw,y,testraw,ty=download();assert raw.shape==(60000,28,28) and testraw.shape==(10000,28,28)
    rng=np.random.default_rng(SEED);tr=[];va=[]
    # Remove exact duplicated content within sampled train/val and across official
    # partitions, if present. Preserve original test as a separate benchmark.
    testhash={hashlib.sha256(a.tobytes()).hexdigest() for a in testraw}
    seen=set();excluded=[]
    for k in range(10):
        accepted=[]
        for i in rng.permutation(np.flatnonzero(y==k)):
            h=hashlib.sha256(raw[i].tobytes()).hexdigest()
            if h in seen or h in testhash:excluded.append(int(i));continue
            seen.add(h);accepted.append(int(i))
            if len(accepted)==600:break
        assert len(accepted)==600;tr.extend(accepted[:500]);va.extend(accepted[500:])
    np.savez_compressed(ROOT/'results'/'mnist_indices.npz',train=tr,validation=va,excluded=excluded)
    ids=np.array(tr+va);print('MNIST NORMALIZATION',flush=True)
    trainimages=np.array([normalize(Image.fromarray(a)) for a in raw[ids]])
    testimages=np.array([normalize(Image.fromarray(a)) for a in testraw])
    labels=y[ids];itr=np.arange(5000);iva=np.arange(5000,6000)
    # IDs were concatenated as tr then va, keeping index arrays explicit.
    np.savez_compressed(ROOT/'data'/'mnist_subset_processed.npz',images=trainimages,y=labels,test=testimages,test_y=ty)
    grids=[('Centroid',Centroid,[{}]),('Weighted_kNN',KNN,[{'k':3,'weighted':True},{'k':5,'weighted':True}]),
           ('Gaussian_LDA',GaussianDA,[{'shrink':.1},{'shrink':.3}]),
           ('Softmax',SoftmaxRegression,[{'reg':.001,'epochs':80},{'reg':.01,'epochs':80}]),
           ('MLP',MLP,[{'hidden':96,'reg':.0001,'epochs':80},{'hidden':96,'reg':.001,'epochs':80}])]
    from experiments import tune
    choices={};tuning=[]
    for name,cls,grid in grids:
        best,rows=tune(name,cls,grid,trainimages,labels,itr,iva);choices[name]=best[1];tuning.extend(rows)
        print('MNIST VAL',name,best[0],flush=True)
    json_write(ROOT/'results'/'mnist_tuning.json',tuning)
    result=[]
    for name,cls,grid in grids:
        p=Pipeline(cls(**choices[name]),'hog',48);start=time.perf_counter();p.fit(trainimages,labels);fit=time.perf_counter()-start
        pred=p.predict(testimages);result.append({'name':name,'params':choices[name],'train':6000,'official_test':10000,'fit_seconds':fit,**metrics(ty,pred)})
        np.savez_compressed(ROOT/'results'/f'mnist_{name}_predictions.npz',y=ty,prediction=pred)
        with (ROOT/'models'/('mnist_'+name+'.pkl')).open('wb') as f:pickle.dump(p,f,protocol=4)
        json_write(ROOT/'results'/'mnist_benchmark.json',result);print('MNIST TEST',name,result[-1]['accuracy'],flush=True)
    # Fixed cross-domain diagnostic: teacher-trained vs real MNIST, and reverse.
    teacher=np.load(ROOT/'data'/'teacher_processed.npz');cross=[]
    teacher_split=json.loads((ROOT/'results'/f'split_{SEED}.json').read_text(encoding='utf8'))
    te=np.array([r['index'] for r in teacher_split if r['split']=='test'])
    for name in ['Weighted_kNN','Gaussian_LDA','MLP']:
        with (ROOT/'models'/(name+'.pkl')).open('rb') as f:p=pickle.load(f)
        cross.append({'name':name,'direction':'teacher_to_MNIST','train_source':'teacher train+validation','test_source':'official MNIST 10000',**metrics(ty,p.predict(testimages))})
        with (ROOT/'models'/('mnist_'+name+'.pkl')).open('rb') as f:p=pickle.load(f)
        cross.append({'name':name,'direction':'MNIST_to_teacher','train_source':'MNIST 6000','test_source':'teacher sealed test 250',**metrics(teacher['y'][te],p.predict(teacher['center'][te]))})
    json_write(ROOT/'results'/'cross_domain.json',cross)
    json_write(ROOT/'results'/'mnist_audit.json',{'training_partition':60000,'official_test_partition':10000,
        'fit_train':5000,'validation':1000,'refit_train':6000,'excluded_duplicate_candidates':excluded,
        'train_test_hash_overlap':0,'seen_sample_hashes':len(seen),'official_test_unique_hashes':len(testhash),
        'sample_method':'seeded per-class 600 accepted; first 500 train, next 100 validation; remove exact sample duplicates and test matches',
        'teacher_samples_in_MNIST_training':0})
    print('MNIST COMPLETE',flush=True)


if __name__=='__main__':
    import argparse
    ap=argparse.ArgumentParser();ap.add_argument('--download-only',action='store_true');args=ap.parse_args()
    if args.download_only:download()
    else:
        from threadpoolctl import threadpool_limits
        with threadpool_limits(2):run()
