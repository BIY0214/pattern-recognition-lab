"""Exploratory geometric similarity audit, not inferred writer identity.

Thresholds .97, .99, .995, .999 are fixed to study sensitivity, not maximize
reported accuracy. Graphs are label-blind; edges connect cosine-similar
canonical raster images. Components are never claimed to be authors/writers.
"""
import numpy as np,json
from PIL import Image,ImageDraw
from data import ROOT,json_write
from algorithms import KNN,Centroid,GaussianDA,MLP
from features import Pipeline


def run():
    from experiments import metrics,SEED
    d=np.load(ROOT/'data'/'teacher_processed.npz');ims,y=d['center'],d['y'];x=ims.reshape(len(ims),-1)
    x=x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-12);s=x@x.T;np.fill_diagonal(s,-1)
    split=json.loads((ROOT/'results'/f'split_{SEED}.json').read_text(encoding='utf8'))
    test=np.array([r['index'] for r in split if r['split']=='test']);train=np.array([r['index'] for r in split if r['split']!='test'])
    nearest=s.argmax(1);closest=s.max(1);summaries=[];groupresult=[]
    for threshold in [.97,.99,.995,.999]:
        parents=np.arange(len(y))
        def find(i):
            while parents[i]!=i:parents[i]=parents[parents[i]];i=parents[i]
            return i
        rows,cols=np.where(np.triu(s>threshold,1))
        for a,b in zip(rows,cols):
            ra,rb=find(a),find(b)
            if ra!=rb:parents[rb]=ra
        groups={}
        for i in range(len(y)):groups.setdefault(find(i),[]).append(i)
        cross=sum(s[i,train].max()>threshold for i in test)
        summary={'threshold':threshold,'edges':len(rows),'components':len(groups),
          'max_component':max(map(len,groups.values())),'non_singleton_components':sum(len(g)>1 for g in groups.values()),
          'test_with_similar_train':int(cross),'mixed_label_components':sum(len(set(y[g]))>1 for g in groups.values())}
        summaries.append(summary)
        json_write(ROOT/'results'/f'similarity_components_{threshold}.json',list(groups.values()))
    overview={'nearest_cosine_quantiles':np.quantile(closest,[0,.25,.5,.75,1]).tolist(),
         'nearest_same_label_fraction':float((y==y[nearest]).mean()),'sensitivity':summaries,
         'interpretation':'geometric components only; no writer identity exists in supplied metadata; chain connectivity can over-group',
         'status':'exploratory audit added after high initial validation accuracies'}
    json_write(ROOT/'results'/'similarity_audit.json',overview)
    # Show a reproducible set of nearest pairs and evenly-spaced class samples.
    canvas=Image.new('RGB',(1000,1100),'white');draw=ImageDraw.Draw(canvas)
    for k in range(10):
        ids=np.flatnonzero(y==k);sel=ids[np.linspace(0,len(ids)-1,10).astype(int)]
        for j,i in enumerate(sel):
            patch=Image.fromarray(np.uint8((1-ims[i])*255)).resize((80,80))
            canvas.paste(patch,(j*100,k*110));draw.text((j*100,k*110+83),f'{k} idx {i}',fill='black')
    (ROOT/'figures').mkdir(exist_ok=True);canvas.save(ROOT/'figures'/'teacher_styles.png')
    print('SIMILARITY',json.dumps(overview,ensure_ascii=False),flush=True)


if __name__=='__main__':
    from threadpoolctl import threadpool_limits
    with threadpool_limits(2):run()
