import sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from app import app,dataset


def test_resources_and_all_real_video_examples():
    with app.test_client() as c:
        d=c.get('/api/results').get_json();assert len(d['benchmark'])==3*len(d['names'])
        assert len(d['examples'])==12
        for url in ['/','/web/app.js','/web/vendor/vision_bundle.mjs','/web/vendor/wasm/vision_wasm_internal.wasm','/figures/comparison.png']:
            assert c.get(url).status_code==200
        assert 'javascript' in c.get('/web/vendor/vision_bundle.mjs').content_type
        for e in d['examples']:
            r=c.get('/api/example/'+str(e['group']));assert r.status_code==200
            x=r.get_json();assert x['frames']==e['last_frame']-e['first_frame']+1
            assert np.asarray(x['image']).shape[1:]==(33,4)
            xy=np.asarray(x['image'])[:,:,:2]
            assert .1<float(xy.max())<2


def test_saved_sample_and_uploaded_landmarks_use_same_classifier():
    with app.test_client() as c:
        sample=c.get('/api/example/997').get_json();keys=['qda','mlp']
        a=c.post('/api/predict',json={'exercise':6,'models':keys,'index':sample['index']}).get_json()
        b=c.post('/api/predict',json={'exercise':6,'models':keys,'world':sample['world']}).get_json()
        assert a['truth']==0 and b['truth'] is None
        for x,y in zip(a['results'],b['results']):
            assert x['prediction']==y['prediction'];assert np.allclose(x['scores'],y['scores'])
        assert c.post('/api/predict',json={'exercise':1,'models':keys,'index':sample['index']}).status_code==400
        assert c.post('/api/predict',json={'exercise':6,'models':['not_a_model'],'world':sample['world']}).status_code==400
        assert c.post('/api/predict',json={'exercise':6,'models':keys,'world':[[0]]}).status_code==400


def test_error_analysis_alignment():
    d=dataset()
    with app.test_client() as c:
        r=c.get('/api/errors?exercise=6&model=qda&truth=1&prediction=0&only=0').get_json()
        assert r['total']==73
        assert all(x['truth']==1 and x['prediction']==0 and d['exercise'][x['index']]==6 for x in r['samples'])
        assert c.get('/api/export/results.csv').status_code==200


def test_all_three_exercises_allow_upper_body_only():
 d=dataset()
 with app.test_client() as c:
  for ex in [1,6,7]:
   i=int(np.flatnonzero(d['exercise']==ex)[0])
   sample=c.get('/api/sample?index='+str(i)).get_json()
   raw=np.asarray(sample['world'],float)
   raw[:,:,3]=0;raw[:,11:17,3]=1
   response=c.post('/api/predict',json={'exercise':ex,'models':['lda','mlp'],'world':raw[:4].tolist()})
   assert response.status_code==200
   result=response.get_json();assert result['mode']=='partial' and result['results']==[]
   assert result['partial']['joints'][0]['error'] is not None
   assert result['partial']['joints'][2]['error'] is None

