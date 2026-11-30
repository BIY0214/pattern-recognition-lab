import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from app import app
from PIL import Image
import io,base64


def test_home_results_export():
    with app.test_client() as c:
        assert c.get('/').status_code==200
        j=c.get('/api/results').get_json();assert j['audit']['unlabelled_matches']==150
        assert len(j['benchmark'])==22
        assert c.get('/api/export/benchmark.csv').status_code==200
        assert c.get('/api/export/unknown').status_code==404


def test_predict_teacher_matches_saved():
    with app.test_client() as c:
        j=c.get('/api/samples?model=MLP&limit=1').get_json();sample=j['samples'][0]
        r=c.post('/api/predict',json={'model':'MLP','position':sample['position'],'dataset':'teacher'})
        assert r.status_code==200
        result=r.get_json();assert result['prediction']==sample['prediction'];assert len(result['neighbors'])==5
        assert abs(sum(v['normalized_score'] for v in result['scores'])-1)<1e-10


def test_cart_error_images_match_actual_model_predictions():
    # Saved experiment test rows use random within-class order; the UI gallery
    # sorts original indices. Alignment must use stored indices, not positions.
    from app import model,data
    ims,y,ids=data('teacher');actual=model('CART').predict(ims)
    with app.test_client() as c:
        j=c.get('/api/samples?model=CART&errors=1&limit=200').get_json()
        assert j['total']==int((actual!=y).sum())
        for s in j['samples']:
            assert s['prediction']==int(actual[s['position']])
            assert s['label']==int(y[s['position']])
            assert s['index']==int(ids[s['position']])


def test_reject_blank_invalid_and_bad_model():
    with app.test_client() as c:
        b=io.BytesIO();Image.new('L',(28,28),255).save(b,format='PNG')
        r=c.post('/api/predict',json={'model':'MLP','image':'data:image/png;base64,'+base64.b64encode(b.getvalue()).decode()})
        assert r.status_code==400
        assert c.post('/api/predict',json={'model':'missing','position':0}).status_code==400
        assert c.post('/api/predict',json={'image':'not-an-image'}).status_code==400
        assert c.get('/api/image?position=20000').status_code==400


def test_errors_mnist_count_matches_raw_predictions():
    from data import ROOT
    if not (ROOT/'results'/'mnist_MLP_predictions.npz').exists():return
    raw=np.load(ROOT/'results'/'mnist_MLP_predictions.npz')
    with app.test_client() as c:
        j=c.get('/api/samples?dataset=mnist&model=mnist_MLP&errors=1&limit=20').get_json()
        assert j['total']==int((raw['y']!=raw['prediction']).sum())
        assert all(s['label']!=s['prediction'] for s in j['samples'])


def test_cart_explanation_matches_saved_case():
    from app import data
    from data import ROOT
    case=__import__('json').loads((ROOT/'results'/'cart_decision_case.json').read_text(encoding='utf8'))
    ims,y,ids=data('teacher');pos=int(np.flatnonzero(ids==case['index'])[0])
    with app.test_client() as c:
        j=c.post('/api/predict',json={'model':'CART','dataset':'teacher','position':pos}).get_json()
    assert j['prediction']==case['prediction'] and j['truth']==case['label']
    assert len(j['explanation']['steps'])==len(case['path'])
    for step,row in zip(j['explanation']['steps'],case['path']):
        assert step['component']==row['pc']
        assert abs(step['value']-row['value'])<1e-12
        assert abs(step['threshold']-row['threshold'])<1e-12


def test_full_mnist_reference_scope_and_research_endpoints():
    with app.test_client() as c:
        j=c.post('/api/predict',json={'model':'mnist_full_MLP','dataset':'mnist','position':0}).get_json()
        assert '6000' in j['neighbor_scope']
        r=c.get('/api/figure/training_history');assert r.status_code==200 and r.mimetype=='image/png'
        assert c.get('/api/figure/unknown').status_code==404
        assert c.get('/api/image?dataset=unknown').status_code==400
        d=c.get('/api/results').get_json()
        assert d['mnist_paired_scale']['recovered']-d['mnist_paired_scale']['regressed']==85
        assert len(d['training_histories'])==6


def test_saved_comparison_mnist_pairing_and_source_guard():
    with app.test_client() as c:
        result=c.get('/api/compare?dataset=mnist&a=mnist_MLP&b=mnist_full_MLP').get_json()
        assert [result[k] for k in ['both_correct','a_only','b_only','both_wrong']]==[9672,48,133,147]
        assert result['n']==10000
        assert all(s['a']!=s['b'] for s in result['samples'])
        assert c.get('/api/compare?dataset=teacher&a=MLP&b=mnist_MLP').status_code==400
        assert c.get('/api/compare?dataset=teacher&a=missing&b=MLP').status_code==400


def test_saved_comparison_teacher_index_alignment():
    from app import data,model
    ims,y,ids=data('teacher');a=model('MLP').predict(ims);b=model('CART').predict(ims)
    with app.test_client() as c:
        result=c.get('/api/compare?dataset=teacher&a=MLP&b=CART').get_json()
    assert result['both_correct']==244 and result['a_only']==6 and result['b_only']==0
    for row in result['samples']:
        pos=row['position']
        assert row['index']==int(ids[pos]) and row['truth']==int(y[pos])
        assert row['a']==int(a[pos]) and row['b']==int(b[pos])
