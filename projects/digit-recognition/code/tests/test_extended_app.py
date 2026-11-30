"""New-model API integration against actually saved expansion records."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pytest
from app import app, model, data, EXTENDED_RESULTS, prediction_path
from data import ROOT
from features import normalize
from PIL import Image
import io


def available():
    return sorted(p.stem for p in (ROOT/'models').glob('*Ext_*.pkl'))


def test_expansion_metadata_and_history():
    with app.test_client() as c:
        d = c.get('/api/results').get_json()
        assert len(d['benchmark']) == 22  # legacy records remain separate
        assert d['method_counts'] == {'original': 18, 'added': 17, 'variants': 2}
        additions = [r for r in d['catalog'] if r['key'].startswith('Ext_')]
        assert len(additions) == 19 and sum(r['independent'] for r in additions) == 17
        h = c.get('/api/expansion/history?dataset=course&name=Ext_Gradient_Boosting').get_json()
        assert len(h['series']) > 1 and h['series'][-1] < h['series'][0]
        assert c.get('/api/expansion/history?dataset=bad&name=../../bad').status_code == 400
        assert c.get('/api/export/expansion_course.csv').status_code == 200


@pytest.mark.parametrize('key', available())
def test_all_new_models_actual_inference_and_test_alignment(key):
    dataset = 'mnist' if key.startswith('mnist_') else 'teacher'
    images, y, ids = data(dataset)
    with np.load(prediction_path(key)) as saved:
        lookup = {int(i): int(p) for i, p in zip(saved['index'], saved['prediction'])}
    with app.test_client() as c:
        gallery = c.get('/api/samples', query_string={'dataset': dataset, 'model': key, 'limit': 3}).get_json()
        assert len(gallery['samples']) == 3
        for s in gallery['samples']:
            assert s['prediction'] == lookup[s['index']]
        r = c.post('/api/predict', json={'model': key, 'dataset': dataset, 'position': 0})
        assert r.status_code == 200, (key, r.get_json())
        result = r.get_json()
        assert result['prediction'] == lookup[int(ids[0])]
        assert len(result['scores']) == 10 and len(result['neighbors']) == 5
        assert abs(sum(s['normalized_score'] for s in result['scores'])-1) < 1e-8
        original = 'mnist_MLP' if dataset == 'mnist' else 'MLP'
        compare = c.get('/api/compare', query_string={'dataset': dataset, 'a': key, 'b': original})
        assert compare.status_code == 200
        assert compare.get_json()['n'] == len(y)


def test_uploaded_image_uses_new_model_and_normalization():
    images, y, ids = data('mnist'); key = 'mnist_Ext_ELM'
    if key not in available():
        pytest.skip('MNIST experiment not yet complete')
    image = Image.fromarray(np.uint8((1-images[0])*255)).resize((112, 112))
    buf = io.BytesIO(); image.save(buf, format='PNG'); buf.seek(0)
    expected = int(model(key).predict(normalize(image)[None])[0])
    with app.test_client() as c:
        response = c.post('/api/predict', data={'model': key, 'image': (buf, 'digit.png')})
        assert response.status_code == 200
        assert response.get_json()['prediction'] == expected
        assert response.get_json()['input_source'] == '上传图像'


def test_same_input_comparison_matches_saved_models():
    images, y, ids = data('mnist')
    keys = ['mnist_MLP', 'mnist_Ext_RBF_Network']
    with app.test_client() as c:
        r = c.post('/api/predict/compare', json={'models': keys, 'dataset': 'mnist', 'position': 18})
        assert r.status_code == 200, r.get_json()
        result = r.get_json()
        assert result['truth'] == int(y[18])
        assert len(result['results']) == 2
        for row, key in zip(result['results'], keys):
            assert row['prediction'] == int(model(key).predict(images[18:19])[0])
            assert len(row['scores']) == 10 and len(row['top_labels']) == 3
        buf = io.BytesIO(); Image.fromarray(np.uint8((1-images[0])*255)).save(buf, format='PNG')
        import base64
        payload = 'data:image/png;base64,'+base64.b64encode(buf.getvalue()).decode()
        r = c.post('/api/predict/compare', json={'models': keys, 'image': payload})
        assert r.status_code == 200
        normalized = normalize(Image.open(io.BytesIO(buf.getvalue())))
        for row, key in zip(r.get_json()['results'], keys):
            assert row['prediction'] == int(model(key).predict(normalized[None])[0])
        for body in [{'models': keys[:1]}, {'models': [keys[0], keys[0]]}, {'models': keys, 'image': 'bad'},
                     {'models': [keys[0], 'unknown'], 'dataset': 'mnist', 'position': 0}]:
            assert c.post('/api/predict/compare', json=body).status_code == 400
