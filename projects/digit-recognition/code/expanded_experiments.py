"""Independent expansion experiments; never writes legacy data/results/models.

python expanded_experiments.py --stage benchmark
python expanded_experiments.py --stage studies
python expanded_experiments.py --stage verify
All new records live under results/expansion_20261022/.
"""
import argparse
from contextlib import contextmanager
import hashlib
import inspect
import json
import pickle
import platform
import sys
import threading
import time
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits, threadpool_info
from algorithms_extended import *
from features import Pipeline, PCA, extract, shift
from data import ROOT, split, json_write, digest
from experiments import metrics, csv_write


OUT = ROOT/'results'/'expansion_20261022'
MODEL_DIR = ROOT/'models'
SEED = 20261022
LEGACY_SEED = 20261014


def specifications():
    # Two explicit variants are NOT counted as additional independent families.
    return [
        ('Ext_KMeans_Prototype', KMeansPrototype, [{'prototypes': p} for p in [3, 10]], True),
        ('Ext_LVQ', LVQ, [{'prototypes': p, 'epochs': 30} for p in [3, 10]], True),
        ('Ext_Nearest_Subspace', NearestSubspace, [{'rank': r} for r in [4, 8, 16]], True),
        ('Ext_GMM', GaussianMixtureClassifier, [{'components': k, 'reg': .01} for k in [2, 4, 8]], True),
        ('Ext_Logistic_OVR', LogisticOVR, [{'reg': r} for r in [.0001, .001]], False),
        ('Ext_Passive_Aggressive', PassiveAggressive, [{'C': c} for c in [.01, .1]], True),
        ('Ext_Kernel_Perceptron', KernelPerceptron, [{'gamma': g, 'per_class': 60} for g in [.5, 2.]], True),
        ('Ext_Kernel_Fisher', KernelFisher, [{'gamma': g, 'reg': .01, 'per_class': 40} for g in [.5, 2.]], True),
        ('Ext_AdaBoost_SAMME', AdaBoostSAMME, [{'rounds': r} for r in [80, 160]], True),
        ('Ext_Bagging_CART', BaggingCART, [{'trees': t, 'max_depth': 12} for t in [7, 15]], True),
        ('Ext_Extra_Trees', ExtraTrees, [{'trees': t} for t in [31, 61]], True),
        ('Ext_Gradient_Boosting', GradientBoosting, [{'rounds': r, 'depth': 2} for r in [60, 120]], True),
        ('Ext_RBF_Network', RBFNetwork, [{'centers': h, 'gamma': 1., 'reg': .00001} for h in [80, 180]], True),
        ('Ext_ELM', ExtremeLearningMachine, [{'hidden': h, 'reg': .0001} for h in [128, 384]], True),
        ('Ext_RFF_Ridge', RandomFourierRidge, [{'hidden': h, 'reg': .00001, 'gamma': 1.} for h in [128, 384]], False),
        ('Ext_CRC', CollaborativeRepresentation, [{'per_class': 30, 'reg': r} for r in [.001, .03]], True),
        ('Ext_SRC', SparseRepresentation, [{'per_class': 30, 'reg': r, 'iterations': 160} for r in [.01, .05]], True),
        ('Ext_Multinomial_NB', MultinomialNB, [{'alpha': a} for a in [.1, 1.]], True),
        ('Ext_NMF', NMFClassifier, [{'rank': r, 'iterations': 100, 'inference_iterations': 100} for r in [6, 12]], True),
    ]


def recipe(name):
    return ('hog', None) if name in ['Ext_Multinomial_NB', 'Ext_NMF'] else ('hog', 48)


@contextmanager
def measured():
    record = {}; done = threading.Event(); peaks = []
    try:
        import psutil
        process = psutil.Process()
        def sample():
            while not done.wait(.02):
                peaks.append(process.memory_info().rss)
        peaks.append(process.memory_info().rss)
        worker = threading.Thread(target=sample, daemon=True); worker.start()
    except ImportError:
        worker = None
    wall, cpu = time.perf_counter(), time.process_time()
    try:
        yield record
    finally:
        record['wall_seconds'] = time.perf_counter()-wall
        record['cpu_seconds'] = time.process_time()-cpu
        done.set()
        if worker:
            worker.join(); peaks.append(process.memory_info().rss)
        record['sampled_process_peak_rss_mib'] = max(peaks)/2**20 if peaks else None


def load_dataset(dataset):
    if dataset == 'mnist':
        with np.load(ROOT/'data'/'mnist_subset_processed.npz') as d:
            images, y, test, ty = [d[k] for k in ['images', 'y', 'test', 'test_y']]
        assert images.shape == (6000, 28, 28) and test.shape == (10000, 28, 28)
        with np.load(ROOT/'results'/'mnist_indices.npz') as ids:
            assert len(ids['train']) == 5000 and len(ids['validation']) == 1000
            assert not set(ids['train']) & set(ids['validation'])
        return images, y, np.arange(5000), np.arange(5000, 6000), test, ty, np.arange(10000)
    with np.load(ROOT/'data'/'teacher_processed.npz') as d:
        images, y = d['center'], d['y']
    if dataset == 'course':
        tr, va, te = split(y, LEGACY_SEED)
        saved = json.loads((ROOT/'results'/f'split_{LEGACY_SEED}.json').read_text(encoding='utf8'))
        for part, tag in zip([tr, va, te], ['train', 'validation', 'test']):
            assert set(part) == {r['index'] for r in saved if r['split'] == tag}
    elif dataset == 'group097':
        plan = json.loads((ROOT/'results'/'grouped_plan.json').read_text(encoding='utf8'))
        parts = next(p['split_indices'] for p in plan if p['threshold'] == .97)
        tr, va, te = [np.array(parts[k]) for k in ['train', 'validation', 'test']]
    else:
        raise ValueError(dataset)
    assert not (set(tr) & set(va) or set(tr) & set(te) or set(va) & set(te))
    return images, y, tr, va, images[te], y[te], te


def make_model(cls, params):
    params = dict(params)
    if 'seed' in inspect.signature(cls).parameters:
        params['seed'] = SEED
    return cls(**params), params


def write_plan():
    OUT.mkdir(exist_ok=True, parents=True)
    grids = [{'name': n, 'class': c.__name__, 'grid': g, 'additional_family': independent,
              'feature': recipe(n)[0], 'pca': recipe(n)[1]} for n, c, g, independent in specifications()]
    plan = {'seed': SEED, 'legacy_split_seed': LEGACY_SEED,
        'datasets': {'course': [760, 250, 250], 'mnist': [5000, 1000, 10000], 'group097': [765, 248, 247]},
        'selection': 'highest validation accuracy, ties first candidate; refit train+validation; test once',
        'feature': 'same existing image normalization; hand HOG; train-fitted PCA48/global RMS except nonnegative methods',
        'dictionary': 'KernelPerceptron <=60/class; KernelFisher <=40/class; CRC/SRC <=30/class, seeded training-only selection',
        'counting': {'new_independent_methods': 17, 'additional_variants': ['Ext_Logistic_OVR', 'Ext_RFF_Ridge']},
        'runtime': '2 BLAS threads; fit_seconds excludes shared feature/PCA preparation; predict time includes model scoring only',
        'rss': 'sampled absolute process RSS during classifier training, 20 ms interval; not isolated per-model allocated memory',
        'studies': {'cross_domain': ['Ext_LVQ', 'Ext_GMM', 'Ext_Kernel_Fisher', 'Ext_ELM', 'Ext_CRC', 'Ext_SRC'],
            'robustness': ['Ext_LVQ', 'Ext_GMM', 'Ext_Extra_Trees', 'Ext_ELM', 'Ext_CRC', 'Ext_SRC'],
            'validation_features': ['Ext_GMM', 'Ext_Nearest_Subspace', 'Ext_ELM', 'Ext_CRC'],
            'feature_dimensions': [16, 48, 96, None],
            'learning_models': ['Ext_LVQ', 'Ext_GMM', 'Ext_ELM'], 'learning_fraction': [.2, .5, 1.]},
        'specifications': grids}
    path = OUT/'plan.json'
    if path.exists() and json.loads(path.read_text(encoding='utf8')) != plan:
        raise RuntimeError('Existing frozen plan differs; use a separate experiment directory')
    if not path.exists():
        json_write(path, plan)
    return plan


def benchmark(datasets, only=None):
    plan = write_plan()
    for dataset in datasets:
        images, y, tr, va, test, ty, ids = load_dataset(dataset)
        print('DATASET', dataset, len(tr), len(va), len(ty), flush=True)
        before = time.perf_counter(); hog_all = extract(images); hog_test = extract(test)
        pca = PCA(48).fit(hog_all[tr]); train = np.r_[tr, va]; final_pca = PCA(48).fit(hog_all[train])
        features_seconds = time.perf_counter()-before
        projected = pca.transform(hog_all); final_x = final_pca.transform(hog_all); final_test = final_pca.transform(hog_test)
        path = OUT/(dataset+'_benchmark.json'); rows = json.loads(path.read_text(encoding='utf8')) if path.exists() else []
        tpath = OUT/(dataset+'_tuning.json'); tuning = json.loads(tpath.read_text(encoding='utf8')) if tpath.exists() else []
        failures_path = OUT/'failures.json'; failures = json.loads(failures_path.read_text(encoding='utf8')) if failures_path.exists() else []
        for name, cls, grid, independent in specifications():
            if only and name not in only or any(r['name'] == name for r in rows):
                continue
            best = None; feature, dim = recipe(name)
            xtr, xva = (projected[tr], projected[va]) if dim else (hog_all[tr], hog_all[va])
            for candidate, params in enumerate(grid):
                try:
                    m, params = make_model(cls, params)
                    with measured() as timing:
                        m.fit(xtr, y[tr])
                    pred = m.predict(xva); value = metrics(y[va], pred)
                    record = dict(dataset=dataset, name=name, candidate=candidate, params=params,
                        validation_accuracy=value['accuracy'], validation_macro_f1=value['macro_f1'], **timing)
                    tuning.append(record); json_write(tpath, tuning)
                    print('VAL', dataset, name, candidate, value['accuracy'], round(timing['wall_seconds'], 2), flush=True)
                    if best is None or value['accuracy'] > best[0]:
                        best = (value['accuracy'], params)
                except Exception as error:
                    failure = dict(dataset=dataset, name=name, candidate=candidate, params=params, stage='validation', error=repr(error))
                    failures.append(failure); json_write(failures_path, failures); print('FAILED', failure, flush=True)
            if best is None:
                continue
            # Persist the choice before looking at this method's test predictions.
            choice_path = OUT/(dataset+'_selected.json')
            choices = json.loads(choice_path.read_text(encoding='utf8')) if choice_path.exists() else {}
            choices[name] = {'params': best[1], 'validation_accuracy': best[0]}; json_write(choice_path, choices)
            try:
                p = Pipeline(cls(**best[1]), feature, dim); p.pca = final_pca if dim else None
                xfit, xtest = (final_x[train], final_test) if dim else (hog_all[train], hog_test)
                with measured() as timing:
                    p.model.fit(xfit, y[train])
                start = time.perf_counter(); scores = p.model.scores(xtest); pred = p.model.classes[scores.argmax(1)]
                predict_seconds = time.perf_counter()-start
                assert np.isfinite(scores).all()
                key = ('mnist_' if dataset == 'mnist' else '')+name
                # Grouped models are separate research artifacts, not main UI choices.
                folder = OUT/'group_models' if dataset == 'group097' else MODEL_DIR
                folder.mkdir(exist_ok=True)
                model_path = folder/(key+'.pkl')
                if model_path.exists():
                    raise FileExistsError('Refusing to overwrite existing model: '+str(model_path))
                with model_path.open('wb') as f:
                    pickle.dump(p, f, protocol=4)
                pred_path = OUT/(dataset+'_'+name+'_predictions.npz')
                np.savez_compressed(pred_path, index=ids, y=ty, prediction=pred, scores=scores)
                effective = len(p.model.selected_indices) if hasattr(p.model, 'selected_indices') else len(train)
                row = dict(dataset=dataset, name=name, key=key, additional_family=independent,
                    params=best[1], feature=feature, dim=dim, training_n=len(tr), validation_n=len(va),
                    refit_n=len(train), effective_training_n=effective, validation_accuracy=best[0],
                    fit_seconds=timing['wall_seconds'], fit_cpu_seconds=timing['cpu_seconds'],
                    sampled_process_peak_rss_mib=timing['sampled_process_peak_rss_mib'],
                    shared_feature_and_pca_seconds=features_seconds, predict_seconds=predict_seconds,
                    predict_ms_per_image=1000*predict_seconds/len(ty), model_bytes=model_path.stat().st_size,
                    model_sha256=digest(model_path), **metrics(ty, pred))
                if hasattr(p.model, 'diagnostics'):
                    json_write(OUT/(dataset+'_'+name+'_diagnostics.json'), p.model.diagnostics)
                if hasattr(p.model, 'history'):
                    json_write(OUT/(dataset+'_'+name+'_history.json'), p.model.history)
                rows.append(row); json_write(path, rows)
                csv_write(OUT/(dataset+'_benchmark.csv'), [{k: r[k] for k in ['name', 'feature', 'dim',
                    'training_n', 'validation_n', 'refit_n', 'effective_training_n', 'accuracy', 'macro_f1',
                    'balanced_accuracy', 'correct', 'n', 'fit_seconds', 'predict_ms_per_image', 'model_bytes', 'params']} for r in rows])
                print('TEST', dataset, name, row['correct'], '/', row['n'], 'fit', round(row['fit_seconds'], 2), 'predict', round(predict_seconds, 2), flush=True)
            except Exception as error:
                failure = dict(dataset=dataset, name=name, params=best[1], stage='refit_test', error=repr(error))
                failures.append(failure); json_write(failures_path, failures); print('FAILED', failure, flush=True)
    json_write(OUT/'environment.json', {'python': sys.version, 'numpy': np.__version__, 'platform': platform.platform(),
        'thread_limit': 2, 'threadpool': [{k: v for k, v in t.items() if k != 'filepath'} for t in threadpool_info()],
        'source_sha256': {p.name: digest(p) for p in [ROOT/'algorithms_extended.py', Path(__file__)]}})


def load_pipeline(dataset, name):
    key = ('mnist_' if dataset == 'mnist' else '')+name
    with (MODEL_DIR/(key+'.pkl')).open('rb') as f:
        return pickle.load(f)


def studies():
    plan = write_plan(); study = plan['studies']; cross, robust, ablations, curves = [], [], [], []
    ci, cy, ctr, cva, ctest, cty, cids = load_dataset('course')
    mi, my, mtr, mva, mtest, mty, mids = load_dataset('mnist')
    # Frozen models, identical target tests as legacy cross-domain experiments.
    for source, target, test, truth in [('course', 'mnist', mtest, mty), ('mnist', 'course', ctest, cty)]:
        for name in study['cross_domain']:
            p = load_pipeline(source, name); start = time.perf_counter(); pred = p.predict(test)
            cross.append(dict(name=name, direction=source+'_to_'+target, seconds=time.perf_counter()-start, **metrics(truth, pred)))
            np.savez_compressed(OUT/f'cross_{source}_to_{target}_{name}.npz', y=truth, prediction=pred)
            json_write(OUT/'cross_domain.json', cross)
            print('CROSS', source, target, name, cross[-1]['accuracy'], flush=True)
    from PIL import Image
    # Reuse the exact existing perturbation definitions and seed.
    rng = np.random.default_rng(LEGACY_SEED)
    rotated = np.array([np.asarray(Image.fromarray(np.uint8(a*255)).rotate(15, resample=Image.Resampling.BILINEAR), dtype=float)/255 for a in ctest])
    occluded = ctest.copy(); occluded[:, 11:17, 11:17] = 0
    perturbations = {'clean': ctest, 'shift_2px': np.array([shift(a, 2, 0) for a in ctest]),
        'rotation_15deg': rotated, 'noise_sigma_015': np.clip(ctest+rng.normal(0, .15, ctest.shape), 0, 1), 'occlusion_6px': occluded}
    for name in study['robustness']:
        p = load_pipeline('course', name)
        for condition, ims in perturbations.items():
            pred = p.predict(ims); robust.append(dict(name=name, condition=condition, **metrics(cty, pred)))
            np.savez_compressed(OUT/f'robust_{name}_{condition}.npz', index=cids, y=cty, prediction=pred)
        json_write(OUT/'robustness.json', robust)
        print('ROBUST', name, flush=True)
    specs = {n: c for n, c, _, _ in specifications()}
    # Validation-only feature and learning studies; they do not select benchmark settings.
    for dataset, ims, y, tr, va in [('course', ci, cy, ctr, cva), ('mnist', mi, my, mtr, mva)]:
        choices = json.loads((OUT/(dataset+'_selected.json')).read_text(encoding='utf8'))
        h = extract(ims); transforms = {}
        for dim in study['feature_dimensions']:
            pca = PCA(dim).fit(h[tr]) if dim else None
            transforms[dim] = pca.transform(h) if pca else h
        for name in study['validation_features']:
            for dim, x in transforms.items():
                m = specs[name](**choices[name]['params']); start = time.perf_counter(); m.fit(x[tr], y[tr])
                pred = m.predict(x[va]); ablations.append(dict(dataset=dataset, name=name, pca_dim=dim,
                    n_train=len(tr), evaluated_on='validation', seconds=time.perf_counter()-start, **metrics(y[va], pred)))
                np.savez_compressed(OUT/f'ablation_{dataset}_{name}_{dim}.npz', index=va, y=y[va], prediction=pred)
            json_write(OUT/'feature_ablations.json', ablations); print('FEATURES', dataset, name, flush=True)
        for fraction in study['learning_fraction']:
            rng = np.random.default_rng(SEED)
            # Identical class permutations across fractions yield nested subsets.
            chosen = set(np.concatenate([rng.permutation(tr[y[tr] == k])[:max(2, int(np.sum(y[tr] == k)*fraction))] for k in np.unique(y)]).tolist())
            subset = np.array([i for i in tr if int(i) in chosen])
            pca = PCA(48).fit(h[subset]); xtr, xva = pca.transform(h[subset]), pca.transform(h[va])
            for name in study['learning_models']:
                m = specs[name](**choices[name]['params']); start = time.perf_counter(); m.fit(xtr, y[subset]); pred = m.predict(xva)
                curves.append(dict(dataset=dataset, name=name, fraction=fraction, n_train=len(subset),
                    evaluated_on='validation', seconds=time.perf_counter()-start, **metrics(y[va], pred)))
                np.savez_compressed(OUT/f'learning_{dataset}_{name}_{fraction}.npz', train_indices=subset, index=va, y=y[va], prediction=pred)
            json_write(OUT/'learning_curves.json', curves); print('LEARNING', dataset, fraction, flush=True)


def learning_study():
    """Nested subsets in original training-row order; full endpoint matches tuning.

    Earlier exploratory row permutations are kept, rather than silently replaced.
    """
    plan = write_plan(); study = plan['studies']; records = []
    previous = OUT/'learning_curves.json'; archive = OUT/'learning_curves_permuted_order.json'
    if previous.exists() and not archive.exists():
        json_write(archive, json.loads(previous.read_text(encoding='utf8')))
        for file in OUT.glob('learning_*_Ext_*.npz'):
            if file.name.startswith('learning_permuted_'): continue
            with np.load(file) as d:
                np.savez_compressed(OUT/('learning_permuted_'+file.name[len('learning_'):]), **dict(d))
    specs = {n: c for n, c, _, _ in specifications()}
    for dataset in ['course', 'mnist']:
        ims, y, tr, va, *_ = load_dataset(dataset); h = extract(ims)
        choices = json.loads((OUT/(dataset+'_selected.json')).read_text(encoding='utf8'))
        for fraction in study['learning_fraction']:
            rng = np.random.default_rng(SEED)
            chosen = set(np.concatenate([rng.permutation(tr[y[tr] == k])[:max(2, int(np.sum(y[tr] == k)*fraction))] for k in np.unique(y)]).tolist())
            subset = np.array([i for i in tr if int(i) in chosen])
            pca = PCA(48).fit(h[subset]); xtr, xv = pca.transform(h[subset]), pca.transform(h[va])
            for name in study['learning_models']:
                m = specs[name](**choices[name]['params']); start = time.perf_counter(); m.fit(xtr, y[subset]); pred = m.predict(xv)
                records.append(dict(dataset=dataset, name=name, fraction=fraction, n_train=len(subset),
                    row_order='original training split order', evaluated_on='validation', seconds=time.perf_counter()-start, **metrics(y[va], pred)))
                if fraction == 1:
                    assert records[-1]['accuracy'] == choices[name]['validation_accuracy'], (dataset, name, 'full endpoint')
                np.savez_compressed(OUT/f'learning_{dataset}_{name}_{fraction}.npz', train_indices=subset, index=va, y=y[va], prediction=pred)
            print('LEARNING ORIGINAL ORDER', dataset, fraction, flush=True)
    json_write(OUT/'learning_curves.json', records)


def verify():
    counts = {}; checked_models = 0
    for dataset in ['course', 'mnist', 'group097']:
        records = json.loads((OUT/(dataset+'_benchmark.json')).read_text(encoding='utf8'))
        _, _, _, _, ims, y, ids = load_dataset(dataset)
        shared_hog = extract(ims)
        assert len(records) == len(specifications()), (dataset, len(records))
        for row in records:
            path = OUT/(dataset+'_'+row['name']+'_predictions.npz')
            with np.load(path) as d:
                assert np.array_equal(d['index'], ids) and np.array_equal(d['y'], y)
                assert np.array_equal(np.argmax(d['scores'], 1), d['prediction'])
                for key, value in metrics(y, d['prediction']).items():
                    assert np.allclose(row[key], value), (dataset, row['name'], key)
                saved_pred = d['prediction'].copy()
            folder = OUT/'group_models' if dataset == 'group097' else MODEL_DIR
            model_path = folder/(row['key']+'.pkl'); assert digest(model_path) == row['model_sha256']
            with model_path.open('rb') as f: p = pickle.load(f)
            # Shared deterministic HOG avoids extracting identical test images 19 times.
            # Also exercise the complete reloaded Pipeline on actual image inputs.
            assert np.array_equal(p.predict(ims[:3]), saved_pred[:3])
            actual = p.model.predict(p.pca.transform(shared_hog) if p.pca else shared_hog)
            assert np.array_equal(actual, saved_pred), (dataset, row['name'], 'reloaded prediction')
            checked_models += 1
        counts[dataset] = len(records)
    print('VERIFIED', counts, 'reloaded models', checked_models, flush=True)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--stage', choices=['benchmark', 'studies', 'learning', 'verify', 'all'], default='benchmark')
    ap.add_argument('--datasets', nargs='+', choices=['course', 'mnist', 'group097'], default=['course', 'mnist', 'group097'])
    ap.add_argument('--only', nargs='+'); args = ap.parse_args()
    with threadpool_limits(2):
        if args.stage in ['benchmark', 'all']: benchmark(args.datasets, args.only)
        if args.stage in ['studies', 'all']: studies()
        if args.stage == 'learning': learning_study()
        if args.stage in ['verify', 'all']: verify()


if __name__ == '__main__':
    main()
