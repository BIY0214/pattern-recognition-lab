"""Figures, paired errors, convergence study and theory notes from real records."""
import os
from pathlib import Path
os.environ.setdefault('MPLCONFIGDIR', str(Path(__file__).resolve().parent/'cache'/'matplotlib'))
import json
import argparse
import time
from math import comb
import pickle
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from threadpoolctl import threadpool_limits
from data import ROOT, json_write
from features import PCA, extract
from algorithms_extended import SparseRepresentation, sparse_code
from expanded_experiments import OUT, specifications, load_dataset
from experiments import metrics
from extended_catalog import METHODS

FIG = ROOT/'figures'/'expansion_20261022'
LABELS = {k: n for k, n, *_ in METHODS}


def tree_representation_study():
    path = OUT/'tree_feature_study.json'
    if path.exists(): return
    plan = {'models': ['Ext_AdaBoost_SAMME', 'Ext_Gradient_Boosting'], 'datasets': ['course', 'mnist'],
        'features': ['HOG_PCA48', 'HOG324'], 'parameters': 'frozen benchmark validation selections',
        'evaluation': 'existing validation partition only; no primary test evaluation or model replacement'}
    json_write(OUT/'tree_feature_plan.json', plan); rows = []
    specs = {n: c for n, c, _, _ in specifications()}
    for dataset in plan['datasets']:
        ims, y, tr, va, *_ = load_dataset(dataset); h = extract(ims); z = PCA(48).fit(h[tr]).transform(h)
        choices = read(dataset+'_selected.json')
        for name in plan['models']:
            for feature, x in [('HOG_PCA48', z), ('HOG324', h)]:
                m = specs[name](**choices[name]['params']); start = time.perf_counter(); m.fit(x[tr], y[tr])
                pred = m.predict(x[va]); rows.append(dict(dataset=dataset, name=name, feature=feature,
                    params=choices[name]['params'], n_train=len(tr), evaluated_on='validation',
                    fit_and_predict_seconds=time.perf_counter()-start, **metrics(y[va], pred)))
                np.savez_compressed(OUT/f'tree_feature_{dataset}_{name}_{feature}.npz', index=va, y=y[va], prediction=pred)
                print('TREE REPRESENTATION', dataset, name, feature, rows[-1]['accuracy'], flush=True)
    json_write(path, rows)


def read(name):
    return json.loads((OUT/name).read_text(encoding='utf8'))


def paired_errors():
    baseline = np.load(ROOT/'results'/'mnist_MLP_predictions.npz')
    truth, reference = baseline['y'], baseline['prediction']; rows = []
    for record in read('mnist_benchmark.json'):
        with np.load(OUT/('mnist_'+record['name']+'_predictions.npz')) as d:
            assert np.array_equal(d['y'], truth)
            p = d['prediction']
        correct, old_correct = p == truth, reference == truth
        a = int((correct & ~old_correct).sum()); b = int((~correct & old_correct).sum()); n = a+b
        prob = min(1., 2*sum(comb(n, j) for j in range(min(a, b)+1))/(1 << n)) if n else 1.
        confusion = np.array(record['confusion']); off = confusion.copy(); np.fill_diagonal(off, 0)
        top = np.argsort(off.ravel(), kind='stable')[::-1][:5]
        rows.append({'name': record['name'], 'reference': 'MNIST MLP 6000 train / same 10000 test',
            'new_only_correct': a, 'MLP_only_correct': b, 'both_wrong': int((~correct & ~old_correct).sum()),
            'prediction_disagreements': int((p != reference).sum()), 'mcnemar_exact_p': prob,
            'accuracy_difference': float(correct.mean()-old_correct.mean()),
            'largest_confusions': [{'truth': int(i//10), 'prediction': int(i % 10), 'count': int(off.ravel()[i])} for i in top]})
    previous = 0.
    for rank, ix in enumerate(np.argsort([r['mcnemar_exact_p'] for r in rows])):
        previous = max(previous, min(1., rows[ix]['mcnemar_exact_p']*(len(rows)-rank)))
        rows[ix]['holm_p'] = previous
    json_write(OUT/'paired_mnist_errors.json', rows)


def sparse_convergence():
    rows = []
    for dataset in ['course', 'mnist']:
        ims, y, tr, va, *_ = load_dataset(dataset)
        hog = extract(ims); pca = PCA(48).fit(hog[tr]); xtr = pca.transform(hog[tr]); xv = pca.transform(hog[va[:64]])
        params = read(dataset+'_selected.json')['Ext_SRC']['params']
        m = SparseRepresentation(**params).fit(xtr, y[tr]); xv /= np.maximum(np.linalg.norm(xv, axis=1, keepdims=True), 1e-12)
        for iterations in [160, 640]:
            a, diag = sparse_code(m.D, xv, m.reg, iterations=iterations, tol=1e-8)
            pred = m.classes[m.residuals(xv, a).argmin(1)]
            rows.append({'dataset': dataset, 'n_train': len(tr), 'n_validation_queries': len(xv),
                'iteration_cap': iterations, 'lambda': m.reg, 'mean_nonzero_coefficients': float((np.abs(a) > 1e-6).sum(0).mean()),
                'validation_accuracy': float((pred == y[va[:64]]).mean()), **diag})
            np.savez_compressed(OUT/f'sparse_convergence_{dataset}_{iterations}.npz', index=va[:64], y=y[va[:64]], prediction=pred)
    json_write(OUT/'sparse_convergence.json', rows)


def balanced_sparse_convergence():
    """Supplement the class-ordered prefix diagnostic with six queries/class."""
    path = OUT/'sparse_convergence_balanced.json'
    if path.exists(): return
    rows = []
    for dataset in ['course', 'mnist']:
        ims, y, tr, va, *_ = load_dataset(dataset)
        query = np.concatenate([va[y[va] == k][:6] for k in range(10)])
        assert np.array_equal(np.bincount(y[query], minlength=10), np.full(10, 6))
        hog = extract(ims); pca = PCA(48).fit(hog[tr])
        params = read(dataset+'_selected.json')['Ext_SRC']['params']
        m = SparseRepresentation(**params).fit(pca.transform(hog[tr]), y[tr])
        x = pca.transform(hog[query]); x /= np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)
        for iterations in [160, 640]:
            start = time.perf_counter()
            a, diag = sparse_code(m.D, x, m.reg, iterations=iterations, tol=1e-8)
            pred = m.classes[m.residuals(x, a).argmin(1)]
            rows.append(dict(dataset=dataset, n_train=len(tr), n_validation_queries=len(query),
                class_counts=np.bincount(y[query], minlength=10).tolist(), selection='first six validation indices per class',
                iteration_cap=iterations, lambda_value=m.reg, validation_accuracy=float((pred == y[query]).mean()),
                mean_nonzero_coefficients=float((np.abs(a)>1e-6).sum(0).mean()),
                seconds=time.perf_counter()-start, **diag))
            np.savez_compressed(OUT/f'sparse_balanced_{dataset}_{iterations}.npz', index=query, y=y[query], prediction=pred)
            print('BALANCED SRC', rows[-1], flush=True)
    json_write(path, rows)


def report_figures():
    """Use saved predictions and a clearly identified synthetic teaching example."""
    from algorithms_extended import KMeansPrototype, LVQ, NearestSubspace
    rng = np.random.default_rng(20261022)
    a = rng.normal(size=(100, 2))@np.array([[1.3, .6], [0, .22]])+[-.8, -.35]
    b = rng.normal(size=(100, 2))@np.array([[1.1, -.65], [0, .23]])+[.8, .7]
    x = np.r_[a, b]; y = np.repeat([0, 1], 100)
    xx, yy = np.meshgrid(np.linspace(-4, 4, 220), np.linspace(-3, 3, 180)); grid = np.c_[xx.ravel(), yy.ravel()]
    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    models = [None, KMeansPrototype(3), LVQ(3, epochs=30), NearestSubspace(1)]
    for ax, title, m in zip(axes.ravel(), ['每类一个均值', '每类三个聚类原型', 'LVQ监督调整原型', '每类一维仿射子空间'], models):
        if m is None:
            centers = np.array([a.mean(0), b.mean(0)]); p = ((grid[:, None]-centers)**2).sum(2).argmin(1)
        else:
            m.fit(x, y); p = m.predict(grid)
        ax.contourf(xx, yy, p.reshape(xx.shape), levels=[-.5, .5, 1.5], colors=['#eaf0fa', '#faeee7'])
        ax.scatter(*a.T, s=9, c='#3565ad', alpha=.7); ax.scatter(*b.T, s=9, c='#bf7046', alpha=.7)
        if isinstance(m, NearestSubspace):
            for mean, basis in m.subspaces:
                line = mean+np.array([[-5], [5]])*basis[0]; ax.plot(*line.T, c='#263746', lw=2)
        else:
            centers = centers if m is None else np.concatenate(m.centers) if hasattr(m, 'centers') else m.p
            ax.scatter(*centers.T, marker='X', s=85, c='#263746', edgecolors='white', linewidths=.8)
        ax.set(xlim=(-4, 4), ylim=(-3, 3), title=title, xlabel='特征1', ylabel='特征2')
    fig.suptitle('原型与子空间：同一二维教学样本，不同的几何假设', y=1.01)
    fig.tight_layout(); save(fig, 'prototype_geometry')

    rows = {r['name']: r for r in read('mnist_benchmark.json')}
    fig, axes = plt.subplots(2, 2, figsize=(10, 8.4))
    for ax, key in zip(axes.ravel(), ['Ext_RBF_Network', 'Ext_ELM', 'Ext_NMF', 'Ext_AdaBoost_SAMME']):
        cm = np.array(rows[key]['confusion']); im = ax.imshow(cm/cm.sum(1, keepdims=True), vmin=0, vmax=1, cmap='Blues')
        for i, j in np.ndindex(cm.shape):
            if cm[i, j] and (i == j or cm[i, j] >= 20):
                ax.text(j, i, str(cm[i, j]), ha='center', va='center', fontsize=7, color='white' if cm[i,j]/cm[i].sum()>.55 else '#263746')
        ax.set(title=f"{LABELS[key]}  {100*rows[key]['accuracy']:.2f}%", xlabel='预测类别', ylabel='真实类别', xticks=range(10), yticks=range(10))
    fig.tight_layout(); fig.colorbar(im, ax=axes.ravel().tolist(), fraction=.025, pad=.03, label='按真实类别归一化比例')
    save(fig, 'expanded_confusions')

    curves = read('learning_curves.json'); fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, dataset, title in zip(axes, ['course', 'mnist'], ['课程数据集', '标准MNIST']):
        for key, color in zip(['Ext_LVQ', 'Ext_GMM', 'Ext_ELM'], ['#3565ad', '#bf7046', '#568366']):
            r = [r for r in curves if r['dataset'] == dataset and r['name'] == key]
            r.sort(key=lambda z: z['n_train'])
            ax.plot([v['n_train'] for v in r], [100*v['accuracy'] for v in r], '-o', label=LABELS[key], color=color)
        ax.set(title=title, xlabel='实际训练样本数', ylabel='固定验证集准确率 / %'); ax.grid(axis='y', color='#e5e9ee'); ax.legend(fontsize=8)
    fig.tight_layout(); save(fig, 'expanded_learning')


def prediction_results_figure():
    """Continuous official test indices; predictions come from saved records."""
    with np.load(ROOT/'data'/'mnist_subset_processed.npz') as data:
        images, truth = data['test'][:24], data['test_y'][:24]
    with np.load(ROOT/'results'/'mnist_MLP_predictions.npz') as data:
        assert np.array_equal(data['y'][:24], truth)
        mlp = data['prediction'][:24]
    with np.load(OUT/'mnist_Ext_RBF_Network_predictions.npz') as data:
        assert np.array_equal(data['index'][:24], np.arange(24))
        assert np.array_equal(data['y'][:24], truth)
        rbf = data['prediction'][:24]
    fig, axes = plt.subplots(6, 4, figsize=(8.2, 10))
    for i, ax in enumerate(axes.ravel()):
        ax.imshow(1-images[i], cmap='gray', vmin=0, vmax=1)
        wrong = mlp[i] != truth[i] or rbf[i] != truth[i]
        ax.set_title(f'#{i}  t={truth[i]}  M={mlp[i]}  R={rbf[i]}', fontsize=12,
                     color='#a63d32' if wrong else '#263746')
        ax.axis('off')
    fig.suptitle('连续测试样本的真实识别结果：MLP与RBF网络', fontsize=13)
    fig.tight_layout(); save(fig, 'prediction_results')


def teaching_case_figures():
    """Case-study views of unchanged saved predictions and training records."""
    original = json.loads((ROOT/'results'/'mnist_benchmark.json').read_text(encoding='utf8'))
    knn = next(x for x in original if x['name'] == 'Weighted_kNN')
    gmm = next(x for x in read('mnist_benchmark.json') if x['name'] == 'Ext_GMM')
    for name, record, caption in [('knn', knn, '加权kNN'), ('gmm', gmm, '高斯混合分类器')]:
        cm = np.array(record['confusion'])
        fig, ax = plt.subplots(figsize=(7.4, 6.4)); im = ax.imshow(cm, cmap='Blues')
        for i, j in np.ndindex(cm.shape):
            ax.text(j, i, str(cm[i, j]), ha='center', va='center', fontsize=9,
                    color='white' if cm[i,j] > cm.max()*.55 else '#263746')
        ax.set(xticks=range(10), yticks=range(10), xlabel='预测类别', ylabel='真实类别',
               title=f"{caption}：MNIST官方10000张测试图\n{record['correct']}/10000，准确率{100*record['accuracy']:.2f}%")
        fig.colorbar(im, ax=ax, label='图像张数'); fig.tight_layout(); save(fig, 'case_'+name+'_confusion')
    with np.load(ROOT/'data'/'mnist_subset_processed.npz') as d:
        images, y = d['test'][:24], d['test_y'][:24]
    with np.load(ROOT/'results'/'mnist_Weighted_kNN_predictions.npz') as d:
        assert np.array_equal(y, d['y'][:24]); pred = d['prediction'][:24]
    fig, axes = plt.subplots(6, 4, figsize=(8.2, 10))
    for i, ax in enumerate(axes.ravel()):
        ax.imshow(1-images[i], cmap='gray', vmin=0, vmax=1); ax.axis('off')
        ax.set_title(f'#{i}  真实{y[i]}  预测{pred[i]}', fontsize=12,
                     color='#a63d32' if y[i] != pred[i] else '#263746')
    fig.suptitle('加权kNN：连续前24张MNIST测试图的实际预测', fontsize=14)
    fig.tight_layout(); save(fig, 'case_knn_predictions')
    tune = [x for x in read('mnist_tuning.json') if x['name'] == 'Ext_GMM']
    fig, ax = plt.subplots(figsize=(7.5, 3.8)); x = [v['params']['components'] for v in tune]
    a = [100*v['validation_accuracy'] for v in tune]
    ax.plot(range(3), a, '-o', color='#3565ad'); ax.set_xticks(range(3), x)
    for i, v in enumerate(a): ax.annotate(f'{v:.1f}%', (i,v), xytext=(0,9), textcoords='offset points', ha='center')
    ax.set(xlabel='每类高斯分量数', ylabel='验证准确率 / %', ylim=(92.5,97),
           title='GMM分量数对照：固定训练5000张、验证1000张及正则参数')
    ax.grid(axis='y', color='#e5e9ee'); fig.tight_layout(); save(fig, 'case_gmm_parameters')
    history = json.loads((ROOT/'results'/'training_histories.json').read_text(encoding='utf8'))
    fig, ax = plt.subplots(figsize=(8, 3.8))
    for key, label in [('mnist_MLP','6000张MLP'),('mnist_full_MLP','60000张MLP')]:
        h = next(v for v in history if v['name'] == key)
        ax.plot(np.arange(1,len(h['values'])+1),h['values'],label=label)
    ax.set(xlabel='训练轮数', ylabel='轮末训练交叉熵 + L2', title='保存模型中的MLP训练记录')
    ax.legend(); ax.grid(axis='y',color='#e5e9ee'); fig.tight_layout(); save(fig, 'case_mlp_training')


def show_case(name):
    """Print saved selections and recompute predictions with an existing model."""
    with np.load(ROOT/'data'/'mnist_subset_processed.npz') as d:
        images, y = d['test'], d['test_y']
    if name == 'gmm':
        print('GMM / SAVED EXPERIMENT AND MODEL RELOAD', flush=True)
        print('Validation: 5000 train / 1000 validation; HOG -> PCA48', flush=True)
        for r in read('mnist_tuning.json'):
            if r['name'] == 'Ext_GMM':
                print(f"components={r['params']['components']:2d}  reg={r['params']['reg']:.2f}  validation={100*r['validation_accuracy']:.2f}%", flush=True)
        row = next(r for r in read('mnist_benchmark.json') if r['name']=='Ext_GMM')
        key, predpath = 'mnist_Ext_GMM', OUT/'mnist_Ext_GMM_predictions.npz'
    else:
        key = 'mnist_Weighted_kNN' if name=='knn' else 'mnist_MLP'
        row = next(r for r in json.loads((ROOT/'results'/'mnist_benchmark.json').read_text(encoding='utf8')) if r['name']==('Weighted_kNN' if name=='knn' else 'MLP'))
        predpath = ROOT/'results'/(key+'_predictions.npz')
        print(name.upper()+' / SAVED EXPERIMENT AND MODEL RELOAD', flush=True)
        print('Selected parameters: '+str(row['params']), flush=True)
    print('Refit: 6000 training images; official test: 10000 images', flush=True)
    with predpath.open('rb') as f:
        saved = np.load(f); prediction = saved['prediction'].copy(); truth = saved['y'].copy()
    assert np.array_equal(truth, y)
    computed = metrics(y, prediction)
    assert computed['correct'] == row['correct'] and computed['confusion'] == row['confusion']
    with (ROOT/'models'/(key+'.pkl')).open('rb') as f: pipeline = pickle.load(f)
    actual = pipeline.predict(images[:24]); assert np.array_equal(actual, prediction[:24])
    print(f"Official test: {computed['correct']}/{len(y)}  accuracy={100*computed['accuracy']:.2f}%  macro-F1={computed['macro_f1']:.4f}", flush=True)
    print('Loaded model: first 24 predictions match the saved record (24/24)', flush=True)
    print(' index : '+ ' '.join(f'{i:2d}' for i in range(12)), flush=True)
    print(' truth : '+ ' '.join(f'{int(v):2d}' for v in y[:12]), flush=True)
    print(' predict: '+ ' '.join(f'{int(v):2d}' for v in actual[:12]), flush=True)
    print('Model prediction completed.', flush=True)


def setup():
    for name in ['simsun.ttc', 'msyh.ttc']:
        path = Path('C:/Windows/Fonts')/name
        if path.exists():
            font_manager.fontManager.addfont(str(path)); font = font_manager.FontProperties(fname=str(path)).get_name(); break
    else:
        font = 'DejaVu Sans'
    plt.rcParams.update({'font.family': [font, 'DejaVu Sans'], 'axes.unicode_minus': False,
        'font.size': 11, 'axes.titlesize': 12, 'axes.labelsize': 11, 'savefig.dpi': 240,
        'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': False})
    FIG.mkdir(parents=True, exist_ok=True)


def save(fig, name):
    fig.savefig(FIG/(name+'.png'), bbox_inches='tight', facecolor='white')
    fig.savefig(FIG/(name+'.svg'), bbox_inches='tight', facecolor='white')
    plt.close(fig)


def comparison_figure():
    rows = read('mnist_benchmark.json')
    old = json.loads((ROOT/'results'/'mnist_benchmark.json').read_text(encoding='utf8'))
    rows = rows+[dict(r, legacy=True) for r in old]
    rows = sorted(rows, key=lambda r: r['accuracy'])
    fig, ax = plt.subplots(figsize=(10, 9))
    for i, r in enumerate(rows):
        color = '#7f8b98' if r.get('legacy') else '#3565ad'
        label = ('原有 '+r['name']) if r.get('legacy') else LABELS[r['name']]
        ax.plot(r['accuracy']*100, i, marker='o', linestyle='none', markersize=5, color=color)
        lo, hi = r['wilson95']; ax.errorbar(r['accuracy']*100, i,
            xerr=np.array([[(r['accuracy']-lo)*100], [(hi-r['accuracy'])*100]]), fmt='none', color='#263746', capsize=2, linewidth=1)
        ax.text(hi*100+.20, i, f"{r['accuracy']*100:.2f}%", va='center', fontsize=9)
    ax.set_yticks(range(len(rows)), [('原有 '+r['name']) if r.get('legacy') else LABELS[r['name']] for r in rows])
    ax.set_xlim(80, 100); ax.set_xlabel('官方测试准确率 / %（同一10000张测试图）')
    ax.set_title('标准MNIST：新增方法与原有受控实验比较\n5000训练 + 1000验证；选参后6000张重训练')
    ax.grid(axis='x', color='#e5e9ee'); ax.set_axisbelow(True)
    fig.text(.02, -.005, '灰色：原有记录；蓝色：新增记录。误差线为Wilson 95%区间。字典预算与特征差异见结果表。', fontsize=9)
    fig.tight_layout(); save(fig, 'mnist_comparison')


def generalization_figure():
    cross = read('cross_domain.json'); names = list(dict.fromkeys(r['name'] for r in cross))
    course = {r['name']: r for r in read('course_benchmark.json')}; mnist = {r['name']: r for r in read('mnist_benchmark.json')}
    a = np.array([[course[n]['accuracy'], next(r['accuracy'] for r in cross if r['name'] == n and r['direction'] == 'course_to_mnist'),
        mnist[n]['accuracy'], next(r['accuracy'] for r in cross if r['name'] == n and r['direction'] == 'mnist_to_course')] for n in names])*100
    fig, ax = plt.subplots(figsize=(9.5, 4.6)); im = ax.imshow(a, cmap='Blues', vmin=50, vmax=100, aspect='auto')
    for i, j in np.ndindex(a.shape):
        ax.text(j, i, f'{a[i,j]:.2f}%', ha='center', va='center', color='white' if a[i,j] > 82 else '#152d4a')
    ax.set_yticks(range(len(names)), [LABELS[n] for n in names]); ax.set_xticks(range(4), ['课程→课程', '课程→MNIST', 'MNIST→MNIST', 'MNIST→课程'])
    ax.set_title('同来源识别与跨来源泛化：冻结模型的实际结果'); fig.colorbar(im, ax=ax, label='准确率 / %')
    fig.tight_layout(); save(fig, 'cross_domain')


def features_figure():
    rows = [r for r in read('feature_ablations.json') if r['dataset'] == 'mnist']
    names = list(dict.fromkeys(r['name'] for r in rows)); fig, axes = plt.subplots(2, 2, figsize=(10, 6.7), sharex=True)
    for ax, name in zip(axes.ravel(), names):
        data = [r for r in rows if r['name'] == name]
        ax.plot(range(4), [100*r['accuracy'] for r in data], marker='o', color='#3565ad')
        for i, r in enumerate(data): ax.annotate(f"{r['accuracy']*100:.1f}", (i, r['accuracy']*100), xytext=(0, 7), textcoords='offset points', ha='center', fontsize=9)
        ax.set_title(LABELS[name]); ax.set_ylabel('验证准确率 / %'); ax.grid(axis='y', color='#e5e9ee'); ax.margins(y=.25)
        ax.set_xticks(range(4), ['PCA16', 'PCA48', 'PCA96', 'HOG324'])
    fig.suptitle('表示维数并非越高越好：相同分类器参数的MNIST验证实验', y=1.02)
    fig.tight_layout(); save(fig, 'feature_ablation')


def training_figure():
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.5))
    for ax, name, label in zip(axes.ravel()[:3], ['Ext_Logistic_OVR', 'Ext_Gradient_Boosting', 'Ext_AdaBoost_SAMME'],
            ['Bernoulli交叉熵 + L2', '多项交叉熵', '累计集成训练错误率']):
        values = read('mnist_'+name+'_history.json')
        if name == 'Ext_AdaBoost_SAMME': values = [r['training_error'] for r in values]
        ax.plot(np.arange(1, len(values)+1), values, color='#3565ad'); ax.set_title(LABELS[name]); ax.set_ylabel(label); ax.set_xlabel('训练轮次 / 记录'); ax.grid(color='#e5e9ee')
    ax = axes.ravel()[3]
    for record in read('mnist_Ext_GMM_diagnostics.json'):
        a = record['mean_log_likelihood']; ax.plot(range(1, len(a)+1), a, linewidth=1, label=str(record['class']))
    ax.set_title('GMM：各类别EM似然'); ax.set_ylabel('平均对数似然'); ax.set_xlabel('EM迭代'); ax.legend(ncol=5, fontsize=8, title='类别')
    fig.suptitle('保存模型的真实训练过程：各图纵轴含义不同', y=1.02)
    fig.tight_layout(); save(fig, 'training_histories')


def robustness_figure():
    old = json.loads((ROOT/'results'/'robustness.json').read_text(encoding='utf8')); rows = old+read('robustness.json')
    names = list(dict.fromkeys(r['name'] for r in rows)); conditions = ['clean', 'shift_2px', 'rotation_15deg', 'noise_sigma_015', 'occlusion_6px']
    a = np.array([[next(r['accuracy'] for r in rows if r['name'] == n and r['condition'] == c) for c in conditions] for n in names])*100
    fig, ax = plt.subplots(figsize=(9.5, 6.3)); im = ax.imshow(a, cmap='Blues', vmin=20, vmax=100, aspect='auto')
    for i, j in np.ndindex(a.shape): ax.text(j, i, f'{a[i,j]:.1f}', ha='center', va='center', color='white' if a[i,j] > 73 else '#152d4a', fontsize=10)
    ax.set_yticks(range(len(names)), [LABELS.get(n, '原有 '+n) for n in names]); ax.set_xticks(range(5), ['干净', '右移2px', '旋转15°', '噪声σ=.15', '中心遮挡6×6'])
    ax.set_title('课程数据集：同一250张测试图的固定输入扰动'); fig.colorbar(im, ax=ax, label='准确率 / %')
    fig.tight_layout(); save(fig, 'robustness')




def main():
    parser = argparse.ArgumentParser(); parser.add_argument('--tree-features-only', action='store_true')
    parser.add_argument('--report-figures-only', action='store_true'); parser.add_argument('--sparse-balanced-only', action='store_true')
    parser.add_argument('--case-figures-only', action='store_true'); parser.add_argument('--show-case',choices=['knn','gmm','mlp']); args = parser.parse_args()
    with threadpool_limits(2):
        if args.show_case:
            show_case(args.show_case); return
        if args.case_figures_only:
            setup(); teaching_case_figures(); return
        if args.sparse_balanced_only:
            balanced_sparse_convergence(); return
        if args.report_figures_only:
            setup(); report_figures(); prediction_results_figure(); return
        tree_representation_study()
        if args.tree_features_only: return
        paired_errors(); sparse_convergence(); setup()
        comparison_figure(); generalization_figure(); features_figure(); training_figure(); robustness_figure()
        prediction_results_figure()
    print('Updated figures, paired errors and convergence records', flush=True)


if __name__ == '__main__': main()
