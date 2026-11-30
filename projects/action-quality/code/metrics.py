"""Classification and permutation-invariant clustering metrics."""
import numpy as np


def classification(y, prediction, classes=6):
    cm = np.zeros((classes, classes), dtype=int)
    np.add.at(cm, (y, prediction), 1)
    tp = np.diag(cm)
    precision = tp/np.maximum(cm.sum(0), 1)
    recall = tp/np.maximum(cm.sum(1), 1)
    f1 = 2*precision*recall/np.maximum(precision+recall, 1e-12)
    return {'accuracy': float(tp.sum()/len(y)), 'macro_precision': float(precision.mean()),
            'macro_recall': float(recall.mean()), 'macro_f1': float(f1.mean()),
            'confusion': cm.tolist(), 'precision': precision.tolist(), 'recall': recall.tolist(),
            'f1': f1.tolist(), 'n': len(y), 'correct': int(tp.sum())}


def clustering(y, labels):
    """ARI and NMI compare partitions; cluster IDs never treated as classes."""
    _, a = np.unique(y, return_inverse=True)
    _, b = np.unique(labels, return_inverse=True)
    cm = np.zeros((a.max()+1, b.max()+1), dtype=int)
    np.add.at(cm, (a, b), 1)
    n = len(y)
    comb = lambda x: np.sum(x*(x-1)/2)
    index = comb(cm); row = comb(cm.sum(1)); col = comb(cm.sum(0))
    expected = row*col/max(n*(n-1)/2, 1)
    denom = (row+col)/2-expected
    ari = (index-expected)/denom if abs(denom) > 1e-12 else 1.
    p = cm/n; u = p.sum(1); v = p.sum(0); independent = u[:, None]*v[None, :]
    good = p > 0
    mi = np.sum(p[good]*np.log(p[good]/independent[good]))
    entropy = -np.sum(u[u > 0]*np.log(u[u > 0]))-np.sum(v[v > 0]*np.log(v[v > 0]))
    return {'ari': float(ari), 'nmi': float(2*mi/entropy if entropy else 1.),
            'purity': float(cm.max(0).sum()/n), 'contingency': cm.tolist(), 'n': n}


def silhouette(x, labels):
    from classifiers import distances
    d = np.sqrt(distances(x, x))
    groups = np.unique(labels)
    if len(groups) < 2 or len(groups) >= len(x):
        return None
    scores = []
    for i in range(len(x)):
        same = labels == labels[i]
        if same.sum() == 1:
            scores.append(0.); continue
        a = d[i, same].sum()/(same.sum()-1)
        b = min(d[i, labels == c].mean() for c in groups if c != labels[i])
        scores.append((b-a)/max(a, b, 1e-12))
    return float(np.mean(scores))
