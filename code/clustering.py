"""Unsupervised clustering: labels are never consulted during fitting."""
import numpy as np
from classifiers import distances


def seed_centers(x, k, rng):
    centers = [x[int(rng.integers(len(x)))] .copy()]
    best = distances(x, np.array(centers))[:, 0]
    for _ in range(1, k):
        ix = int(rng.choice(len(x), p=best/best.sum())) if best.sum() > 1e-12 else int(rng.integers(len(x)))
        centers.append(x[ix].copy())
        best = np.minimum(best, distances(x, x[ix:ix+1])[:, 0])
    return np.array(centers)


class KMeans:
    def __init__(self, k=6, iterations=100, restarts=5, seed=20261104):
        self.k, self.iterations, self.restarts, self.seed = k, iterations, restarts, seed

    def fit(self, x):
        rng = np.random.default_rng(self.seed)
        best = np.inf
        for _ in range(self.restarts):
            centers = seed_centers(x, self.k, rng); history = []
            for step in range(self.iterations):
                d = distances(x, centers); codes = d.argmin(1)
                history.append(float(d.min(1).sum()))
                new = np.stack([x[codes == j].mean(0) if np.any(codes == j)
                                else x[int(d.min(1).argmax())] for j in range(self.k)])
                converged = np.max(abs(new-centers)) < 1e-7
                centers = new
                if converged:
                    break
            loss = float(distances(x, centers).min(1).sum())
            if loss < best:
                best = loss; self.centers = centers; self.history = history; self.inertia = loss
        return self

    def predict(self, x):
        return distances(x, self.centers).argmin(1)


class FuzzyCMeans:
    def __init__(self, k=6, m=2., iterations=100, seed=20261104):
        self.k, self.m, self.iterations, self.seed = k, m, iterations, seed

    def fit(self, x):
        if self.m <= 1:
            raise ValueError('m must exceed one')
        self.centers = seed_centers(x, self.k, np.random.default_rng(self.seed)); self.history = []
        for _ in range(self.iterations):
            u = self.membership(x); weights = u**self.m
            new = weights.T@x/np.maximum(weights.sum(0)[:, None], 1e-12)
            self.history.append(float((weights*distances(x, self.centers)).sum()))
            change = np.max(abs(new-self.centers)); self.centers = new
            if change < 1e-6:
                break
        return self

    def membership(self, x):
        d = np.maximum(distances(x, self.centers), 1e-15)
        w = d**(-1/(self.m-1))
        return w/w.sum(1, keepdims=True)

    def predict(self, x):
        return self.membership(x).argmax(1)


class DiagonalGMM:
    def __init__(self, k=6, iterations=100, reg=.001, seed=20261104):
        self.k, self.iterations, self.reg, self.seed = k, iterations, reg, seed

    def posterior(self, x):
        log = np.stack([-.5*(((x-m)**2/v).sum(1)+np.log(2*np.pi*v).sum())+np.log(p)
                        for m, v, p in zip(self.centers, self.variances, self.priors)], axis=1)
        top = log.max(1, keepdims=True)
        total = np.exp(log-top).sum(1, keepdims=True)
        return np.exp(log-top)/total, (top+np.log(total)).mean()

    def fit(self, x):
        init = KMeans(self.k, restarts=3, seed=self.seed).fit(x)
        self.centers = init.centers
        self.variances = np.tile(x.var(0)+self.reg, (self.k, 1))
        self.priors = np.ones(self.k)/self.k; self.history = []
        for _ in range(self.iterations):
            u, ll = self.posterior(x); self.history.append(float(ll))
            mass = np.maximum(u.sum(0), 1e-12)
            self.centers = u.T@x/mass[:, None]
            self.variances = np.stack([(u[:, j, None]*(x-self.centers[j])**2).sum(0)/mass[j]+self.reg
                                       for j in range(self.k)])
            self.priors = mass/mass.sum()
            if len(self.history) > 1 and abs(self.history[-1]-self.history[-2]) < 1e-6:
                break
        return self

    def predict(self, x):
        return self.posterior(x)[0].argmax(1)


class Leader:
    """Course sequential threshold clustering; order and radius both matter."""
    def __init__(self, radius=6.):
        self.radius = radius

    def fit(self, x):
        centers = [x[0].copy()]; self.training_labels = [0]
        for point in x[1:]:
            d = np.sum((np.array(centers)-point)**2, axis=1); j = int(d.argmin())
            if d[j] > self.radius**2:
                j = len(centers); centers.append(point.copy())
            self.training_labels.append(j)
        self.centers = np.array(centers)
        return self

    def predict(self, x):
        return distances(x, self.centers).argmin(1)


def ward_partition(x, k=6):
    """Exact agglomerative Ward merges on a declared small research subset."""
    n = len(x); active = {i: (x[i].copy(), 1, [i]) for i in range(n)}
    costs = distances(x, x)/2; np.fill_diagonal(costs, np.inf)
    costs = np.pad(costs, ((0, n-1), (0, n-1)), constant_values=np.inf)
    merges = []
    for new_id in range(n, 2*n-k):
        a, b = np.unravel_index(costs.argmin(), costs.shape)
        ma, na, ia = active.pop(a); mb, nb, ib = active.pop(b)
        merges.append([int(a), int(b), float(costs[a, b]), na+nb])
        mean = (na*ma+nb*mb)/(na+nb); size = na+nb
        costs[a, :] = costs[:, a] = np.inf; costs[b, :] = costs[:, b] = np.inf
        for j, (m, count, _) in active.items():
            costs[new_id, j] = costs[j, new_id] = size*count/(size+count)*np.sum((mean-m)**2)
        active[new_id] = (mean, size, ia+ib)
    labels = np.zeros(n, dtype=int)
    for j, (_, _, indices) in enumerate(active.values()):
        labels[indices] = j
    return labels, merges
