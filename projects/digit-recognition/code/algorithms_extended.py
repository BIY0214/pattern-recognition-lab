"""Additional classifiers: explicit NumPy training and inference.

All randomness is local and seeded. No estimator or optimizer APIs are used.
Kernel/dictionary budgets are part of the estimator, not hidden test subsets.
"""
import numpy as np
from algorithms import Classifier, Adam, CART, distances, softmax, cross_entropy_logits


SEED = 20261022


def checked(x, y):
    x, y = np.asarray(x, dtype=float), np.asarray(y)
    if x.ndim != 2 or len(x) == 0 or y.ndim != 1 or len(y) != len(x):
        raise ValueError('Expected nonempty X[n,d] and matching y[n]')
    if x.shape[1] == 0 or not np.isfinite(x).all():
        raise ValueError('Features must be finite and nonempty')
    if len(np.unique(y)) < 2:
        raise ValueError('At least two classes are required')
    return x, y


def logsumexp(a, axis=1):
    m = np.max(a, axis=axis, keepdims=True)
    return (m + np.log(np.exp(a-m).sum(axis=axis, keepdims=True))).squeeze(axis)


def sigmoid(z):
    return np.exp(-np.logaddexp(0., -z))


def kmeans(x, clusters, rng, iterations=30):
    """K-means++ seeding, Lloyd updates; deterministic empty-cluster repair."""
    k = min(int(clusters), len(x))
    if k < 1:
        raise ValueError('clusters must be positive')
    centers = [x[int(rng.integers(len(x)))].copy()]
    best = distances(x, np.array(centers))[:, 0]
    for _ in range(1, k):
        i = int(rng.choice(len(x), p=best/best.sum())) if best.sum() > 1e-12 else int(rng.integers(len(x)))
        centers.append(x[i].copy())
        best = np.minimum(best, distances(x, x[i:i+1])[:, 0])
    centers = np.array(centers)
    for _ in range(iterations):
        d = distances(x, centers); labels = d.argmin(1)
        new = np.array([x[labels == j].mean(0) if np.any(labels == j)
                        else x[int(d.min(1).argmax())] for j in range(k)])
        if np.allclose(new, centers, atol=1e-7, rtol=0):
            centers = new; break
        centers = new
    return centers


def class_dictionary(x, codes, c, per_class, seed):
    rng = np.random.default_rng(seed)
    ix = np.concatenate([rng.permutation(np.flatnonzero(codes == k))[:per_class] for k in range(c)])
    return x[ix].copy(), codes[ix].copy(), ix


class KMeansPrototype(Classifier):
    """Class-conditional vector quantization; nearest learned center."""
    def __init__(self, prototypes=5, seed=SEED):
        self.prototypes, self.seed = prototypes, seed

    def fit(self, x, y):
        x, y = checked(x, y); codes = self.labels(y)
        rng = np.random.default_rng(self.seed)
        self.centers = [kmeans(x[codes == k], self.prototypes, rng) for k in range(self.c)]
        return self

    def scores(self, x):
        return -np.stack([distances(x, p).min(1) for p in self.centers], axis=1)


class LVQ(Classifier):
    """LVQ1: supervised attraction/repulsion of the winning prototype."""
    def __init__(self, prototypes=5, epochs=25, lr=.06, seed=SEED):
        self.prototypes, self.epochs, self.lr, self.seed = prototypes, epochs, lr, seed

    def fit(self, x, y):
        x, y = checked(x, y); codes = self.labels(y); rng = np.random.default_rng(self.seed)
        centers = [kmeans(x[codes == k], self.prototypes, rng) for k in range(self.c)]
        self.p = np.concatenate(centers)
        self.labels_ = np.concatenate([np.full(len(a), k) for k, a in enumerate(centers)])
        self.history = []
        for epoch in range(self.epochs):
            eta = self.lr * (1-epoch/max(self.epochs, 1))
            mistakes = 0
            for i in rng.permutation(len(x)):
                j = int(((self.p-x[i])**2).sum(1).argmin())
                correct = self.labels_[j] == codes[i]
                self.p[j] += eta * (1 if correct else -1) * (x[i]-self.p[j])
                mistakes += not correct
            self.history.append(int(mistakes))
        return self

    def scores(self, x):
        d = distances(x, self.p)
        return -np.stack([d[:, self.labels_ == k].min(1) for k in range(self.c)], axis=1)


class NearestSubspace(Classifier):
    """Class-specific affine PCA subspaces, minimum orthogonal residual."""
    def __init__(self, rank=8):
        self.rank = rank

    def fit(self, x, y):
        x, y = checked(x, y); codes = self.labels(y); self.subspaces = []
        for k in range(self.c):
            a = x[codes == k]; mean = a.mean(0)
            _, s, vt = np.linalg.svd(a-mean, full_matrices=False)
            r = min(self.rank, max(len(a)-1, 0), np.count_nonzero(s > 1e-10))
            self.subspaces.append((mean, vt[:r].copy()))
        return self

    def scores(self, x):
        cols = []
        for mean, basis in self.subspaces:
            z = x-mean
            cols.append(-np.maximum((z*z).sum(1)-((z@basis.T)**2).sum(1), 0))
        return np.stack(cols, axis=1)


class GaussianMixtureClassifier(Classifier):
    """Per-class diagonal-covariance GMM, log-domain EM and MAP rule."""
    def __init__(self, components=3, reg=.01, iterations=70, tol=1e-5, seed=SEED):
        self.components, self.reg, self.iterations, self.tol, self.seed = components, reg, iterations, tol, seed

    @staticmethod
    def log_components(x, means, var, weights):
        return np.stack([-.5*(np.log(2*np.pi*v).sum()+((x-m)**2/v).sum(1))+np.log(w)
                         for m, v, w in zip(means, var, weights)], axis=1)

    def fit(self, x, y):
        x, y = checked(x, y); codes = self.labels(y); rng = np.random.default_rng(self.seed)
        self.mixtures, self.diagnostics = [], []
        floor = max(self.reg * float(x.var(0).mean()), 1e-8)
        self.prior = np.bincount(codes, minlength=self.c)/len(x)
        for k in range(self.c):
            a = x[codes == k]; means = kmeans(a, self.components, rng)
            var = np.tile(np.maximum(a.var(0), floor), (len(means), 1))
            weights = np.full(len(means), 1/len(means)); history = []
            for step in range(self.iterations):
                logp = self.log_components(a, means, var, weights); normal = logsumexp(logp)
                resp = np.exp(logp-normal[:, None]); nk = resp.sum(0)
                # Vanishing components retain their parameters and a tiny weight.
                for j in range(len(means)):
                    if nk[j] > 1e-8:
                        means[j] = resp[:, j]@a/nk[j]
                        var[j] = np.maximum(resp[:, j]@((a-means[j])**2)/nk[j], floor)
                weights = np.maximum(nk, 1e-10); weights /= weights.sum()
                objective = float(logsumexp(self.log_components(a, means, var, weights)).mean())
                history.append(objective)
                if len(history) > 1 and abs(history[-1]-history[-2]) < self.tol*(1+abs(history[-2])):
                    break
            self.mixtures.append((means.copy(), var.copy(), weights.copy()))
            self.diagnostics.append({'class': int(self.classes[k]), 'mean_log_likelihood': history,
                                     'variance_floor': floor, 'iterations': step+1})
        return self

    def scores(self, x):
        return np.stack([logsumexp(self.log_components(x, *m))+np.log(p)
                         for m, p in zip(self.mixtures, self.prior)], axis=1)


def logistic_loss_grad(x, target, w, b, reg):
    z = x@w+b
    loss = np.mean(np.logaddexp(0., z)-target*z)+.5*reg*np.sum(w*w)
    delta = (sigmoid(z)-target)/target.size
    return float(loss), x.T@delta+reg*w, delta.sum(0)


class LogisticOVR(Classifier):
    """Independent Bernoulli likelihoods; a logistic-regression variant.

    Unlike multinomial Softmax these c sigmoids do not sum to one.
    """
    def __init__(self, reg=.001, epochs=100, lr=.02, seed=SEED):
        self.reg, self.epochs, self.lr, self.seed = reg, epochs, lr, seed

    def fit(self, x, y):
        x, y = checked(x, y); codes = self.labels(y); target = np.eye(self.c)[codes]
        self.w = np.zeros((x.shape[1], self.c)); self.b = np.zeros(self.c)
        opt = Adam([self.w, self.b], self.lr); rng = np.random.default_rng(self.seed); self.history = []
        for _ in range(self.epochs):
            for ix in np.array_split(rng.permutation(len(x)), max(1, int(np.ceil(len(x)/128)))):
                _, dw, db = logistic_loss_grad(x[ix], target[ix], self.w, self.b, self.reg)
                opt.step([self.w, self.b], [dw, db])
            self.history.append(logistic_loss_grad(x, target, self.w, self.b, self.reg)[0])
        return self

    def scores(self, x):
        return x@self.w+self.b


class PassiveAggressive(Classifier):
    """Multiclass PA-I, highest-scoring wrong class and capped analytic step."""
    def __init__(self, C=.1, epochs=30, seed=SEED):
        self.C, self.epochs, self.seed = C, epochs, seed

    def fit(self, x, y):
        x, y = checked(x, y); codes = self.labels(y); z = np.c_[x, np.ones(len(x))]
        self.w = np.zeros((z.shape[1], self.c)); rng = np.random.default_rng(self.seed); self.history = []
        for _ in range(self.epochs):
            loss_sum = 0.
            for i in rng.permutation(len(x)):
                score = z[i]@self.w; score[codes[i]] = -np.inf; wrong = int(score.argmax())
                loss = max(0., 1+z[i]@(self.w[:, wrong]-self.w[:, codes[i]]))
                tau = min(self.C, loss/(2*(z[i]@z[i])))
                self.w[:, codes[i]] += tau*z[i]; self.w[:, wrong] -= tau*z[i]
                loss_sum += loss
            self.history.append(loss_sum/len(x))
        return self

    def scores(self, x):
        return np.c_[x, np.ones(len(x))]@self.w


class KernelPerceptron(Classifier):
    """Multiclass dual perceptron on a fixed stratified training dictionary."""
    def __init__(self, gamma=.5, per_class=60, epochs=20, seed=SEED):
        self.gamma, self.per_class, self.epochs, self.seed = gamma, per_class, epochs, seed

    def kernel(self, a, b):
        return np.exp(-self.gamma*distances(a, b)/a.shape[1])

    def fit(self, x, y):
        x, y = checked(x, y); codes = self.labels(y)
        self.x, labels, self.selected_indices = class_dictionary(x, codes, self.c, self.per_class, self.seed)
        K = self.kernel(self.x, self.x); self.alpha = np.zeros((len(self.x), self.c))
        train_scores = np.zeros_like(self.alpha); rng = np.random.default_rng(self.seed); self.history = []
        for _ in range(self.epochs):
            errors = 0
            for i in rng.permutation(len(self.x)):
                p = int(train_scores[i].argmax())
                if p != labels[i]:
                    self.alpha[i, labels[i]] += 1; self.alpha[i, p] -= 1
                    train_scores[:, labels[i]] += K[:, i]; train_scores[:, p] -= K[:, i]; errors += 1
            self.history.append(errors)
            if errors == 0:
                break
        self.diagnostics = {'dictionary_size': len(self.x), 'input_training_size': len(x)}
        return self

    def scores(self, x):
        return np.concatenate([self.kernel(x[i:i+256], self.x)@self.alpha for i in range(0, len(x), 256)])


class KernelFisher(Classifier):
    """Exact regularized pairwise KFDA on a stratified training dictionary.

    a=(N+reg*I)^-1(m_a-m_b), N=sum K_c H_c K_c^T/n.
    This coefficient-space regularizer is explicitly reg*||a||^2.
    """
    def __init__(self, gamma=.5, reg=.1, per_class=40, seed=SEED):
        self.gamma, self.reg, self.per_class, self.seed = gamma, reg, per_class, seed

    def kernel(self, a, b):
        return np.exp(-self.gamma*distances(a, b)/a.shape[1])

    def fit(self, x, y):
        x, y = checked(x, y); codes = self.labels(y)
        self.x, labels, self.selected_indices = class_dictionary(x, codes, self.c, self.per_class, self.seed)
        K = self.kernel(self.x, self.x); self.pairs, self.diagnostics = [], []
        for a in range(self.c):
            for b in range(a+1, self.c):
                ix = np.flatnonzero((labels == a) | (labels == b)); sub = K[np.ix_(ix, ix)]
                mask = labels[ix] == a
                ma, mb = sub[:, mask].mean(1), sub[:, ~mask].mean(1)
                za, zb = sub[:, mask]-ma[:, None], sub[:, ~mask]-mb[:, None]
                N = (za@za.T+zb@zb.T)/len(ix); N += self.reg*np.eye(len(ix))
                coef = np.linalg.solve(N, ma-mb); bias = -.5*(ma+mb)@coef
                self.pairs.append((a, b, ix, coef, float(bias)))
                self.diagnostics.append({'a': a, 'b': b, 'normal_equation_residual': float(np.linalg.norm(N@coef-(ma-mb)))})
        return self

    def scores(self, x):
        out = np.zeros((len(x), self.c))
        for start in range(0, len(x), 256):
            K = self.kernel(x[start:start+256], self.x); votes = out[start:start+256]
            for a, b, ix, coef, bias in self.pairs:
                positive = K[:, ix]@coef+bias >= 0
                votes[:, a] += positive; votes[:, b] += ~positive
        return out


class WeightedStump(Classifier):
    """Weighted classification error, not unweighted CART resampling."""
    def fit(self, x, codes, weights, c):
        self.c = c; counts = np.bincount(codes, weights=weights, minlength=c)
        self.feature = None; self.label = int(counts.argmax()); best = weights.sum()-counts.max()
        target = np.eye(c)[codes]*weights[:, None]
        for f in range(x.shape[1]):
            thresholds = np.unique(np.quantile(x[:, f], np.linspace(.05, .95, 15)))
            masks = x[:, f, None] <= thresholds
            lc = masks.T@target; rc = counts-lc
            costs = weights.sum()-lc.max(1)-rc.max(1); j = int(costs.argmin())
            if costs[j] < best-1e-14:
                best = costs[j]; self.feature = f; self.threshold = float(thresholds[j])
                self.left, self.right = int(lc[j].argmax()), int(rc[j].argmax())
        return self

    def predict_codes(self, x):
        if self.feature is None:
            return np.full(len(x), self.label)
        return np.where(x[:, self.feature] <= self.threshold, self.left, self.right)


class AdaBoostSAMME(Classifier):
    def __init__(self, rounds=100, learning_rate=.8):
        self.rounds, self.learning_rate = rounds, learning_rate

    def fit(self, x, y):
        x, y = checked(x, y); codes = self.labels(y); weights = np.full(len(x), 1/len(x))
        self.models, self.history = [], []
        self.fallback = int(np.bincount(codes, minlength=self.c).argmax())
        scores = np.zeros((len(x), self.c))
        for _ in range(self.rounds):
            stump = WeightedStump().fit(x, codes, weights, self.c)
            pred = stump.predict_codes(x); wrong = pred != codes; error = float(weights@wrong)
            if error >= 1-1/self.c-1e-12:
                break
            alpha = self.learning_rate*(np.log((1-max(error, 1e-15))/max(error, 1e-15))+np.log(self.c-1))
            self.models.append((stump, alpha)); scores[np.arange(len(x)), pred] += alpha
            weights *= np.exp(alpha*wrong); weights /= weights.sum()
            self.history.append({'weighted_error': error, 'alpha': float(alpha),
                                 'training_error': float((scores.argmax(1) != codes).mean())})
            if error <= 1e-15:
                break
        return self

    def scores(self, x):
        out = np.zeros((len(x), self.c))
        if not self.models:
            out[:, self.fallback] = 1
        for stump, alpha in self.models:
            out[np.arange(len(x)), stump.predict_codes(x)] += alpha
        return out


class BaggingCART(Classifier):
    """Bootstrap aggregation, all features considered at each split."""
    def __init__(self, trees=15, max_depth=12, seed=SEED):
        self.trees, self.max_depth, self.seed = trees, max_depth, seed

    def fit(self, x, y):
        x, y = checked(x, y); self.labels(y); rng = np.random.default_rng(self.seed); self.models = []
        oob_sum = np.zeros((len(x), self.c)); oob_n = np.zeros(len(x))
        for t in range(self.trees):
            ix = rng.integers(len(x), size=len(x))
            model = CART(self.max_depth, 2, None, self.seed+t).fit(x[ix], y[ix]); self.models.append(model)
            oob = np.flatnonzero(np.bincount(ix, minlength=len(x)) == 0)
            out = model.scores(x[oob])
            for j, label in enumerate(model.classes):
                oob_sum[oob, np.flatnonzero(self.classes == label)[0]] += out[:, j]
            oob_n[oob] += 1
        valid = oob_n > 0
        self.diagnostics = {'oob_coverage': float(valid.mean()),
                            'oob_accuracy': float((self.classes[oob_sum[valid].argmax(1)] == y[valid]).mean()) if valid.any() else None}
        return self

    def scores(self, x):
        out = np.zeros((len(x), self.c))
        for model in self.models:
            s = model.scores(x)
            for j, label in enumerate(model.classes):
                out[:, np.flatnonzero(self.classes == label)[0]] += s[:, j]
        return out/len(self.models)


class ExtraTree(CART):
    """Uniform random cut per sampled feature; choose best Gini reduction."""
    def grow(self, x, y, depth):
        counts = np.bincount(y, minlength=self.c).astype(float)
        node = {'probs': (counts+1)/(len(y)+self.c)}
        if depth >= self.max_depth or len(y) < 2*self.min_leaf or np.count_nonzero(counts) == 1:
            return node
        feats = self.rng.choice(x.shape[1], min(x.shape[1], self.max_features), replace=False)
        best = 1-np.sum((counts/len(y))**2); choice = None
        for f in feats:
            lo, hi = x[:, f].min(), x[:, f].max()
            if hi <= lo:
                continue
            threshold = float(self.rng.uniform(lo, hi)); mask = x[:, f] <= threshold
            nl, nr = mask.sum(), (~mask).sum()
            if min(nl, nr) < self.min_leaf:
                continue
            lc = np.bincount(y[mask], minlength=self.c); rc = counts-lc
            cost = 1-(lc@lc/nl+rc@rc/nr)/len(y)
            if cost < best-1e-12:
                best = cost; choice = (int(f), threshold, mask)
        if choice is not None:
            f, t, mask = choice
            node.update(feature=f, threshold=t, left=self.grow(x[mask], y[mask], depth+1), right=self.grow(x[~mask], y[~mask], depth+1))
        return node


class ExtraTrees(BaggingCART):
    """Extremely randomized ensemble: no bootstrap, random thresholds."""
    def __init__(self, trees=41, max_depth=18, seed=SEED):
        super().__init__(trees, max_depth, seed)

    def fit(self, x, y):
        x, y = checked(x, y); self.labels(y)
        self.models = [ExtraTree(self.max_depth, 2, max(1, int(np.sqrt(x.shape[1]))), self.seed+t).fit(x, y)
                       for t in range(self.trees)]
        return self


class RegressionTree:
    """Vector-valued least-squares tree for multinomial functional gradients."""
    def __init__(self, depth=2, min_leaf=5):
        self.depth, self.min_leaf = depth, min_leaf

    def fit(self, x, residual):
        self.root = self.grow(x, residual, 0); return self

    def grow(self, x, r, depth):
        node = {'value': r.mean(0)}
        if depth >= self.depth or len(x) < 2*self.min_leaf:
            return node
        total = r.sum(0); best = total@total/len(x); choice = None
        for f in range(x.shape[1]):
            thresholds = np.unique(np.quantile(x[:, f], np.linspace(.1, .9, 9)))
            masks = x[:, f, None] <= thresholds; nl = masks.sum(0); nr = len(x)-nl
            sums = masks.T@r
            gain = (sums*sums).sum(1)/np.maximum(nl, 1)+((total-sums)**2).sum(1)/np.maximum(nr, 1)
            gain[(nl < self.min_leaf) | (nr < self.min_leaf)] = -np.inf
            j = int(gain.argmax())
            if gain[j] > best+1e-12:
                best = gain[j]; choice = (int(f), float(thresholds[j]), masks[:, j])
        if choice is not None:
            f, t, mask = choice
            node.update(feature=f, threshold=t, left=self.grow(x[mask], r[mask], depth+1), right=self.grow(x[~mask], r[~mask], depth+1))
        return node

    def predict(self, x):
        out = np.empty((len(x), len(self.root['value'])))
        def walk(node, ix):
            if 'feature' not in node:
                out[ix] = node['value']; return
            mask = x[ix, node['feature']] <= node['threshold']
            walk(node['left'], ix[mask]); walk(node['right'], ix[~mask])
        walk(self.root, np.arange(len(x))); return out


class GradientBoosting(Classifier):
    """First-order multinomial log-loss boosting, vector regression trees.

    No Newton leaf update/XGBoost mechanism is claimed. A training-only
    backtracking step ensures each accepted stage decreases cross-entropy.
    """
    def __init__(self, rounds=80, depth=2, learning_rate=.5):
        self.rounds, self.depth, self.learning_rate = rounds, depth, learning_rate

    def fit(self, x, y):
        x, y = checked(x, y); codes = self.labels(y); target = np.eye(self.c)[codes]
        self.bias = np.log(np.bincount(codes, minlength=self.c)/len(x)); self.bias -= self.bias.mean()
        logits = np.tile(self.bias, (len(x), 1)); self.models, self.history = [], [cross_entropy_logits(logits, codes)]
        for _ in range(self.rounds):
            tree = RegressionTree(self.depth).fit(x, target-softmax(logits)); update = tree.predict(x)
            eta = self.learning_rate
            while eta > 1e-8:
                loss = cross_entropy_logits(logits+eta*update, codes)
                if loss < self.history[-1]-1e-12:
                    break
                eta *= .5
            if eta <= 1e-8:
                break
            logits += eta*update; self.models.append((tree, eta)); self.history.append(float(loss))
        return self

    def scores(self, x):
        out = np.tile(self.bias, (len(x), 1))
        for tree, eta in self.models:
            out += eta*tree.predict(x)
        return out


def ridge_output(h, codes, c, reg):
    """Mean square loss + reg ||W||^2; leave output intercept unpenalized."""
    z = np.c_[h, np.ones(len(h))]; target = np.eye(c)[codes]
    penalty = np.eye(z.shape[1])*reg; penalty[-1, -1] = 0
    return np.linalg.solve(z.T@z/len(z)+penalty+1e-10*np.eye(z.shape[1]), z.T@target/len(z))


class RBFNetwork(Classifier):
    """K-means radial centers; global width; closed-form regularized head."""
    def __init__(self, centers=120, gamma=.5, reg=.001, seed=SEED):
        self.centers, self.gamma, self.reg, self.seed = centers, gamma, reg, seed

    def hidden(self, x):
        return np.exp(-self.gamma*distances(x, self.centers_)/x.shape[1])

    def fit(self, x, y):
        x, y = checked(x, y); codes = self.labels(y)
        self.centers_ = kmeans(x, self.centers, np.random.default_rng(self.seed))
        self.w = ridge_output(self.hidden(x), codes, self.c, self.reg)
        return self

    def scores(self, x):
        return np.c_[self.hidden(x), np.ones(len(x))]@self.w


class ExtremeLearningMachine(Classifier):
    """Fixed random tanh hidden layer; ridge solution for output weights."""
    def __init__(self, hidden=256, reg=.001, scale=1., seed=SEED):
        self.hidden, self.reg, self.scale, self.seed = hidden, reg, scale, seed

    def representation(self, x):
        return np.tanh(x@self.a+self.bias)

    def fit(self, x, y):
        x, y = checked(x, y); codes = self.labels(y); rng = np.random.default_rng(self.seed)
        self.a = rng.normal(size=(x.shape[1], self.hidden))*self.scale/np.sqrt(x.shape[1])
        self.bias = rng.uniform(-1, 1, self.hidden)
        self.w = ridge_output(self.representation(x), codes, self.c, self.reg)
        return self

    def scores(self, x):
        return np.c_[self.representation(x), np.ones(len(x))]@self.w


class RandomFourierRidge(ExtremeLearningMachine):
    """Explicit RBF-kernel approximation: a kernel-ridge variant, not new family."""
    def __init__(self, hidden=256, reg=.0001, gamma=.5, seed=SEED):
        self.hidden, self.reg, self.gamma, self.seed = hidden, reg, gamma, seed

    def fit(self, x, y):
        x, y = checked(x, y); codes = self.labels(y); rng = np.random.default_rng(self.seed)
        self.a = rng.normal(size=(x.shape[1], self.hidden))*np.sqrt(2*self.gamma/x.shape[1])
        self.bias = rng.uniform(0, 2*np.pi, self.hidden)
        self.w = ridge_output(self.representation(x), codes, self.c, self.reg)
        return self

    def representation(self, x):
        return np.sqrt(2/self.hidden)*np.cos(x@self.a+self.bias)


def sparse_code(dictionary, x, reg, iterations=120, tol=1e-5):
    """FISTA for .5 ||Da-x||^2 + reg ||a||_1; columns are independent queries."""
    D = dictionary; lipschitz = max(float(np.linalg.norm(D, 2)**2), 1e-12)
    coef = np.zeros((D.shape[1], len(x))); z = coef.copy(); momentum = 1.
    history = []
    for step in range(iterations):
        grad = D.T@(D@z-x.T); v = z-grad/lipschitz
        new = np.sign(v)*np.maximum(np.abs(v)-reg/lipschitz, 0)
        change = np.linalg.norm(new-coef)/max(1., np.linalg.norm(coef))
        next_momentum = (1+np.sqrt(1+4*momentum*momentum))/2
        z = new+(momentum-1)/next_momentum*(new-coef); coef = new; momentum = next_momentum
        if step == 0 or step == iterations-1 or change < tol:
            history.append(float(.5*np.sum((D@coef-x.T)**2)+reg*np.abs(coef).sum()))
        if change < tol:
            break
    grad = D.T@(D@coef-x.T)
    violation = np.where(np.abs(coef) > 1e-8, np.abs(grad+reg*np.sign(coef)), np.maximum(np.abs(grad)-reg, 0))
    return coef, {'iterations': step+1, 'relative_change': float(change),
                  'max_kkt_violation': float(violation.max()), 'objective_checkpoints': history}


class CollaborativeRepresentation(Classifier):
    """CRC-RLS: shared ridge code, class-specific normalized reconstruction."""
    def __init__(self, per_class=30, reg=.01, seed=SEED):
        self.per_class, self.reg, self.seed = per_class, reg, seed

    def fit(self, x, y):
        x, y = checked(x, y); codes = self.labels(y)
        a, self.labels_, self.selected_indices = class_dictionary(x, codes, self.c, self.per_class, self.seed)
        self.D = (a/np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-12)).T
        # Woodbury form solves in feature dimension, not dictionary dimension.
        self.projection = self.D.T@np.linalg.solve(self.D@self.D.T+self.reg*np.eye(x.shape[1]), np.eye(x.shape[1]))
        return self

    def encode(self, x):
        return self.projection@x.T

    def residuals(self, x, coef):
        cols = []
        for k in range(self.c):
            mask = self.labels_ == k; a = coef[mask]
            norm = np.linalg.norm(a, axis=0)
            cols.append(np.sum((x.T-self.D[:, mask]@a)**2, axis=0)/np.maximum(norm*norm, 1e-12))
        return np.stack(cols, axis=1)

    def scores(self, x):
        x = x/np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)
        return -self.residuals(x, self.encode(x))


class SparseRepresentation(CollaborativeRepresentation):
    """SRC with unconstrained Lasso/FISTA, unnormalized class residual rule.

    No explicit occlusion/error dictionary or exact basis-pursuit solver.
    """
    def __init__(self, per_class=30, reg=.02, iterations=120, seed=SEED):
        self.per_class, self.reg, self.iterations, self.seed = per_class, reg, iterations, seed

    def encode(self, x):
        return sparse_code(self.D, x, self.reg, self.iterations)[0]

    def residuals(self, x, coef):
        return np.stack([np.sum((x.T-self.D[:, self.labels_ == k]@coef[self.labels_ == k])**2, axis=0)
                         for k in range(self.c)], axis=1)

    def scores(self, x):
        return np.concatenate([super(SparseRepresentation, self).scores(x[i:i+128]) for i in range(0, len(x), 128)])


class MultinomialNB(Classifier):
    """Nonnegative feature mass with Laplace smoothing (fractional HOG counts)."""
    def __init__(self, alpha=.1):
        self.alpha = alpha

    def fit(self, x, y):
        x, y = checked(x, y)
        if (x < 0).any() or self.alpha <= 0:
            raise ValueError('Multinomial NB requires nonnegative features and positive alpha')
        codes = self.labels(y); sums = np.array([x[codes == k].sum(0)+self.alpha for k in range(self.c)])
        self.logp = np.log(sums/sums.sum(1, keepdims=True))
        self.logprior = np.log(np.bincount(codes, minlength=self.c)/len(x)); return self

    def scores(self, x):
        if (x < 0).any():
            raise ValueError('Multinomial NB requires nonnegative features')
        return x@self.logp.T+self.logprior


class NMFClassifier(Classifier):
    """Class-wise nonnegative bases; projected-gradient NNLS reconstruction.

    Multiplicative updates optimize Euclidean NMF on training samples only.
    """
    def __init__(self, rank=8, iterations=100, inference_iterations=80, seed=SEED):
        self.rank, self.iterations, self.inference_iterations, self.seed = rank, iterations, inference_iterations, seed

    def fit(self, x, y):
        x, y = checked(x, y)
        if (x < 0).any():
            raise ValueError('NMF requires nonnegative input')
        codes = self.labels(y); rng = np.random.default_rng(self.seed); self.bases, self.diagnostics = [], []
        for k in range(self.c):
            a = x[codes == k].T; r = min(self.rank, a.shape[1], a.shape[0])
            W = rng.uniform(.1, 1., (a.shape[0], r)); H = rng.uniform(.1, 1., (r, a.shape[1]))
            history = []
            for step in range(self.iterations):
                H *= (W.T@a)/np.maximum(W.T@W@H, 1e-12)
                W *= (a@H.T)/np.maximum(W@(H@H.T), 1e-12)
                norms = np.maximum(np.linalg.norm(W, axis=0), 1e-12); W /= norms; H *= norms[:, None]
                if step % 10 == 0 or step == self.iterations-1:
                    history.append(float(np.sum((a-W@H)**2)))
            self.bases.append(W); self.diagnostics.append({'class': int(self.classes[k]), 'squared_error': history})
        return self

    def scores(self, x):
        if (x < 0).any():
            raise ValueError('NMF requires nonnegative input')
        cols = []
        for W in self.bases:
            gram = W.T@W; rhs = W.T@x.T; step = 1/max(float(np.linalg.norm(gram, 2)), 1e-12)
            H = np.zeros((W.shape[1], len(x)))
            for _ in range(self.inference_iterations):
                H = np.maximum(H-step*(gram@H-rhs), 0)
            cols.append(-np.sum((x.T-W@H)**2, axis=0))
        return np.stack(cols, axis=1)
