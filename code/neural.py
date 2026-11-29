"""Explicit BP, 1-D convolution gradients, Adam and validation early stopping."""
import copy
import numpy as np
from classifiers import Classifier, Adam, softmax, cross_entropy_logits, distances


def conv_forward(x, w, b):
    k = len(w); pad = k//2
    xp = np.pad(x, ((0, 0), (pad, pad), (0, 0)))
    cols = np.lib.stride_tricks.sliding_window_view(xp, k, axis=1).transpose(0, 1, 3, 2)
    matrix = cols.reshape(-1, k*x.shape[2])
    out = (matrix@w.reshape(-1, w.shape[-1])+b).reshape(x.shape[0], x.shape[1], -1)
    return out, (x.shape, matrix)


def conv_backward(dout, w, cache):
    shape, cols = cache
    k, c, f = w.shape
    flat = dout.reshape(-1, f)
    dw = (cols.T@flat).reshape(w.shape)
    db = flat.sum(0)
    dxp = np.zeros((shape[0], shape[1]+k-1, c), dtype=dout.dtype)
    for j in range(k):
        dxp[:, j:j+shape[1]] += dout@w[j].T
    pad = k//2
    return dxp[:, pad:pad+shape[1]], dw, db


class Trainable(Classifier):
    def fit(self, x, y, validation=None):
        codes = self.labels(y)
        x = np.asarray(x, dtype=np.float32)
        self.initialize(x, self.c)
        rng = np.random.default_rng(self.seed)
        opt = Adam(self.params, self.lr)
        self.history = []
        best, stale, best_params = np.inf, 0, None
        for epoch in range(self.epochs):
            for ix in np.array_split(rng.permutation(len(x)), int(np.ceil(len(x)/128))):
                _, grads = self.loss_grad(x[ix], codes[ix])
                # Bound unstable steps without changing the objective being reported.
                norm = np.sqrt(sum(float((g*g).sum()) for g in grads))
                if norm > 10:
                    grads = [g*(10/norm) for g in grads]
                opt.step(self.params, grads)
            logits = self.scores(x)
            row = {'epoch': epoch+1, 'train_ce': cross_entropy_logits(logits, codes),
                   'train_accuracy': float((self.classes[logits.argmax(1)] == y).mean())}
            if validation is not None:
                vx, vy = validation
                out = self.scores(vx)
                vc = np.searchsorted(self.classes, vy)
                row.update(val_ce=cross_entropy_logits(out, vc),
                           val_accuracy=float((self.classes[out.argmax(1)] == vy).mean()))
                if row['val_ce'] < best-1e-5:
                    best, stale = row['val_ce'], 0
                    best_params = [p.copy() for p in self.params]
                    self.best_epoch = epoch+1
                else:
                    stale += 1
            self.history.append(row)
            if validation is not None and stale >= self.patience:
                break
        if best_params is not None:
            self.params = best_params
        else:
            self.best_epoch = self.epochs
        return self

    def scores(self, x):
        return np.concatenate([self.forward(np.asarray(x[i:i+256], dtype=np.float32))[0]
                               for i in range(0, len(x), 256)])


class MLP(Trainable):
    def __init__(self, hidden=96, epochs=100, reg=.0001, lr=.001, seed=20261104, patience=12):
        self.hidden, self.epochs, self.reg, self.lr, self.seed, self.patience = hidden, epochs, reg, lr, seed, patience

    def initialize(self, x, c):
        rng = np.random.default_rng(self.seed)
        self.params = [rng.normal(0, np.sqrt(2/x.shape[1]), (x.shape[1], self.hidden)).astype(np.float32),
                       np.zeros(self.hidden, dtype=np.float32),
                       rng.normal(0, np.sqrt(2/self.hidden), (self.hidden, c)).astype(np.float32),
                       np.zeros(c, dtype=np.float32)]

    def forward(self, x):
        w, b, v, a = self.params
        h = np.maximum(x@w+b, 0)
        return h@v+a, (x, h)

    def loss_grad(self, x, y):
        logits, (x, h) = self.forward(x)
        w, b, v, a = self.params
        d = softmax(logits); d[np.arange(len(y)), y] -= 1; d /= len(y)
        dh = (d@v.T)*(h > 0)
        loss = cross_entropy_logits(logits, y)+.5*self.reg*((w*w).sum()+(v*v).sum())
        return loss, [x.T@dh+self.reg*w, dh.sum(0), h.T@d+self.reg*v, d.sum(0)]


class CNN1D(Trainable):
    """Conv5-ReLU-AvgPool2 twice, flatten and softmax head; no DL framework."""
    def __init__(self, channels=8, epochs=70, reg=.0001, lr=.001, seed=20261104, patience=10):
        self.channels, self.epochs, self.reg, self.lr, self.seed, self.patience = channels, epochs, reg, lr, seed, patience

    def initialize(self, x, c):
        rng = np.random.default_rng(self.seed)
        a, b = self.channels, self.channels*2
        self.params = [rng.normal(0, np.sqrt(2/(5*x.shape[2])), (5, x.shape[2], a)), np.zeros(a),
                       rng.normal(0, np.sqrt(2/(5*a)), (5, a, b)), np.zeros(b),
                       rng.normal(0, np.sqrt(2/(x.shape[1]//4*b)), (x.shape[1]//4*b, c)), np.zeros(c)]
        self.params = [p.astype(np.float32) for p in self.params]

    def forward(self, x):
        w1, b1, w2, b2, w3, b3 = self.params
        z1, c1 = conv_forward(x, w1, b1)
        a1 = np.maximum(z1, 0)
        p1 = a1.reshape(len(x), -1, 2, a1.shape[2]).mean(2)
        z2, c2 = conv_forward(p1, w2, b2)
        a2 = np.maximum(z2, 0)
        p2 = a2.reshape(len(x), -1, 2, a2.shape[2]).mean(2)
        h = p2.reshape(len(x), -1)
        return h@w3+b3, (z1, c1, z2, c2, p2.shape, h)

    def loss_grad(self, x, y):
        out, (z1, c1, z2, c2, pshape, h) = self.forward(x)
        w1, b1, w2, b2, w3, b3 = self.params
        d = softmax(out); d[np.arange(len(y)), y] -= 1; d /= len(y)
        dw3, db3 = h.T@d+self.reg*w3, d.sum(0)
        dp2 = (d@w3.T).reshape(pshape)
        dz2 = np.repeat(dp2/2, 2, axis=1)*(z2 > 0)
        dp1, dw2, db2 = conv_backward(dz2, w2, c2)
        dz1 = np.repeat(dp1/2, 2, axis=1)*(z1 > 0)
        _, dw1, db1 = conv_backward(dz1, w1, c1)
        loss = cross_entropy_logits(out, y)+.5*self.reg*sum((w*w).sum() for w in [w1, w2, w3])
        return loss, [dw1+self.reg*w1, db1, dw2+self.reg*w2, db2, dw3, db3]


class ELM(Classifier):
    """Random tanh hidden features, regularized least-squares output."""
    def __init__(self, hidden=256, reg=.01, seed=20261104):
        self.hidden, self.reg, self.seed = hidden, reg, seed

    def fit(self, x, y):
        codes = self.labels(y); rng = np.random.default_rng(self.seed)
        self.w = rng.normal(0, 1/np.sqrt(x.shape[1]), (x.shape[1], self.hidden))
        self.b = rng.uniform(-1, 1, self.hidden)
        h = np.c_[np.tanh(x@self.w+self.b), np.ones(len(x))]
        penalty = np.eye(h.shape[1])*self.reg; penalty[-1, -1] = 0
        self.coef = np.linalg.solve(h.T@h+penalty, h.T@np.eye(self.c)[codes])
        return self

    def scores(self, x):
        return np.c_[np.tanh(x@self.w+self.b), np.ones(len(x))]@self.coef


class RBFNetwork(Classifier):
    def __init__(self, centers=96, gamma=1., reg=.01, seed=20261104):
        self.centers, self.gamma, self.reg, self.seed = centers, gamma, reg, seed

    def hidden(self, x):
        return np.exp(-self.gamma*distances(x, self.centers_)/x.shape[1])

    def fit(self, x, y):
        from clustering import KMeans
        codes = self.labels(y)
        self.centers_ = KMeans(self.centers, seed=self.seed, restarts=1, iterations=40).fit(x).centers
        h = np.c_[self.hidden(x), np.ones(len(x))]
        penalty = np.eye(h.shape[1])*self.reg; penalty[-1, -1] = 0
        self.coef = np.linalg.solve(h.T@h+penalty, h.T@np.eye(self.c)[codes])
        return self

    def scores(self, x):
        return np.c_[self.hidden(x), np.ones(len(x))]@self.coef
