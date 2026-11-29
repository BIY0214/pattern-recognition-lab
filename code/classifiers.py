"""NumPy classifiers with explicit training and prediction."""
import numpy as np


def softmax_loss_grad(x, y, w, b, reg):
    p = softmax(x@w+b)
    loss = cross_entropy_logits(x@w+b, y)+.5*reg*(w*w).sum()
    p[np.arange(len(y)), y] -= 1
    p /= len(y)
    return loss, x.T@p+reg*w, p.sum(0)

def distances(a, b):
    return np.maximum((a*a).sum(1)[:, None]+(b*b).sum(1)[None, :]-2*a@b.T, 0.)

def softmax(z):
    z = z-z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e/e.sum(axis=1, keepdims=True)

def cross_entropy_logits(z,y):
    """Stable exact softmax CE, without clipping a tiny true-class probability."""
    shifted=z-z.max(axis=1,keepdims=True)
    return float((np.log(np.exp(shifted).sum(axis=1))-shifted[np.arange(len(y)),y]).mean())

class Adam:
    """Own bias-corrected Adam update; state per parameter array."""
    def __init__(self, params, lr):
        self.m = [np.zeros_like(p) for p in params]
        self.v = [np.zeros_like(p) for p in params]
        self.t, self.lr = 0, lr

    def step(self, params, grads):
        self.t += 1
        for i, (p, g) in enumerate(zip(params, grads)):
            self.m[i] = .9*self.m[i]+.1*g
            self.v[i] = .999*self.v[i]+.001*g*g
            p -= self.lr*(self.m[i]/(1-.9**self.t))/(np.sqrt(self.v[i]/(1-.999**self.t))+1e-8)

class Classifier:
    def labels(self, y):
        self.classes, codes = np.unique(y, return_inverse=True)
        self.c = len(self.classes)
        return codes

    def predict(self, x):
        return self.classes[self.scores(x).argmax(1)]

class Centroid(Classifier):
    def fit(self, x, y):
        y = self.labels(y)
        self.means = np.array([x[y==k].mean(0) for k in range(self.c)])
        return self

    def scores(self, x):
        return -distances(x, self.means)

class KNN(Classifier):
    def __init__(self, k=3, weighted=False):
        self.k, self.weighted = k, weighted

    def fit(self, x, y):
        self.y = self.labels(y); self.x = x.copy()
        return self

    def scores(self, x):
        result = []
        for start in range(0, len(x), 128):
            d = distances(x[start:start+128], self.x)
            # Stable sorting fixes ties by training-row index.
            ix = np.argsort(d, axis=1, kind='stable')[:, :min(self.k, len(self.x))]
            w = 1/np.maximum(np.sqrt(np.take_along_axis(d, ix, axis=1)), 1e-9) if self.weighted else np.ones(ix.shape)
            votes = np.zeros((len(ix), self.c))
            for k in range(self.c):
                votes[:, k] = (w*(self.y[ix]==k)).sum(1)
            result.append(votes)
        return np.concatenate(result)

class GaussianNB(Classifier):
    def __init__(self, smoothing=.01):
        self.smoothing = smoothing

    def fit(self, x, y):
        y = self.labels(y)
        self.means = np.array([x[y==k].mean(0) for k in range(self.c)])
        floor = self.smoothing*max(float(x.var(0).mean()), 1e-8)
        self.var = np.array([x[y==k].var(0)+floor for k in range(self.c)])
        self.prior = np.array([(y==k).mean() for k in range(self.c)])
        return self

    def scores(self, x):
        return np.stack([-.5*(((x-m)**2/v).sum(1)+np.log(2*np.pi*v).sum())+np.log(p)
                         for m,v,p in zip(self.means,self.var,self.prior)], axis=1)

def regularize(cov, shrink):
    scale = max(float(np.trace(cov)/len(cov)), 1e-8)
    return (1-shrink)*cov+shrink*scale*np.eye(len(cov))+1e-8*np.eye(len(cov))

class GaussianDA(Classifier):
    """Shared covariance LDA or class-specific covariance QDA, MLE estimates."""
    def __init__(self, quadratic=False, shrink=.1):
        self.quadratic, self.shrink = quadratic, shrink

    def fit(self, x, y):
        y = self.labels(y)
        self.means = np.array([x[y==k].mean(0) for k in range(self.c)])
        centered = [x[y==k]-self.means[k] for k in range(self.c)]
        if self.quadratic:
            covs = [a.T@a/len(a) for a in centered]
        else:
            pool = sum(a.T@a for a in centered)/len(x)
            covs = [pool]*self.c
        covs = [regularize(c, self.shrink) for c in covs]
        self.inv = [np.linalg.solve(c, np.eye(len(c))) for c in covs]
        self.logdet = [np.linalg.slogdet(c)[1] for c in covs]
        self.prior = np.array([(y==k).mean() for k in range(self.c)])
        return self

    def scores(self, x):
        return np.stack([-.5*(np.einsum('ij,ij->i', (x-m)@v, x-m)+ld)+np.log(p)
                         for m,v,ld,p in zip(self.means,self.inv,self.logdet,self.prior)],axis=1)

class Perceptron(Classifier):
    def __init__(self, epochs=60, averaged=True, seed=20261014):
        self.epochs,self.averaged,self.seed = epochs,averaged,seed

    def fit(self, x, y):
        y = self.labels(y); z = np.c_[x,np.ones(len(x))]
        w = np.zeros((z.shape[1],self.c)); total = w.copy(); t = 0
        rng = np.random.default_rng(self.seed); self.history = []
        for epoch in range(self.epochs):
            mistakes = 0
            for i in rng.permutation(len(x)):
                p = np.argmax(z[i]@w)
                if p!=y[i]:
                    w[:,y[i]] += z[i]; w[:,p] -= z[i]; mistakes += 1
                total += w; t += 1
            self.history.append(mistakes)
        self.w = total/t if self.averaged else w
        return self

    def scores(self, x):
        return np.c_[x,np.ones(len(x))]@self.w

class LMSE(Classifier):
    def __init__(self, reg=.1):
        self.reg = reg

    def fit(self, x, y):
        y = self.labels(y); z = np.c_[x,np.ones(len(x))]
        target = 2*np.eye(self.c)[y]-1
        penalty = np.eye(z.shape[1])*self.reg; penalty[-1,-1] = 0
        self.w = np.linalg.solve(z.T@z+penalty,z.T@target)
        return self

    def scores(self, x):
        return np.c_[x,np.ones(len(x))]@self.w

class SoftmaxRegression(Classifier):
    def __init__(self, reg=.001, epochs=160, lr=.02, seed=20261014):
        self.reg,self.epochs,self.lr,self.seed = reg,epochs,lr,seed

    def fit(self, x, y):
        y = self.labels(y); self.w = np.zeros((x.shape[1],self.c)); self.b = np.zeros(self.c)
        opt = Adam([self.w,self.b],self.lr); self.history = []
        rng = np.random.default_rng(self.seed)
        for epoch in range(self.epochs):
            for ix in np.array_split(rng.permutation(len(x)),max(1,int(np.ceil(len(x)/128)))):
                loss,dw,db = softmax_loss_grad(x[ix],y[ix],self.w,self.b,self.reg)
                opt.step([self.w,self.b],[dw,db])
            self.history.append(float(softmax_loss_grad(x,y,self.w,self.b,self.reg)[0]))
        return self

    def scores(self, x):
        return x@self.w+self.b

class LinearSVM(Classifier):
    """OVR class-balanced hinge objective optimized with own Adam."""
    def __init__(self, reg=.001, epochs=200, lr=.01, seed=20261014):
        self.reg,self.epochs,self.lr,self.seed = reg,epochs,lr,seed

    def fit(self, x, y):
        y = self.labels(y); target = 2*np.eye(self.c)[y]-1
        balance = np.where(target>0,self.c/2,self.c/(2*(self.c-1)))
        self.w = np.zeros((x.shape[1],self.c)); self.b = np.zeros(self.c)
        opt = Adam([self.w,self.b],self.lr); self.history = []
        for _ in range(self.epochs):
            scores = x@self.w+self.b; margins = 1-target*scores
            delta = -target*balance*(margins>0)/(len(x)*self.c)
            opt.step([self.w,self.b],[x.T@delta+self.reg*self.w,delta.sum(0)])
            # Log both objective terms at the same post-update parameters.
            current_margins = 1-target*(x@self.w+self.b)
            self.history.append(float((balance*np.maximum(current_margins,0)).mean()+.5*self.reg*(self.w*self.w).sum()))
        return self

    def scores(self, x):
        return x@self.w+self.b

class CART(Classifier):
    """Greedy Gini CART; 15 empirical quantiles per feature as candidates."""
    def __init__(self,max_depth=10,min_leaf=3,max_features=None,seed=20261014):
        self.max_depth,self.min_leaf,self.max_features,self.seed = max_depth,min_leaf,max_features,seed

    def fit(self,x,y):
        y = self.labels(y); self.rng = np.random.default_rng(self.seed)
        self.root = self.grow(x,y,0); return self

    def grow(self,x,y,depth):
        counts = np.bincount(y,minlength=self.c).astype(float)
        node = {'probs':(counts+1)/(len(y)+self.c)}
        if depth>=self.max_depth or len(y)<2*self.min_leaf or np.count_nonzero(counts)==1: return node
        feats = np.arange(x.shape[1])
        if self.max_features:
            feats = self.rng.choice(feats,min(len(feats),self.max_features),replace=False)
        parent = 1-((counts/len(y))**2).sum(); best = parent
        choice = None
        for f in feats:
            thresholds = np.unique(np.quantile(x[:,f],np.linspace(.05,.95,15)))
            masks = x[:,f,None]<=thresholds[None,:]
            left_n = masks.sum(0); right_n = len(y)-left_n
            good = (left_n>=self.min_leaf)&(right_n>=self.min_leaf)
            if not good.any(): continue
            lc = np.stack([(masks*(y[:,None]==k)).sum(0) for k in range(self.c)],axis=1)
            rc = counts[None,:]-lc
            costs = 1-(np.sum(lc*lc,axis=1)/np.maximum(left_n,1)+np.sum(rc*rc,axis=1)/np.maximum(right_n,1))/len(y)
            costs[~good] = np.inf; j = int(costs.argmin())
            if costs[j]<best-1e-12:
                best = float(costs[j]); choice = (int(f),float(thresholds[j]),masks[:,j])
        if choice is None: return node
        f,t,mask = choice
        node.update(feature=f,threshold=t,left=self.grow(x[mask],y[mask],depth+1),right=self.grow(x[~mask],y[~mask],depth+1))
        return node

    def scores(self,x):
        out = np.zeros((len(x),self.c))
        def walk(node,ix):
            if 'feature' not in node: out[ix] = node['probs']; return
            mask = x[ix,node['feature']]<=node['threshold']
            walk(node['left'],ix[mask]); walk(node['right'],ix[~mask])
        walk(self.root,np.arange(len(x))); return out

class RandomForest(Classifier):
    def __init__(self,trees=31,max_depth=12,seed=20261014):
        self.trees,self.max_depth,self.seed = trees,max_depth,seed

    def fit(self,x,y):
        codes = self.labels(y); rng = np.random.default_rng(self.seed); self.models = []
        for t in range(self.trees):
            ix = rng.integers(len(x),size=len(x))
            model = CART(self.max_depth,2,int(np.sqrt(x.shape[1])),self.seed+t).fit(x[ix],y[ix])
            self.models.append(model)
        return self

    def scores(self,x):
        out = np.zeros((len(x),self.c))
        for model in self.models:
            for j,label in enumerate(model.classes):
                out[:,np.flatnonzero(self.classes==label)[0]] += model.scores(x)[:,j]
        return out/len(self.models)
