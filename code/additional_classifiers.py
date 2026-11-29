"""Additional classifiers implemented with NumPy; no external classifier calls."""
import math
import numpy as np
from classifiers import Classifier, distances, regularize as regularize_cov
from clustering import KMeans
from neural import Trainable


class LVQ(Classifier):
    def __init__(self, prototypes=3, epochs=25, lr=.04, seed=20261126):
        self.prototypes,self.epochs,self.lr,self.seed=prototypes,epochs,lr,seed
    def fit(self,x,y):
        codes=self.labels(y);rng=np.random.default_rng(self.seed);centers=[];labels=[]
        for c in range(self.c):
            ix=np.flatnonzero(codes==c);pick=rng.choice(ix,min(self.prototypes,len(ix)),replace=False)
            centers.extend(x[pick]);labels.extend([c]*len(pick))
        self.centers=np.array(centers,dtype=float);self.center_labels=np.array(labels)
        for epoch in range(self.epochs):
            rate=self.lr*(1-.9*epoch/max(self.epochs-1,1))
            for i in rng.permutation(len(x)):
                j=int(distances(x[i:i+1],self.centers).argmin())
                self.centers[j]+=rate*(1 if self.center_labels[j]==codes[i] else -1)*(x[i]-self.centers[j])
        return self
    def scores(self,x):
        d=distances(x,self.centers)
        return np.stack([-d[:,self.center_labels==c].min(1) for c in range(self.c)],axis=1)


class SOMClassifier(Classifier):
    def __init__(self, side=5, epochs=18, seed=20261126):self.side,self.epochs,self.seed=side,epochs,seed
    def fit(self,x,y):
        codes=self.labels(y);rng=np.random.default_rng(self.seed);m=self.side**2
        self.centers=np.array(x[rng.choice(len(x),m,replace=len(x)<m)],dtype=float)
        grid=np.array([(i,j) for i in range(self.side) for j in range(self.side)])
        grid_d=distances(grid,grid)
        for epoch in range(self.epochs):
            ratio=epoch/max(self.epochs-1,1);rate=.15*(.02/.15)**ratio;sigma=max(.5,self.side/2*(.5/(self.side/2))**ratio)
            for i in rng.permutation(len(x)):
                winner=int(distances(x[i:i+1],self.centers).argmin());neighborhood=np.exp(-grid_d[winner]/(2*sigma*sigma))
                self.centers+=rate*neighborhood[:,None]*(x[i]-self.centers)
        assigned=distances(x,self.centers).argmin(1);self.node_labels=np.zeros(m,dtype=int)
        for j in range(m):
            ix=np.flatnonzero(assigned==j)
            self.node_labels[j]=np.bincount(codes[ix],minlength=self.c).argmax() if len(ix) else codes[distances(self.centers[j:j+1],x).argmin()]
        return self
    def scores(self,x):
        labels=self.node_labels[distances(x,self.centers).argmin(1)]
        return np.eye(self.c)[labels]


class NearestSubspace(Classifier):
    def __init__(self, rank=4):self.rank=rank
    def fit(self,x,y):
        codes=self.labels(y);self.means=[];self.bases=[]
        for c in range(self.c):
            a=x[codes==c];mean=a.mean(0);_,_,v=np.linalg.svd(a-mean,full_matrices=False)
            self.means.append(mean);self.bases.append(v[:min(self.rank,len(a)-1,x.shape[1])].T)
        return self
    def scores(self,x):
        return np.stack([-np.sum(((x-m)-(x-m)@u@u.T)**2,axis=1) for m,u in zip(self.means,self.bases)],axis=1)


def logsumexp(a,axis=1):
    m=a.max(axis=axis,keepdims=True)
    return np.squeeze(m+np.log(np.exp(a-m).sum(axis=axis,keepdims=True)),axis=axis)


class GaussianMixtureClassifier(Classifier):
    def __init__(self, components=2, iterations=45, reg=.03, seed=20261126):self.components,self.iterations,self.reg,self.seed=components,iterations,reg,seed
    def fit(self,x,y):
        codes=self.labels(y);self.models=[];self.priors=[]
        for c in range(self.c):
            a=x[codes==c];k=min(self.components,len(a));km=KMeans(k=k,restarts=2,iterations=40,seed=self.seed+c).fit(a)
            means=km.centers.copy();var=np.tile(a.var(0)+self.reg,(k,1));pi=np.ones(k)/k
            for _ in range(self.iterations):
                logs=self.log_components(a,means,var,pi);r=np.exp(logs-logsumexp(logs)[:,None]);mass=np.maximum(r.sum(0),1e-10)
                means=(r.T@a)/mass[:,None];var=np.stack([(r[:,j,None]*(a-means[j])**2).sum(0)/mass[j]+self.reg for j in range(k)]);pi=mass/mass.sum()
            self.models.append((means,var,pi));self.priors.append(len(a)/len(x))
        return self
    @staticmethod
    def log_components(x,means,var,pi):
        return np.stack([np.log(pi[j])-.5*np.sum(np.log(2*np.pi*var[j])+(x-means[j])**2/var[j],axis=1) for j in range(len(pi))],axis=1)
    def scores(self,x):return np.stack([logsumexp(self.log_components(x,*model))+np.log(prior) for model,prior in zip(self.models,self.priors)],axis=1)


class StudentTClassifier(Classifier):
    def __init__(self, df=4, iterations=25, shrink=.2):self.df,self.iterations,self.shrink=df,iterations,shrink
    def fit(self,x,y):
        codes=self.labels(y);self.models=[];d=x.shape[1]
        for c in range(self.c):
            a=x[codes==c];mean=a.mean(0);cov=regularize_cov((a-mean).T@(a-mean)/len(a),self.shrink)
            for _ in range(self.iterations):
                delta=a-mean;mahal=np.einsum('ij,ji->i',delta,np.linalg.solve(cov,delta.T));w=(self.df+d)/(self.df+mahal)
                mean=(w[:,None]*a).sum(0)/w.sum();delta=a-mean
                cov=regularize_cov(delta.T@(w[:,None]*delta)/len(a),self.shrink)
            inv=np.linalg.solve(cov,np.eye(d));logdet=np.linalg.slogdet(cov)[1]
            self.models.append((mean,inv,logdet,np.log(len(a)/len(x))))
        return self
    def scores(self,x):
        d=x.shape[1];constant=math.lgamma((self.df+d)/2)-math.lgamma(self.df/2)-d/2*np.log(self.df*np.pi)
        return np.stack([prior+constant-.5*ld-(self.df+d)/2*np.log1p(np.maximum(np.einsum('ij,jk,ik->i',x-m,inv,x-m),0)/self.df) for m,inv,ld,prior in self.models],axis=1)


class PassiveAggressive(Classifier):
    def __init__(self, aggressiveness=.1, epochs=30, seed=20261126):self.aggressiveness,self.epochs,self.seed=aggressiveness,epochs,seed
    def fit(self,x,y):
        codes=self.labels(y)
        if self.c!=2:raise ValueError('PA-I currently supports two classes')
        z=np.c_[x,np.ones(len(x))];target=2*codes-1;self.w=np.zeros(z.shape[1]);rng=np.random.default_rng(self.seed)
        for _ in range(self.epochs):
            for i in rng.permutation(len(z)):
                loss=max(0,1-target[i]*(z[i]@self.w));tau=min(self.aggressiveness,loss/(z[i]@z[i]+1e-12));self.w+=tau*target[i]*z[i]
        return self
    def scores(self,x):
        a=np.c_[x,np.ones(len(x))]@self.w;return np.c_[-a,a]


class KernelPerceptron(Classifier):
    def __init__(self, gamma=.03, epochs=12, seed=20261126):self.gamma,self.epochs,self.seed=gamma,epochs,seed
    def fit(self,x,y):
        codes=self.labels(y)
        if self.c!=2:raise ValueError('Binary kernel perceptron')
        self.x=x.copy();self.target=2*codes-1;self.alpha=np.zeros(len(x));K=np.exp(-self.gamma*distances(x,x));rng=np.random.default_rng(self.seed)
        for _ in range(self.epochs):
            for i in rng.permutation(len(x)):
                if self.target[i]*(K[i]@(self.alpha*self.target))<=0:self.alpha[i]+=1
        return self
    def scores(self,x):
        a=np.exp(-self.gamma*distances(x,self.x))@(self.alpha*self.target);return np.c_[-a,a]


class KernelFisher(Classifier):
    def __init__(self, gamma=.03, reg=.1):self.gamma,self.reg=gamma,reg
    def fit(self,x,y):
        codes=self.labels(y)
        if self.c!=2:raise ValueError('Binary kernel Fisher')
        self.x=x.copy();K=np.exp(-self.gamma*distances(x,x));a=K[:,codes==0];b=K[:,codes==1];m0=a.mean(1);m1=b.mean(1)
        ca=a-m0[:,None];cb=b-m1[:,None];scatter=(ca@ca.T+cb@cb.T)/len(x)
        self.alpha=np.linalg.solve(scatter+self.reg*np.eye(len(x)),m1-m0)
        self.threshold=float(.5*(m0+m1)@self.alpha);return self
    def scores(self,x):
        a=np.exp(-self.gamma*distances(x,self.x))@self.alpha-self.threshold;return np.c_[-a,a]


class AdaBoostStumps(Classifier):
    def __init__(self, estimators=50):self.estimators=estimators
    def fit(self,x,y):
        codes=self.labels(y)
        if self.c!=2:raise ValueError('Binary AdaBoost')
        target=2*codes-1;weights=np.ones(len(x))/len(x);self.stumps=[]
        candidates=[]
        for j in range(x.shape[1]):
            for threshold in np.unique(np.quantile(x[:,j],np.linspace(.03,.97,19))):
                pred=np.where(x[:,j]<=threshold,1.,-1.);candidates.append((j,float(threshold),pred))
        predictions=np.stack([v[2] for v in candidates]);wrong=predictions!=target
        for _ in range(self.estimators):
            errors=wrong@weights;use_negative=errors>.5;best=int(np.minimum(errors,1-errors).argmin());error=float(min(errors[best],1-errors[best]));polarity=-1 if use_negative[best] else 1
            if error>=.5-1e-12:break
            alpha=.5*np.log((1-max(error,1e-12))/max(error,1e-12));j,threshold,pred=candidates[best];self.stumps.append((j,threshold,polarity,alpha))
            if error<1e-12:break
            weights*=np.exp(-alpha*target*pred*polarity);weights/=weights.sum()
        return self
    def scores(self,x):
        a=np.zeros(len(x))
        for j,t,p,w in self.stumps:a+=w*p*np.where(x[:,j]<=t,1.,-1.)
        return np.c_[-a,a]


class RegressionTree:
    def __init__(self, depth=2, min_leaf=12):self.depth,self.min_leaf=depth,min_leaf
    def fit(self,x,residual,hessian):self.root=self.grow(x,residual,hessian,0);return self
    def grow(self,x,r,h,depth):
        leaf=float(np.clip(r.sum()/max(h.sum(),1e-8),-5,5));node={'value':leaf}
        if depth>=self.depth or len(x)<2*self.min_leaf:return node
        best=float(np.sum((r-r.mean())**2));choice=None
        for j in range(x.shape[1]):
            for threshold in np.unique(np.quantile(x[:,j],np.linspace(.08,.92,11))):
                mask=x[:,j]<=threshold;n=int(mask.sum())
                if n<self.min_leaf or len(x)-n<self.min_leaf:continue
                cost=float(np.sum((r[mask]-r[mask].mean())**2)+np.sum((r[~mask]-r[~mask].mean())**2))
                if cost<best-1e-12:best=cost;choice=(j,float(threshold),mask)
        if choice is not None:
            j,t,m=choice;node.update(feature=j,threshold=t,left=self.grow(x[m],r[m],h[m],depth+1),right=self.grow(x[~m],r[~m],h[~m],depth+1))
        return node
    def predict(self,x):
        out=np.zeros(len(x))
        def walk(node,ix):
            if 'feature' not in node:out[ix]=node['value'];return
            mask=x[ix,node['feature']]<=node['threshold'];walk(node['left'],ix[mask]);walk(node['right'],ix[~mask])
        walk(self.root,np.arange(len(x)));return out


class LogisticGradientBoosting(Classifier):
    def __init__(self, estimators=45, learning_rate=.15, depth=2):self.estimators,self.learning_rate,self.depth=estimators,learning_rate,depth
    def fit(self,x,y):
        codes=self.labels(y)
        if self.c!=2:raise ValueError('Binary logistic boosting')
        prior=np.clip(codes.mean(),1e-6,1-1e-6);self.bias=float(np.log(prior/(1-prior)));a=np.full(len(x),self.bias);self.trees=[];self.history=[]
        for _ in range(self.estimators):
            p=1/(1+np.exp(-np.clip(a,-40,40)));tree=RegressionTree(self.depth).fit(x,codes-p,p*(1-p));a+=self.learning_rate*tree.predict(x);self.trees.append(tree)
            self.history.append(float(np.mean(np.logaddexp(0,a)-codes*a)))
        return self
    def scores(self,x):
        a=np.full(len(x),self.bias)
        for tree in self.trees:a+=self.learning_rate*tree.predict(x)
        return np.c_[-a,a]


class ExtraTrees(Classifier):
    def __init__(self, trees=25, depth=9, seed=20261126):self.trees,self.depth,self.seed=trees,depth,seed
    def fit(self,x,y):
        codes=self.labels(y);rng=np.random.default_rng(self.seed);self.nodes=[]
        def grow(a,b,depth):
            counts=np.bincount(b,minlength=self.c);node={'probs':(counts+1)/(len(b)+self.c)}
            if depth>=self.depth or len(b)<4 or np.count_nonzero(counts)==1:return node
            best=1-np.sum((counts/len(b))**2);choice=None
            for j in rng.choice(a.shape[1],max(1,int(np.sqrt(a.shape[1]))),replace=False):
                low,high=a[:,j].min(),a[:,j].max()
                if high<=low:continue
                for threshold in rng.uniform(low,high,3):
                    m=a[:,j]<=threshold;n=m.sum()
                    if n<2 or len(b)-n<2:continue
                    left=np.bincount(b[m],minlength=self.c);right=counts-left
                    cost=1-(np.sum(left*left)/n+np.sum(right*right)/(len(b)-n))/len(b)
                    if cost<best-1e-12:best=cost;choice=(int(j),float(threshold),m)
            if choice:
                j,t,m=choice;node.update(feature=j,threshold=t,left=grow(a[m],b[m],depth+1),right=grow(a[~m],b[~m],depth+1))
            return node
        for _ in range(self.trees):self.nodes.append(grow(x,codes,0))
        return self
    def scores(self,x):
        out=np.zeros((len(x),self.c))
        def walk(node,ix):
            if 'feature' not in node:out[ix]+=node['probs'];return
            m=x[ix,node['feature']]<=node['threshold'];walk(node['left'],ix[m]);walk(node['right'],ix[~m])
        for node in self.nodes:walk(node,np.arange(len(x)))
        return out/len(self.nodes)


class ReconstructionBase(Classifier):
    def __init__(self, atoms_per_class=100, reg=.05, seed=20261126):self.atoms_per_class,self.reg,self.seed=atoms_per_class,reg,seed
    def dictionary(self,x,y):
        codes=self.labels(y);rng=np.random.default_rng(self.seed);ix=np.concatenate([rng.choice(np.flatnonzero(codes==c),min(self.atoms_per_class,np.sum(codes==c)),replace=False) for c in range(self.c)])
        atoms=x[ix]/np.maximum(np.linalg.norm(x[ix],axis=1,keepdims=True),1e-10);self.D=atoms.T;self.atom_labels=codes[ix]
    def residual_scores(self,x,coefficients,normalized=False):
        scores=[]
        for c in range(self.c):
            mask=self.atom_labels==c;alpha=coefficients[mask];residual=np.linalg.norm(x.T-self.D[:,mask]@alpha,axis=0)
            if normalized:residual/=np.maximum(np.linalg.norm(alpha,axis=0),1e-10)
            scores.append(-residual)
        return np.stack(scores,axis=1)


class SparseRepresentation(ReconstructionBase):
    def fit(self,x,y):
        self.dictionary(x,y);self.L=max(float(np.linalg.eigvalsh(self.D@self.D.T)[-1]),1e-8);return self
    def scores(self,x):
        result=[]
        for start in range(0,len(x),64):
            a=x[start:start+64];a=a/np.maximum(np.linalg.norm(a,axis=1,keepdims=True),1e-10);alpha=np.zeros((self.D.shape[1],len(a)));z=alpha.copy();momentum=1.
            for _ in range(140):
                v=z-self.D.T@(self.D@z-a.T)/self.L;new=np.sign(v)*np.maximum(np.abs(v)-self.reg/self.L,0);next_m=(1+np.sqrt(1+4*momentum**2))/2;z=new+(momentum-1)/next_m*(new-alpha);alpha=new;momentum=next_m
            result.append(self.residual_scores(a,alpha))
        return np.concatenate(result)


class CollaborativeRepresentation(ReconstructionBase):
    def fit(self,x,y):
        self.dictionary(x,y);self.encoder=self.D.T@np.linalg.solve(self.D@self.D.T+self.reg*np.eye(x.shape[1]),np.eye(x.shape[1]));return self
    def scores(self,x):
        a=x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-10);alpha=self.encoder@a.T
        return self.residual_scores(a,alpha,normalized=True)


class SimpleRNN(Trainable):
    def __init__(self, hidden=12, epochs=60, reg=.001, lr=.001, seed=20261126, patience=10):self.hidden,self.epochs,self.reg,self.lr,self.seed,self.patience=hidden,epochs,reg,lr,seed,patience
    def initialize(self,x,c):
        rng=np.random.default_rng(self.seed);d=x.shape[2];h=self.hidden
        recurrent=rng.normal(0,1/np.sqrt(h),(h,h));u,_,v=np.linalg.svd(recurrent,full_matrices=False)
        self.params=[rng.normal(0,1/np.sqrt(d),(d,h)),.8*(u@v),np.zeros(h),rng.normal(0,1/np.sqrt(h),(h,c)),np.zeros(c)]
        self.params=[p.astype(np.float32) for p in self.params]
    def forward(self,x):
        w,u,b,v,a=self.params;states=[];previous=np.zeros((len(x),self.hidden),dtype=x.dtype)
        for t in range(x.shape[1]):previous=np.tanh(x[:,t]@w+previous@u+b);states.append(previous)
        states=np.stack(states,axis=1);pooled=states.mean(1);return pooled@v+a,(x,states,pooled)
    def loss_grad(self,x,y):
        from classifiers import softmax,cross_entropy_logits
        out,(x,states,pooled)=self.forward(x);w,u,b,v,a=self.params;delta=softmax(out);delta[np.arange(len(y)),y]-=1;delta/=len(y)
        dv=pooled.T@delta+self.reg*v;da=delta.sum(0);base=(delta@v.T)/x.shape[1];carry=np.zeros_like(base);dw=np.zeros_like(w);du=np.zeros_like(u);db=np.zeros_like(b)
        for t in range(x.shape[1]-1,-1,-1):
            dz=(base+carry)*(1-states[:,t]**2);previous=states[:,t-1] if t else np.zeros_like(dz);dw+=x[:,t].T@dz;du+=previous.T@dz;db+=dz.sum(0);carry=dz@u.T
        loss=cross_entropy_logits(out,y)+.5*self.reg*sum((p*p).sum() for p in [w,u,v])
        return loss,[dw+self.reg*w,du+self.reg*u,db,dv,da]

