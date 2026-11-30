import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from algorithms import *
from features import PCA,hog,normalize,shift
from PIL import Image


def test_distances_reference():
    a=np.array([[1.,2.],[4.,-1.]]);b=np.array([[2.,-2.],[1.,2.]])
    assert np.allclose(distances(a,b),((a[:,None]-b[None])**2).sum(2))


def numerical_gradient(fun,p):
    g=np.zeros_like(p);eps=1e-5
    for ix in np.ndindex(p.shape):
        original=p[ix];p[ix]=original+eps;a=fun();p[ix]=original-eps;b=fun();p[ix]=original
        g[ix]=(a-b)/(2*eps)
    return g


def test_softmax_gradient():
    rng=np.random.default_rng(11);x=rng.normal(size=(7,3));y=np.arange(7)%3
    w=rng.normal(size=(3,3))*.1;b=rng.normal(size=3)*.1
    loss,dw,db=softmax_loss_grad(x,y,w,b,.03)
    f=lambda:softmax_loss_grad(x,y,w,b,.03)[0]
    assert np.allclose(dw,numerical_gradient(f,w),atol=1e-7)
    assert np.allclose(db,numerical_gradient(f,b),atol=1e-7)


def test_mlp_backpropagation():
    rng=np.random.default_rng(12);x=rng.normal(size=(8,3));y=np.arange(8)%2
    params=[rng.normal(size=(3,4))*.1,np.ones(4)*.2,rng.normal(size=(4,2))*.1,np.zeros(2)]
    loss,grads=mlp_loss_grad(x,y,params,.02)
    for p,g in zip(params,grads):
        assert np.allclose(g,numerical_gradient(lambda:mlp_loss_grad(x,y,params,.02)[0],p),atol=1e-7)


def test_smo_xor_constraints():
    x=np.array([[-1.,-1.],[-1.,1.],[1.,-1.],[1.,1.]])
    y=np.array([0,1,1,0]);m=RBFSVM(C=10,gamma=2).fit(x,y)
    assert np.array_equal(m.predict(x),y)
    assert m.diagnostics[0]['equality_residual']<1e-8
    assert m.diagnostics[0]['max_kkt_violation']<.01


def test_all_families_separable_labels():
    rng=np.random.default_rng(7)
    x=np.r_[rng.normal(-2,.15,(25,3)),rng.normal(2,.15,(25,3))];y=np.r_[np.full(25,3),np.full(25,7)]
    models=[Centroid(),KNN(3,True),GaussianNB(),GaussianDA(),GaussianDA(True),FisherOVO(),Perceptron(),
            LMSE(),HoKashyap(),SoftmaxRegression(epochs=50),LinearSVM(),RBFSVM(),Parzen(),KernelRidge(),CART(),RandomForest(trees=5),MLP(epochs=30)]
    for m in models:
        m.fit(x,y);assert np.array_equal(m.predict(x),y),type(m).__name__


def test_bernoulli_posterior_exact():
    x=np.array([[1.,0.],[1.,0.],[0.,1.],[0.,1.]]);y=np.array([0,0,1,1])
    m=BernoulliNB().fit(x,y)
    assert np.allclose(m.p,[[.75,.25],[.25,.75]])
    assert np.array_equal(m.predict(x),y)


def test_lmse_normal_equation():
    rng=np.random.default_rng(4);x=rng.normal(size=(20,4));y=np.arange(20)%2;m=LMSE(.2).fit(x,y)
    z=np.c_[x,np.ones(20)];r=np.diag([.2]*4+[0]);t=2*np.eye(2)[y]-1
    assert np.linalg.norm((z.T@z+r)@m.w-z.T@t)<1e-8


def test_gaussian_reference_and_fisher_direction():
    x=np.array([[-2.,-1.],[-1.,-2.],[1.,2.],[2.,1.]]);y=np.array([0,0,1,1]);m=GaussianDA(shrink=.2).fit(x,y)
    row=x[0];ref=[]
    for mean,inv,ld,p in zip(m.means,m.inv,m.logdet,m.prior):
        ref.append(-.5*((row-mean).T@inv@(row-mean)+ld)+np.log(p))
    assert np.allclose(m.scores(row[None])[0],ref)
    f=FisherOVO().fit(x,y);assert np.array_equal(f.predict(x),y)


def test_pca_train_only_and_orthogonality():
    rng=np.random.default_rng(9);x=rng.normal(size=(15,7));p=PCA(4).fit(x)
    before=p.mean.copy();p.transform(np.ones((3,7))*1000)
    assert np.array_equal(before,p.mean)
    assert np.allclose(p.components@p.components.T,np.eye(4))
    assert np.allclose(p.transform(x).mean(0),0,atol=1e-12)


def test_hog_and_image_invariants():
    a=np.zeros((28,28));assert hog(a).shape==(324,);assert np.all(hog(a)==0)
    img=Image.new('L',(70,70),255);arr=np.array(img);arr[20:50,30:35]=0
    z=normalize(Image.fromarray(arr));yy,xx=np.mgrid[:28,:28]
    assert abs((xx*z).sum()/z.sum()-13.5)<.01
    assert abs((yy*z).sum()/z.sum()-13.5)<.01
    assert np.isfinite(hog(z)).all()
    assert np.allclose(shift(a,0,0),a)


def test_split_leakage_and_determinism():
    from data import split
    y=np.repeat(np.arange(10),126);a=split(y,20261014);b=split(y,20261014)
    assert [len(v) for v in a]==[760,250,250]
    assert all(np.array_equal(i,j) for i,j in zip(a,b))
    assert not (set(a[0])&set(a[1]) or set(a[0])&set(a[2]) or set(a[1])&set(a[2]))


def test_linear_svm_history_matches_final_objective():
    x=np.array([[-2.,.2],[-1.,-.3],[1.,.1],[2.,-.2]])
    y=np.array([2,2,7,7]);m=LinearSVM(reg=.2,epochs=3).fit(x,y)
    target=2*(y[:,None]==m.classes[None,:])-1
    balance=np.where(target>0,m.c/2,m.c/(2*(m.c-1)))
    objective=np.mean(balance*np.maximum(0,1-target*m.scores(x)))+.5*m.reg*np.sum(m.w*m.w)
    assert abs(m.history[-1]-objective)<1e-12


def test_cart_split_cost_and_leaf_sample_constraint():
    x=np.array([[0.,0.],[1.,0.],[2.,0.],[3.,0.],[4.,0.],[5.,0.]])
    y=np.array([2,2,2,7,7,7]);m=CART(max_depth=3,min_leaf=3).fit(x,y)
    assert m.root['feature']==0
    assert 2<=m.root['threshold']<3
    assert 'feature' not in m.root['left'] and 'feature' not in m.root['right']
    assert np.array_equal(m.predict(x),y)


def test_forest_aligns_trees_with_missing_classes():
    a=CART(max_depth=0).fit(np.zeros((2,1)),np.array([2,2]))
    b=CART(max_depth=0).fit(np.zeros((2,1)),np.array([7,7]))
    f=RandomForest(trees=2);f.classes=np.array([2,7]);f.c=2;f.models=[a,b]
    assert np.allclose(f.scores(np.zeros((3,1))),np.full((3,2),.5))
    assert np.array_equal(f.predict(np.zeros((3,1))),np.full(3,2))


def test_cross_entropy_extreme_logits_stays_exact_and_finite():
    x=np.ones((1,1));y=np.array([1]);w=np.array([[1000.,-1000.]])
    loss,dw,db=softmax_loss_grad(x,y,w,np.zeros(2),0.)
    assert loss==2000. and np.array_equal(dw,np.array([[1.,-1.]]))
    assert np.array_equal(db,np.array([1.,-1.]))
    params=[np.ones((1,1)),np.zeros(1),w.copy(),np.zeros(2)]
    loss,grads=mlp_loss_grad(x,y,params,0.)
    assert loss==2000. and all(np.isfinite(g).all() for g in grads)
    assert np.array_equal(grads[0],np.array([[2000.]]))
