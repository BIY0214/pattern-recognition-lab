import sys
from pathlib import Path
import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from classifiers import softmax_loss_grad
from neural import MLP,CNN1D
from features import extract,Standardize
from data import load,raw_sequence


def central(f,parameter,index,h=1e-5):
    old=parameter[index];parameter[index]=old+h;a=f();parameter[index]=old-h;b=f();parameter[index]=old
    return (a-b)/(2*h)


def test_softmax_gradient():
    rng=np.random.default_rng(17);x=rng.normal(size=(6,4));y=np.array([0,1,0,1,1,0]);w=rng.normal(size=(4,2));b=np.zeros(2)
    _,dw,db=softmax_loss_grad(x,y,w,b,.03)
    for ix in [(0,0),(2,1),(3,0)]:assert np.isclose(dw[ix],central(lambda:softmax_loss_grad(x,y,w,b,.03)[0],w,ix),rtol=1e-4,atol=1e-6)


@pytest.mark.parametrize('model',[MLP(hidden=4),CNN1D(channels=2)])
def test_manual_neural_gradient(model):
    rng=np.random.default_rng(123);x=rng.normal(size=(3,8,3) if isinstance(model,CNN1D) else (3,5));y=np.array([0,1,0]);model.initialize(x,2)
    model.params=[p.astype(float) for p in model.params];_,grad=model.loss_grad(x,y)
    for param,g in zip(model.params,grad):
        ix=np.unravel_index(np.argmax(np.abs(g)),g.shape)
        assert np.isclose(g[ix],central(lambda:model.loss_grad(x,y)[0],param,ix),rtol=2e-3,atol=2e-5)


def test_real_feature_translation_scale_and_yaw():
    raw=raw_sequence(0);a,seq,static=extract(raw);other=raw.copy();other[:,:,:3]=raw[:,:,:3]*1.7+np.array([.3,-.2,.4]);b,_,_=extract(other)
    assert np.allclose(a,b,atol=2e-5)
    theta=.4;rotation=np.array([[np.cos(theta),0,np.sin(theta)],[0,1,0],[-np.sin(theta),0,np.cos(theta)]])
    other=raw.copy();other[:,:,:3]=raw[:,:,:3]@rotation;c,_,_=extract(other)
    # Joint angles are rotation invariant. The median-estimated yaw frame is
    # only an approximate alignment: componentwise medians do not commute with
    # arbitrary rotations, so exact invariance of all spatial features is not claimed.
    assert np.allclose(a[:198].reshape(11,18)[:,:8],c[:198].reshape(11,18)[:,:8],atol=2e-5)
    assert a.shape==(312,) and seq.shape==(32,18) and static.shape==(18,)


def test_training_only_transform_and_invalid_input():
    x=np.arange(30,dtype=float).reshape(10,3);p=Standardize(2).fit(x[:8]);before=p.mean.copy();p.transform(x[8:]+1000)
    assert np.array_equal(before,p.mean)
    with pytest.raises(ValueError):extract(np.zeros((3,33,4)))
    with pytest.raises(ValueError):extract(np.full((20,33,4),np.nan))


def test_person_split_keeps_synchronized_repetitions_together():
    d=load();train=d['person']<4;test=d['person']==4
    assert not set(d['group'][train])&set(d['group'][test])
    assert set(np.unique(d['y']))=={0,1}
