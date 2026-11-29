"""Numerical and boundary checks for the additional NumPy classifiers."""
import math,pickle
import numpy as np
from additional_classifiers import (LVQ,SOMClassifier,NearestSubspace,GaussianMixtureClassifier,StudentTClassifier,
 PassiveAggressive,KernelPerceptron,KernelFisher,AdaBoostStumps,LogisticGradientBoosting,ExtraTrees,
 SparseRepresentation,CollaborativeRepresentation,SimpleRNN)


def test_all_additional_tabular_models_and_reload():
    rng=np.random.default_rng(9);x=np.r_[rng.normal(0,.16,(24,6))+[3,0,0,0,0,0],rng.normal(0,.16,(24,6))+[0,3,0,0,0,0]];y=np.repeat([0,1],24)
    models=[LVQ(epochs=3),SOMClassifier(side=3,epochs=3),NearestSubspace(rank=2),GaussianMixtureClassifier(iterations=5),
     StudentTClassifier(iterations=5),PassiveAggressive(epochs=4),KernelPerceptron(epochs=3),KernelFisher(),
     AdaBoostStumps(estimators=5),LogisticGradientBoosting(estimators=5),ExtraTrees(trees=4),
     SparseRepresentation(atoms_per_class=12),CollaborativeRepresentation(atoms_per_class=12)]
    for model in models:
        model.fit(x,y);scores=model.scores(x);pred=model.predict(x)
        assert scores.shape==(48,2) and np.isfinite(scores).all(),type(model).__name__
        assert (pred==y).mean()>.85,type(model).__name__
        assert np.array_equal(pickle.loads(pickle.dumps(model)).predict(x),pred)


def test_rnn_backpropagation_finite_differences():
    rng=np.random.default_rng(10);x=rng.normal(size=(3,5,4));y=np.array([0,1,0]);model=SimpleRNN(hidden=3)
    model.initialize(x,2);model.params=[p.astype(float) for p in model.params];_,grads=model.loss_grad(x,y)
    for parameter,gradient in zip(model.params,grads):
        for index in list(np.ndindex(parameter.shape))[:6]:
            old=parameter[index];eps=1e-6;parameter[index]=old+eps;plus=model.loss_grad(x,y)[0];parameter[index]=old-eps;minus=model.loss_grad(x,y)[0];parameter[index]=old
            assert np.isclose((plus-minus)/(2*eps),gradient[index],rtol=2e-4,atol=2e-6)


def test_student_t_density_integrates_to_one():
    model=StudentTClassifier(df=4);model.models=[(np.zeros(1),np.eye(1),0.,0.)]
    grid=np.linspace(-40,40,40001);density=np.exp(model.scores(grid[:,None])[:,0])
    assert abs(np.trapezoid(density,grid)-1)<2e-5


def test_crc_dual_solution_matches_primal_ridge():
    rng=np.random.default_rng(12);x=rng.normal(size=(20,4));y=np.repeat([0,1],10)
    model=CollaborativeRepresentation(atoms_per_class=5,reg=.1).fit(x,y);D=model.D
    primal=np.linalg.solve(D.T@D+.1*np.eye(D.shape[1]),D.T)
    assert np.allclose(primal,model.encoder,atol=1e-10)


def test_sparse_representation_known_orthogonal_classes():
    x=np.array([[1.,0],[.9,.05],[0,1],[.05,.9]]);y=np.array([0,0,1,1])
    model=SparseRepresentation(atoms_per_class=2,reg=.02).fit(x,y)
    assert np.array_equal(model.predict(np.array([[1.,0],[0,1],[5,0]])),[0,1,0])


def test_kernel_fisher_invariant_to_training_order():
    rng=np.random.default_rng(14);x=rng.normal(size=(20,4));y=np.repeat([0,1],10);order=rng.permutation(20)
    a=KernelFisher().fit(x,y);b=KernelFisher().fit(x[order],y[order])
    assert np.allclose(a.scores(x),b.scores(x),atol=1e-8)
