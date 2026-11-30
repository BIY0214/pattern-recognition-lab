"""Mathematical references and structural checks for new estimators."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pickle
import numpy as np
import pytest
from algorithms_extended import *
from test_core import numerical_gradient


def separated():
    rng = np.random.default_rng(37)
    x = np.r_[rng.normal([2., .2, .2], .04, (18, 3)),
              rng.normal([.2, 2., .2], .04, (18, 3)),
              rng.normal([.2, .2, 2.], .04, (18, 3))]
    return x, np.repeat([2, 5, 9], 18)


@pytest.mark.parametrize('m', [KMeansPrototype(2), LVQ(2, epochs=5), NearestSubspace(1),
    GaussianMixtureClassifier(2), LogisticOVR(epochs=50), PassiveAggressive(epochs=10),
    KernelPerceptron(per_class=10), KernelFisher(per_class=10), AdaBoostSAMME(30),
    BaggingCART(3, 4), ExtraTrees(9, 9), GradientBoosting(20), RBFNetwork(12),
    ExtremeLearningMachine(32), RandomFourierRidge(64), CollaborativeRepresentation(10),
    SparseRepresentation(10, iterations=150), MultinomialNB(), NMFClassifier(1)])
def test_new_estimators_fit_reload_and_arbitrary_labels(m):
    x, y = separated(); m.fit(x, y)
    assert m.scores(x).shape == (54, 3)
    assert np.isfinite(m.scores(x)).all()
    assert (m.predict(x) == y).mean() >= .95, type(m).__name__
    copy = pickle.loads(pickle.dumps(m))
    assert np.array_equal(copy.predict(x), m.predict(x))


def test_logistic_gradient_stable_extremes_and_finite_difference():
    rng = np.random.default_rng(4); x = rng.normal(size=(8, 3)); target = np.eye(3)[np.arange(8) % 3]
    w = rng.normal(size=(3, 3)); b = rng.normal(size=3)
    _, dw, db = logistic_loss_grad(x, target, w, b, .02)
    fun = lambda: logistic_loss_grad(x, target, w, b, .02)[0]
    assert np.allclose(dw, numerical_gradient(fun, w), atol=1e-7)
    assert np.allclose(db, numerical_gradient(fun, b), atol=1e-7)
    assert np.isfinite(logistic_loss_grad(x*1e4, target, w, b, .02)[0])


def test_gmm_em_monotone_and_single_component_reference():
    x, y = separated(); m = GaussianMixtureClassifier(2, iterations=30).fit(x, y)
    assert all(np.min(np.diff(d['mean_log_likelihood']), initial=0) >= -1e-8 for d in m.diagnostics)
    one = GaussianMixtureClassifier(1).fit(x, y)
    for k, label in enumerate(one.classes):
        mean, var, weights = one.mixtures[k]
        expected = -.5*(np.log(2*np.pi*var[0]).sum()+((x-mean[0])**2/var[0]).sum(1))+np.log((y == label).mean())
        assert np.allclose(one.scores(x)[:, k], expected)
        assert np.isclose(weights.sum(), 1)


def test_nearest_subspace_matches_explicit_projection():
    x, y = separated(); m = NearestSubspace(1).fit(x, y)
    for k, (mean, basis) in enumerate(m.subspaces):
        residual = (x-mean)-(x-mean)@basis.T@basis
        assert np.allclose(m.scores(x)[:, k], -np.sum(residual**2, axis=1))


def test_kernel_fisher_equations_and_perceptron_nonlinearity():
    x = np.array([[-1., -1.], [-1., 1.], [1., -1.], [1., 1.]])
    y = np.array([3, 8, 8, 3])
    for m in [KernelFisher(gamma=2, reg=.001), KernelPerceptron(gamma=2, epochs=50)]:
        m.fit(x, y); assert np.array_equal(m.predict(x), y)
    assert max(d['normal_equation_residual'] for d in KernelFisher().fit(x, y).diagnostics) < 1e-8


def test_sparse_fista_orthogonal_soft_threshold_and_kkt():
    D = np.eye(4); x = np.array([[1., -.7, .01, 0.], [.2, .3, -.5, .8]])
    coef, diag = sparse_code(D, x, .1, iterations=100)
    expected = np.sign(x.T)*np.maximum(np.abs(x.T)-.1, 0)
    assert np.allclose(coef, expected, atol=1e-8)
    assert diag['max_kkt_violation'] < 1e-8


def test_crc_woodbury_equals_primal_ridge():
    x, y = separated(); m = CollaborativeRepresentation(6, reg=.1).fit(x, y)
    query = x[:4].T
    expected = np.linalg.solve(m.D.T@m.D+.1*np.eye(m.D.shape[1]), m.D.T@query)
    assert np.allclose(m.encode(x[:4]), expected)


def test_weighted_stump_responds_to_weights_and_samme_formula():
    x = np.zeros((4, 1)); labels = np.array([0, 0, 0, 1])
    a = WeightedStump().fit(x, labels, np.array([.1, .1, .1, .7]), 2)
    assert np.array_equal(a.predict_codes(x), np.ones(4))
    x, y = separated(); m = AdaBoostSAMME(rounds=4, learning_rate=.7).fit(x, y)
    for d in m.history:
        error = max(d['weighted_error'], 1e-15)
        assert np.isclose(d['alpha'], .7*(np.log((1-error)/error)+np.log(2)))


def test_boosting_gradient_direction_and_monotone_objective():
    x, y = separated(); m = GradientBoosting(rounds=15).fit(x, y)
    assert np.all(np.diff(m.history) < 0)
    codes = np.searchsorted(m.classes, y)
    assert np.isclose(m.history[-1], cross_entropy_logits(m.scores(x), codes))


def test_ridge_output_normal_equation():
    rng = np.random.default_rng(15); h = rng.normal(size=(25, 8)); codes = np.arange(25) % 3
    w = ridge_output(h, codes, 3, .02); z = np.c_[h, np.ones(len(h))]
    penalty = np.diag([.02]*8+[0])
    assert np.linalg.norm((z.T@z/25+penalty)@w-z.T@np.eye(3)[codes]/25) < 1e-8


def test_multinomial_exact_likelihood_and_nonnegative_guard():
    x = np.array([[2., 0.], [3., 1.], [0., 2.], [1., 3.]])
    y = np.array([3, 3, 7, 7]); m = MultinomialNB(alpha=1).fit(x, y)
    assert np.allclose(np.exp(m.logp), [[6/8, 2/8], [2/8, 6/8]])
    with pytest.raises(ValueError): MultinomialNB().fit(x-5, y)
    with pytest.raises(ValueError): NMFClassifier().fit(x-5, y)


def test_nmf_training_reconstruction_decreases():
    x, y = separated(); m = NMFClassifier(rank=2, iterations=60).fit(x, y)
    for d in m.diagnostics:
        assert np.all(np.diff(d['squared_error']) <= 1e-8)
    assert all((w >= 0).all() for w in m.bases)


def test_pa_first_step_matches_analytic_solution():
    # Two identical observations make each label present; compare exact manual recurrence.
    x = np.array([[1., 2.], [1., 2.]]); y = np.array([2, 7])
    seed = 4; z = np.c_[x, np.ones(2)]; w = np.zeros((3, 2))
    for i in np.random.default_rng(seed).permutation(2):
        true = i; wrong = 1-i; loss = max(0., 1+z[i]@(w[:, wrong]-w[:, true]))
        tau = min(.2, loss/(2*z[i]@z[i])); w[:, true] += tau*z[i]; w[:, wrong] -= tau*z[i]
    m = PassiveAggressive(C=.2, epochs=1, seed=seed).fit(x, y)
    assert np.allclose(m.w, w)


def test_new_input_guard():
    for m in [LVQ(), GaussianMixtureClassifier(), KernelFisher(), ExtremeLearningMachine(), NearestSubspace()]:
        with pytest.raises(ValueError): m.fit(np.ones((3, 2)), np.ones(3))
        with pytest.raises(ValueError): m.fit(np.array([[np.nan], [0.]]), np.array([0, 1]))
