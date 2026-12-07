"""Small quadrature/derivative checks; no FRG integration or network training.

Run with python tests/verify_thermal_cutoffs.py
"""
from pathlib import Path
import importlib.util
import numpy as np
import sympy as sp
import torch
from scipy.integrate import quad

ROOT = Path(__file__).resolve().parents[1]


def module_at(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


helper = module_at("thermal_integrals", ROOT / "frg_pinns_higgs_singlet/perturbation/JBJF_helper.py")
local = module_at("discrete_integrals", ROOT / "frg_discrete/frg_discrete/litim_thermal.py")
t, w = helper.make_leggauss_constants(160)

# Symbolic IBP: differentiation of x^3 L/3 leaves x^3 L'/3 after
# cancellation against the lower-limit derivative of integral x^2 L.
x, z = sp.symbols("x z", positive=True)
energy = sp.sqrt(x*x+z)
for fermion in (False, True):
    sign = 1 if fermion else -1
    log_term = sp.log(1 + sign*sp.exp(-energy))
    occupation = 1/(sp.exp(energy)+sign)
    expected = -sign*x/energy*occupation
    assert sp.simplify(sp.diff(log_term, x)-expected) == 0
    assert sp.simplify(sp.diff(x**3*log_term/3, x)-x*x*log_term-x**3*expected/3) == 0
# Check the full dimensionful dU/dk coefficient after x=k/T.
k, temperature, mass2 = sp.symbols("k T M2", positive=True)
e = sp.sqrt(k*k+mass2)
for fermion in (False, True):
    sign = 1 if fermion else -1
    statistic_sign = -1 if fermion else 1
    a = k/temperature
    log_term = sp.log(1+sign*sp.exp(-e/temperature))
    derivative = statistic_sign*temperature**4/(2*sp.pi**2)*(
        -a*a*log_term/temperature + sp.diff(a**3*log_term/3, k))
    expected = k**4/(6*sp.pi**2*e)/(sp.exp(e/temperature)+sign)
    assert sp.simplify(derivative-expected) == 0
print("PASS: SymPy IBP signs, coefficients, and dimensionful dU/dk (Bose/Fermi)")

for fermion in (False, True):
    np_fn = helper.J_Fnp if fermion else helper.J_Bnp
    torch_fn = helper.J_F if fermion else helper.J_B
    local_fn = local.J_Fnp if fermion else local.J_Bnp
    for mass in (-0.4, 0.0, 0.7, 3.0):
        for lower in (0.75, 1.5, 5.54, 11.08):
            # Independent shell quadrature, including negative mass squared
            # when the entire interval has real positive energy.
            def shell(q):
                e = np.sqrt(q*q+mass)
                n = np.exp(-e)/(1 + (1 if fermion else -1)*np.exp(-e))
                return q**4/e*n/3
            reference = quad(shell, lower, np.inf, epsabs=1e-12, epsrel=1e-11)[0]
            if not fermion:
                reference = -reference
            options = dict(x_min=lower, x_max=40.0, litim_boundary=True)
            # Independently check the sharp-cutoff target integral as well.
            def momentum(q):
                e = np.sqrt(q*q+mass)
                logarithm = np.log1p(np.exp(-e)) if fermion else np.log(-np.expm1(-e))
                return q*q*logarithm
            target = quad(momentum, lower, 20.0, epsabs=1e-12, epsrel=1e-11)[0]
            np.testing.assert_allclose(np_fn(mass, deg=160, x_min=lower), target,
                                       rtol=2e-10, atol=2e-12)
            value = np_fn(mass, deg=160, **options)
            np.testing.assert_allclose(value, reference, rtol=2e-10, atol=2e-12)
            np.testing.assert_allclose(local_fn(mass, deg=160, **options), value, rtol=1e-13)
            np.testing.assert_allclose(torch_fn(torch.tensor(mass, dtype=torch.float64), t, w, **options).numpy(), value, rtol=1e-12)

    # Cutoff broadcast across a batch, including intervals below, across,
    # and above the tachyonic split, and empty intervals at/beyond x_max.
    masses = np.array([[-0.25], [-0.25], [-0.25], [0.0], [2.0], [-500.0]])
    lowers = np.array([[0.0], [0.2], [0.8], [20.0], [30.0], [0.4]])
    for boundary in (False, True):
        options = dict(x_min=lowers, litim_boundary=boundary)
        expected = np_fn(masses, deg=160, **options)
        actual = torch_fn(torch.tensor(masses), t, w, **options).numpy()
        np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-10)
        assert np.isfinite(actual).all()
        assert (actual[3:5] == 0).all()
    for bad in (-1.0, np.nan):
        for fn in (lambda: np_fn(1.0, x_min=bad), lambda: torch_fn(torch.tensor(1.0), t, w, x_min=bad)):
            try:
                fn()
            except ValueError:
                pass
            else:
                raise AssertionError("invalid cutoff accepted")

    # First and second mass derivatives are required by BC/target losses.
    # Verify third derivatives as well: backward through the target's
    # second derivatives may require these during training.
    for boundary in (False, True):
        y = torch.tensor([[-0.2], [0.3], [1.2]], dtype=torch.float64, requires_grad=True)
        options = dict(x_min=torch.tensor([[0.8], [1.5], [5.54]]), litim_boundary=boundary, x_max=40.0)
        function = lambda arg: torch_fn(arg, t, w, **options)
        assert torch.autograd.gradcheck(function, (y,), eps=1e-5, atol=2e-6, rtol=2e-4)
        assert torch.autograd.gradgradcheck(function, (y,), eps=1e-5, atol=2e-6, rtol=2e-4)
        value = function(y)
        for _ in range(3):
            value = torch.autograd.grad(value.sum(), y, create_graph=True)[0]
            assert torch.isfinite(value).all()
print("PASS: SciPy shell integrals, NumPy/Torch/local agreement, cutoffs, mass derivatives")

normalization = np.pi**4/15
for temperature in (100.0, 200.0):
    weight = lambda q: q**3*np.exp(-q)/(-np.expm1(-q))
    boundary = quad(weight, 1108/temperature, np.inf)[0]/normalization
    missing = quad(weight, 0, 150/temperature)[0]/normalization
    print(f"massless Bose partition T={temperature:g}: BC={100*boundary:.3f}%, flow={100*(1-boundary-missing):.3f}%, remaining={100*missing:.3f}%")
