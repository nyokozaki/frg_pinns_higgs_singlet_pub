"""Check Appendix C's fixed-mass vacuum matching; no FRG integration."""
import numpy as np
import sympy as sp
from scipy.integrate import quad

q, z, mu, c = sp.symbols('q z mu c', positive=True)
primitive = (q*sp.sqrt(q*q+z)*(2*q*q-3*z)
             + 3*z*z*sp.log((q+sp.sqrt(q*q+z))/mu))/8
cw = z*z/(64*sp.pi**2)*(sp.log(z/mu**2)-c)
closed = (q*sp.sqrt(q*q+z)*(2*q*q-3*z)
          + 3*z*z*sp.log((q+sp.sqrt(q*q+z))/mu)
          - sp.Rational(3, 2)*c*z*z)/(96*sp.pi**2)
assert sp.simplify(sp.diff(primitive, q)-q**4/sp.sqrt(q*q+z)) == 0
assert sp.simplify(cw+(primitive-sp.limit(primitive, q, 0))/(12*sp.pi**2)-closed) == 0
assert sp.simplify(sp.diff(closed, q)-q**4/(12*sp.pi**2*sp.sqrt(q*q+z))) == 0
assert sp.simplify(sp.limit(closed, q, 0)-cw) == 0
print('PASS: SymPy primitive, matching coefficients, d/dLambda, CW endpoint')

for mass2 in (-0.2, 0.0, 0.4, 3.0):
    for cutoff in (0.75, 1.5, 5.0):
        for constant in (1.5, 5/6):
            scale = 2.0
            cw_value = 0.0 if mass2 == 0 else mass2**2/(64*np.pi**2)*(np.log(abs(mass2)/scale**2)-constant)
            # Real part of the analytically continued shell vanishes below
            # sqrt(-mass2); above it the integrable endpoint is handled by quad.
            lower = np.sqrt(max(-mass2, 0.0))
            integral = quad(lambda p: p**4/np.sqrt(p*p+mass2), lower, cutoff,
                            epsabs=1e-11, epsrel=1e-11)[0]
            energy = np.sqrt(cutoff**2+mass2)
            actual = (cutoff*energy*(2*cutoff**2-3*mass2)
                      + 3*mass2**2*np.log((cutoff+energy)/scale)
                      - 1.5*constant*mass2**2)/(96*np.pi**2)
            np.testing.assert_allclose(actual, cw_value+integral/(12*np.pi**2),
                                       atol=1e-11, rtol=1e-10)
print('PASS: SciPy matching integrals, including real-part continuation for negative mass squared')
