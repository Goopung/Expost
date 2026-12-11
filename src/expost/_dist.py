# -*- coding: utf-8 -*-
"""Probability distributions written out here, so that the statistics need nothing beyond NumPy.

``tests/test_dist.py`` checks them against SciPy and against mpmath (arbitrary precision). Student's t is
good to about 1e-12 relative for any degrees of freedom. The chi-square and F distributions are good to
about 1e-10 for degrees of freedom up to 1e5; an F test with a denominator beyond 1e6 degrees of freedom
is good to about 1e-9, which is still far more than a p-value needs.
"""
from __future__ import annotations

import math
from statistics import NormalDist

import numpy as np

_STDNORM = NormalDist()
_EPS = 3e-16
_TINY = 1e-300
_SQRT2 = math.sqrt(2.0)


# ------------------------------------------------------------------------------------------------ normal
def norm_cdf(z):
    """Standard normal distribution function."""
    return 0.5 * math.erfc(-z / _SQRT2)


def norm_sf(z):
    """Standard normal survival function, P(Z > z)."""
    return 0.5 * math.erfc(z / _SQRT2)


def norm_ppf(p):
    """Standard normal quantile function."""
    if math.isnan(p) or p < 0.0 or p > 1.0:
        return float('nan')
    if p == 0.0:
        return float('-inf')
    if p == 1.0:
        return float('inf')
    return _STDNORM.inv_cdf(p)


# ------------------------------------------------------------------------------------------------ beta, gamma
def _betacf(a, b, x, xc):
    """Continued fraction of the incomplete beta function (modified Lentz); ``xc`` is ``1 - x``."""
    maxiter = 500 + int(12.0 * math.sqrt(max(a, b)))
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c = 1.0
    # 1 - qab * x / qap, written with whichever of x and 1 - x is small so that nothing cancels
    d = 1.0 - qab * x / qap if x <= xc else (1.0 - b + qab * xc) / qap
    if abs(d) < _TINY:
        d = _TINY
    d = 1.0 / d
    h = d
    for m in range(1, maxiter + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < _TINY:
            d = _TINY
        c = 1.0 + aa / c
        if abs(c) < _TINY:
            c = _TINY
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < _TINY:
            d = _TINY
        c = 1.0 + aa / c
        if abs(c) < _TINY:
            c = _TINY
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < _EPS:
            break
    return h


def _stirling_tail(z):
    """lgamma(z) - [(z - 1/2) ln z - z + ln(2 pi) / 2], accurate to 1e-17 for z >= 100."""
    z2 = z * z
    return (1.0 / 12.0 - (1.0 / 360.0 - (1.0 / 1260.0 - (1.0 / 1680.0 - 1.0 / (1188.0 * z2)) / z2) / z2) / z2) / z


def _lbeta(a, b):
    """log Beta(a, b) without the cancellation that lgamma(a) + lgamma(b) - lgamma(a + b) suffers from when an
    argument is large (at b = 1e6 the naive form is only good to about 3e-9)."""
    if a > b:
        a, b = b, a
    if b < 100.0:
        return math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b)
    if a < 100.0:                                     # lgamma(a + b) - lgamma(b) from Stirling's series
        diff = (b - 0.5) * math.log1p(a / b) + a * math.log(a + b) - a + _stirling_tail(a + b) - _stirling_tail(b)
        return math.lgamma(a) - diff
    return (0.5 * math.log(2.0 * math.pi) - 0.5 * math.log(a + b) - (a - 0.5) * math.log1p(b / a)
            - (b - 0.5) * math.log1p(a / b) + _stirling_tail(a) + _stirling_tail(b) - _stirling_tail(a + b))


def betainc(a, b, x, xc=None):
    """Regularized incomplete beta function I_x(a, b).

    ``xc`` is ``1 - x``; pass it when it is known more accurately than ``1.0 - x`` (x very close to 1).
    """
    if math.isnan(x) or math.isnan(a) or math.isnan(b):
        return float('nan')
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    if xc is None:
        xc = 1.0 - x
    ln_x = math.log(x) if x < 0.5 else math.log1p(-xc)
    ln_xc = math.log(xc) if xc < 0.5 else math.log1p(-x)
    front = math.exp(a * ln_x + b * ln_xc - _lbeta(a, b))
    if x < (a + 1.0) / (a + b + 2.0):
        return front * _betacf(a, b, x, xc) / a
    return 1.0 - front * _betacf(b, a, xc, x) / b


def gammaincc(a, x):
    """Regularized upper incomplete gamma function Q(a, x)."""
    if math.isnan(x) or math.isnan(a) or a <= 0.0:
        return float('nan')
    if x <= 0.0:
        return 1.0
    if math.isinf(x):
        return 0.0
    ln_front = -x + a * math.log(x) - math.lgamma(a)
    if x < a + 1.0:                                   # series for P(a, x)
        ap, d = a, 1.0 / a
        s = d
        for _ in range(100000):
            ap += 1.0
            d *= x / ap
            s += d
            if abs(d) < abs(s) * _EPS:
                break
        return max(0.0, 1.0 - s * math.exp(ln_front))
    b = x + 1.0 - a                                   # continued fraction for Q(a, x)
    c = 1.0 / _TINY
    d = 1.0 / b
    h = d
    for i in range(1, 100000):
        an = -i * (i - a)
        b += 2.0
        d = an * d + b
        if abs(d) < _TINY:
            d = _TINY
        c = b + an / c
        if abs(c) < _TINY:
            c = _TINY
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < _EPS:
            break
    return math.exp(ln_front) * h


# ------------------------------------------------------------------------------------------------ Student t
_BIG_DF = 1e4          # above this the continued fraction loses digits; the tail is integrated instead
_GL_X, _GL_W = np.polynomial.legendre.leggauss(64)


def _t_sf_quadrature(t, df):
    """P(T > t) for t >= 0 and large df by Gauss-Legendre quadrature of the density.

    With s^2 = (df + 1) log(1 + u^2 / df) the density becomes exp(-k s^2 / 2) h(s), k = 1 - 2 / (df + 1), with
    a smooth factor h, so 64 nodes over the range where the integrand exceeds 1e-17 of its start are plenty.
    """
    k = 1.0 - 2.0 / (df + 1.0)
    st = math.sqrt((df + 1.0) * math.log1p(t * t / df))
    width = math.sqrt(st * st + 80.0 / k) - st
    w = 0.5 * width * (_GL_X + 1.0)
    s = st + w
    q = s * s / (df + 1.0)
    with np.errstate(divide='ignore', invalid='ignore'):
        h = np.where(q > 1e-290, s / np.sqrt(df * np.expm1(q)), math.sqrt((df + 1.0) / df))
    integral = 0.5 * width * float(np.sum(_GL_W * np.exp(-k * (st * w + 0.5 * w * w)) * h))
    half = 0.5 * df                                   # log of the density's constant, cancellation-free
    ln_c = ((half - 0.5) * math.log1p(0.5 / half) + 0.5 * math.log(half + 0.5) - 0.5
            + _stirling_tail(half + 0.5) - _stirling_tail(half) - 0.5 * math.log(df * math.pi))
    return math.exp(ln_c - 0.5 * (df - 1.0) * math.log1p(t * t / df)) * (df / (df + 1.0)) * integral


def t_sf(t, df):
    """Survival function of Student's t, P(T > t)."""
    if math.isnan(t) or math.isnan(df) or df <= 0:
        return float('nan')
    if math.isinf(df) or df > 1e15:
        return norm_sf(t)
    if math.isinf(t):
        return 0.0 if t > 0 else 1.0
    if df > _BIG_DF:
        p = _t_sf_quadrature(abs(t), df)
        return p if t >= 0 else 1.0 - p
    t2 = t * t
    x, xc = df / (df + t2), t2 / (df + t2)
    if t2 < 1.0:                                      # centre: the complementary form keeps full precision
        p = 0.5 - 0.5 * betainc(0.5, 0.5 * df, xc, x)
    else:                                             # tails: no subtraction, so tiny p-values stay accurate
        p = 0.5 * betainc(0.5 * df, 0.5, x, xc)
    return p if t >= 0 else 1.0 - p


def t_cdf(t, df):
    """Distribution function of Student's t."""
    return t_sf(-t, df)


def t_two_sided(t, df):
    """Two-sided p-value of a t statistic, P(|T| >= |t|)."""
    if math.isnan(t) or math.isnan(df) or df <= 0:
        return float('nan')
    if math.isinf(df) or df > 1e15:
        return 2.0 * norm_sf(abs(t))
    if math.isinf(t):
        return 0.0
    if df > _BIG_DF:
        return min(1.0, 2.0 * _t_sf_quadrature(abs(t), df))
    t2 = t * t
    x, xc = df / (df + t2), t2 / (df + t2)
    if t2 < 1.0:
        return 1.0 - betainc(0.5, 0.5 * df, xc, x)
    return betainc(0.5 * df, 0.5, x, xc)


def _t_pdf(t, df):
    return math.exp(math.lgamma(0.5 * (df + 1.0)) - math.lgamma(0.5 * df) - 0.5 * math.log(df * math.pi)
                    - 0.5 * (df + 1.0) * math.log1p(t * t / df))


def t_ppf(q, df):
    """Quantile function of Student's t."""
    if math.isnan(q) or math.isnan(df) or df <= 0 or q < 0.0 or q > 1.0:
        return float('nan')
    if q == 0.0:
        return float('-inf')
    if q == 1.0:
        return float('inf')
    if math.isinf(df) or df > 1e15:
        return norm_ppf(q)
    if q == 0.5:
        return 0.0
    sign = 1.0 if q > 0.5 else -1.0
    p = 1.0 - q if q > 0.5 else q                     # upper-tail probability, 0 < p < 0.5
    if df == 1.0:
        return sign / math.tan(math.pi * p)
    if df == 2.0:
        return sign * (1.0 - 2.0 * p) / math.sqrt(2.0 * p * (1.0 - p))
    z = norm_ppf(1.0 - p)                             # Cornish-Fisher start, then safeguarded Newton
    t = z + (z ** 3 + z) / (4.0 * df) + (5.0 * z ** 5 + 16.0 * z ** 3 + 3.0 * z) / (96.0 * df * df)
    lo, hi = 0.0, max(2.0 * t, 1.0)
    while t_sf(hi, df) > p and hi < 1e300:
        lo, hi = hi, hi * 4.0
    t = min(max(t, lo), hi)
    for _ in range(200):
        f = t_sf(t, df) - p
        if f > 0:
            lo = t
        else:
            hi = t
        pdf = _t_pdf(t, df)
        step = f / pdf if pdf > 0 else 0.0
        new = t + step
        if not (lo < new < hi) or step == 0.0:
            new = 0.5 * (lo + hi)
        if abs(new - t) <= 1e-14 * max(1.0, abs(t)):
            t = new
            break
        t = new
    return sign * t


# ------------------------------------------------------------------------------------------------ chi-square, F
def chi2_sf(x, df):
    """Survival function of the chi-square distribution."""
    if math.isnan(x) or df <= 0:
        return float('nan')
    if x <= 0:
        return 1.0
    return gammaincc(0.5 * df, 0.5 * x)


def f_sf(f, d1, d2):
    """Survival function of the F distribution."""
    if math.isnan(f) or d1 <= 0 or d2 <= 0:
        return float('nan')
    if f <= 0:
        return 1.0
    if math.isinf(f):
        return 0.0
    if d1 == 1:                                       # F(1, d2) is the square of t(d2)
        return t_two_sided(math.sqrt(f), d2)
    return betainc(0.5 * d2, 0.5 * d1, d2 / (d2 + d1 * f), d1 * f / (d2 + d1 * f))


# ------------------------------------------------------------------------------------------------ binomial
def binom_cdf(k, n, p=0.5):
    """P(X <= k) for X ~ Binomial(n, p), exact."""
    k = int(math.floor(k))
    if k < 0:
        return 0.0
    if k >= n:
        return 1.0
    if p == 0.5:
        return sum(math.comb(n, i) for i in range(k + 1)) / float(2 ** n)
    return float(sum(math.comb(n, i) * p ** i * (1.0 - p) ** (n - i) for i in range(k + 1)))
