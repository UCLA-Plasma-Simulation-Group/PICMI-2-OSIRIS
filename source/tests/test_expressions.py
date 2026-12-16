"""Translated expressions, evaluated by the OSIRIS function parser, against the PICMI originals.

Needs the small driver around os-fparser.f90 (see docs/user_guide.md); set OSIRIS_PARSER to its path.
"""
import math
import os
import random
import subprocess

import numpy as np
import pytest

from picmi2osiris import ConversionError, Expression, Lin

DRIVER = os.environ.get("OSIRIS_PARSER")
L = 3.7e-6
CASES = [
    ("1.e23*(1+tanh((z - 20.e-6)/10.e-6))/2.", {}, 1e23),
    ("((x**2+y**2)<rmax**2)*n0", dict(rmax=6e-6, n0=1e20), 1e20),
    ("beam_density* (z - beam_zmin)*(beam_zmax - z)*4/(beam_zmax - beam_zmin)**2*(1. - (sqrt(x**2 + y**2)/beam_rmax)**2)",
     dict(beam_density=1e26, beam_rmax=3e-6, beam_zmin=-12e-6, beam_zmax=-10e-6), 1e26),
    ("n0*(1.+4.*(x**2+y**2)/(kp**2*Rc**4))*(0.5*(1.-cos(pi*(z-0.0)/Lp)))*((z-0.0)<Lp)+n0*(1.+4.*(x**2+y**2)/(kp**2*Rc**4))*((z-0.0)>=Lp)",
     dict(n0=2e23, kp=1e5, Rc=2e-5, Lp=1e-5), 2e23),
    ("if(z>0, if(z<a, n*z/a, n), 0)", dict(n=1e24, a=1e-5), 1e24),
    ("if (z > 0 and x < 1e-6 or y >= 2e-6, n, 0.1*n)", dict(n=1e24), 1e24),
    ("n*exp(-(x^2+y^2)/w^2)*exp(-z^2/w^2/2)", dict(n=1e24, w=5e-6), 1e24),
    ("n*(z/a)**1.5*(z>0)", dict(n=1e24, a=1e-5), 1e24),
    ("n*abs(x/a)**0.5/(1+abs(y/a))**2", dict(n=1e24, a=1e-5), 1e24),
    ("where((x>0)&(z>0), n, 0) + n*np.exp(-np.abs(z)/a)", dict(n=1e24, a=1e-5), 1e24),
    ("-n*min(x/a, max(y/a, z/a), 0.3)", dict(n=1e24, a=1e-5), 1e24),
    ("n*heaviside(x,1)*heaviside(a-z,0.5)", dict(n=1e24, a=1e-5), 1e24),
    ("n*(1 - x/a - y/a - -z/a)", dict(n=1e24, a=1e-5), 1e24),
    ("n/(1+exp(-(z-a)/b))/2", dict(n=1e24, a=1e-5, b=-3e-6), 1e24),
    ("n*cos(2*pi*z/a)**2*sin(x/a-y/a)", dict(n=1e24, a=1e-5), 1e24),
    ("n*(0 < z/a < 1 <= 2)", dict(n=1e24, a=1e-5), 1e24),
    ("n*(x/a)**3 - n*(x/a)**(-2) + 2**(z/a)*n", dict(n=1e24, a=1e-5), 1e24),
    ("n*f", dict(n=1e24, f="1+x/a", a=1e-5), 1e24),
    ("n*(not (z>0))", dict(n=1e24), 1e24),
    ("n*(z/a if x>0 else -y/a)", dict(n=1e24, a=1e-5), 1e24),
    ("n*(-x/a)**2 - n*-sqrt(abs(min(max(x,y),z))/a)", dict(n=1e24, a=1e-5), 1e24),
]


def variables():
    return dict(x=Lin({"x2": L}), y=Lin({"x3": L}), z=Lin({"x1": L}))


def run_driver(texts, points):
    lines = [str(len(points))]
    for text in texts:
        lines.append(text)
        lines += ["%.17g %.17g %.17g 0" % tuple(p) for p in points]
    out = subprocess.run([DRIVER], input="\n".join(lines) + "\n", capture_output=True, text=True, check=True).stdout.split()
    assert "ERR" not in out, texts[out.index("ERR") // len(points)]
    return np.array(out, dtype=float).reshape(len(texts), len(points))


def compare(sources):
    rng = np.random.default_rng(1)
    points = rng.uniform(-5, 5, (200, 3))
    texts = [str(Expression(e, p).translate(variables()).scaled(1 / unit)) for e, p, unit in sources]
    got = run_driver(texts, points)
    for (e, p, unit), text, values in zip(sources, texts, got):
        want = np.broadcast_to(Expression(e, p)(x=points[:, 1] * L, y=points[:, 2] * L, z=points[:, 0] * L), 200) / unit
        ok = np.isfinite(want) & np.isfinite(values)
        assert ok.mean() > 0.3, (e, text)
        assert np.allclose(values[ok], want[ok], rtol=1e-6, atol=1e-7 * np.abs(want[ok]).max() + 1e-12), (e, text)


needs_driver = pytest.mark.skipif(not DRIVER, reason="set OSIRIS_PARSER to the parser driver")


@needs_driver
@pytest.mark.parametrize("case", CASES, ids=[c[0][:40] for c in CASES])
def test_typical_expressions(case):
    compare([case])


def random_expression(rnd, depth):
    if depth == 0 or rnd.random() < 0.15:
        return rnd.choice(["x/a", "y/a", "z/a", "x/a", "z/a", f"{rnd.uniform(-3, 3):.3f}", "2", "0.5", "b"])
    sub = lambda: random_expression(rnd, depth - 1)  # noqa: E731
    kind = rnd.randrange(12)
    if kind < 5:
        return f"({sub()}){rnd.choice('+-*/-')}({sub()})"
    if kind == 5:
        return f"{sub()}-{sub()}*{sub()}" if rnd.random() < .5 else f"-({sub()})"
    if kind == 6:
        return f"({sub()})**{rnd.choice([2, 3, '(-1)', '(-2)'])}"
    if kind == 7:
        return f"{rnd.choice(['tanh', 'cos', 'sin', 'atan', 'abs', 'floor'])}({sub()})"
    if kind == 8:
        return f"sqrt(abs({sub()}))"
    if kind == 9:
        return f"if(({sub()}){rnd.choice(['<', '>', '<=', '>='])}({sub()}),{sub()},{sub()})"
    if kind == 10:
        return f"{rnd.choice(['min', 'max'])}({sub()},{sub()})"
    return f"exp(-abs({sub()}))"


@needs_driver
def test_random_expressions():
    rnd = random.Random(7)
    sources, tried = [], 0
    while len(sources) < 3000:
        tried += 1
        text = random_expression(rnd, rnd.randint(1, 4))
        case = (text, dict(a=4e-6, b=-1.3), 1.)
        try:
            with np.errstate(all="ignore"):
                out = str(Expression(*case[:2]).translate(variables()))
        except (ZeroDivisionError, ConversionError, OverflowError):
            continue
        sample = Expression(*case[:2])(x=np.linspace(-1, 1, 64) * 1.7e-5, y=np.linspace(1, -1, 64)**3 * 1.6e-5,
                                       z=np.sin(np.arange(64.)) * 1.8e-5)
        if len(out) > 1000 or not np.isfinite(sample).all() or np.abs(sample).max() > 1e8:
            continue
        sources.append(case)
    smooth = [s for s in sources]
    rng = np.random.default_rng(3)
    points = rng.uniform(-5, 5, (40, 3))
    texts = [str(Expression(e, p).translate(variables())) for e, p, _ in smooth]
    got = run_driver(texts, points)
    wrong = []
    for (e, p, _), text, values in zip(smooth, texts, got):
        want = np.broadcast_to(Expression(e, p)(x=points[:, 1] * L, y=points[:, 2] * L, z=points[:, 0] * L), 40)
        ok = np.isfinite(want) & np.isfinite(values)
        close = np.isclose(values[ok], want[ok], rtol=1e-5, atol=1e-6 * max(1., np.abs(want[ok]).max(initial=0.)))
        if (~close).sum() > 2:   # single points may sit on the edge of a step
            wrong.append((e, text))
    assert not wrong, (len(wrong), wrong[:3])


def test_readable_result():
    out = Expression("1.e23*(1+tanh((z - 20.e-6)/10.e-6))/2.").translate(dict(z=Lin({"x1": 1e-5}))).scaled(1e-23)
    assert str(out) == "0.5+0.5*tanh(-2+x1)"


def test_unknown_parameter_is_an_error():
    with pytest.raises(ConversionError, match="rmax"):
        Expression("x<rmax").translate(variables())
    with pytest.raises(ConversionError, match="erf"):
        Expression("erf(x)").translate(variables())
    assert math.isclose(float(Expression("pi")()), math.pi)
