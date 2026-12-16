#!/usr/bin/env python3
"""
picmi2osiris -- convert a PICMI input script into an OSIRIS input deck.

Command line (the PICMI script is used unchanged, whatever code it was written for):

    python picmi2osiris.py script.py -o os-stdin
    python picmi2osiris.py script.py -o os-stdin --nodes 16,4,4 --n0-cm3 1e18

As a PICMI implementation inside a script:

    from picmi2osiris import picmi
    ...
    sim.write_input_file("os-stdin")

PICMI is in SI units. OSIRIS decks are normalized to a reference density n0: lengths to
c/wp, times to 1/wp, proper velocities to c, fields to m_e c wp / e, densities to e n0.
Every choice that the two standards do not settle is listed in the deck header.

Requires Python >= 3.11, picmistandard >= 0.35 and numpy (h5py only for particle lists/files).
The deck syntax follows the namelists of the open-source OSIRIS (osiris-code/osiris).
"""
import argparse
import ast
import math
import os
import re
import runpy
import sys
import traceback
import types
from collections import OrderedDict

import numpy as np

try:
    import picmistandard
    from pydantic import Field
except ImportError as err:  # pragma: no cover
    sys.exit(f"picmi2osiris needs the PICMI standard: pip install 'picmistandard>=0.35' ({err})")

__version__ = "0.1.0"


class ConversionError(Exception):
    """The PICMI input has no faithful OSIRIS equivalent"""


# =========================================================================================
# Constants and particle types
# =========================================================================================


class constants:
    """Physical constants, SI (CODATA 2018)"""
    c = 299792458.
    ep0 = 8.8541878128e-12
    mu0 = 1.25663706212e-06
    q_e = 1.602176634e-19
    m_e = 9.1093837015e-31
    m_p = 1.67262192369e-27
    m_u = 1.66053906660e-27
    hbar = 1.054571817e-34
    kb = 1.380649e-23


# OSIRIS computes omega_p0 from n0 with this number (os-main.f03)
OSIRIS_WP_PER_SQRT_N0 = 56414.60192463558

# Standard atomic weights [u]
ATOMIC_MASS = dict(
    H=1.008, He=4.002602, Li=6.94, Be=9.0121831, B=10.81, C=12.011, N=14.007, O=15.999,
    F=18.998403163, Ne=20.1797, Na=22.98976928, Mg=24.305, Al=26.9815385, Si=28.085,
    P=30.973761998, S=32.06, Cl=35.45, Ar=39.948, K=39.0983, Ca=40.078, Sc=44.955908,
    Ti=47.867, V=50.9415, Cr=51.9961, Mn=54.938044, Fe=55.845, Co=58.933194, Ni=58.6934,
    Cu=63.546, Zn=65.38, Ga=69.723, Ge=72.630, As=74.921595, Se=78.971, Br=79.904,
    Kr=83.798, Rb=85.4678, Sr=87.62, Y=88.90584, Zr=91.224, Nb=92.90637, Mo=95.95,
    Ag=107.8682, Sn=118.710, I=126.90447, Xe=131.293, Cs=132.90545196, Ba=137.327,
    Gd=157.25, Ta=180.94788, W=183.84, Pt=195.084, Au=196.966569, Pb=207.2, Bi=208.98040,
    U=238.02891,
)
# name -> (charge [e], mass [kg])
ELEMENTARY = {
    "electron": (-1., constants.m_e), "positron": (1., constants.m_e),
    "proton": (1., constants.m_p), "antiproton": (-1., constants.m_p),
    "muon": (-1., 206.7682830 * constants.m_e), "antimuon": (1., 206.7682830 * constants.m_e),
    "deuteron": (1., 3.3435837724e-27), "triton": (1., 5.0073567446e-27),
    "helion": (2., 5.0064127796e-27), "alpha": (2., 6.6446573357e-27),
}
ISOTOPE_MASS = {("H", 2): 2.01410177812, ("H", 3): 3.0160492779, ("He", 3): 3.0160293201,
                ("He", 4): 4.00260325413, ("B", 11): 11.00930536, ("B", 10): 10.01293695}
# gases with built-in ADK rates in OSIRIS (os-neutral.f03)
OSIRIS_GASES = ("H", "Li", "Na", "K", "Rb", "Cs", "He", "Ar", "N", "O", "C", "Ne", "Xe")
OSIRIS_GAS_LEVELS = dict(H=1, Li=3, Na=3, K=3, Rb=3, Cs=3, He=2, Ar=18, N=7, O=8, C=6, Ne=10, Xe=54)

# =========================================================================================
# The PICMI classes, as an implementation of the standard
# =========================================================================================

CODENAME = "osiris"
if CODENAME not in picmistandard.base.supported_codes:
    picmistandard.base.supported_codes.append(CODENAME)
picmistandard.register_codename(CODENAME, case_insensitive_options=True)
picmistandard.register_constants(constants)

_OTHER_CODES = ("warp", "warpx", "fbpic", "picongpu", "smilei", "plasmacode")


class _Session:
    """What happened while a script was read"""
    def __init__(self):
        self.simulations = []
        self.foreign_arguments = OrderedDict()
        self.foreign_objects = OrderedDict()
        self.source_code = None      # the code that the script was written for
        self.deferred_output = False  # command line: write decks after the script ended


_session = _Session()


class _Mixin:
    """Drops the parameters that are addressed to other codes, and remembers them"""
    def __init__(self, *args, **kw):
        for key in list(kw):
            if key.split("_")[0] in _OTHER_CODES:
                del kw[key]
                _session.foreign_arguments[f"{type(self).__name__}({key})"] = True
            elif isinstance(kw[key], ForeignObject):
                raise ConversionError(f"{type(self).__name__}({key}=...): {kw[key]._name} is not part of the PICMI standard")
        super().__init__(*args, **kw)


class _ForeignType(type):
    def __getattr__(cls, name):  # pywarpx.callbacks.installcallback and the like
        if name.startswith("__"):
            raise AttributeError(name)
        return ForeignObject._named(f"{cls._name}.{name}")


class ForeignObject(metaclass=_ForeignType):
    """Stands for a class of another code that is not part of the PICMI standard"""
    _name = "?"

    def __init__(self, *args, **kw):
        _session.foreign_objects[self._name] = True

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        return ForeignObject._named(f"{self._name}.{name}")()

    def __call__(self, *args, **kw):
        return self

    @staticmethod
    def _named(name):
        return _ForeignType("ForeignObject", (ForeignObject,), {"_name": name})


def _build_picmi_module():
    module = types.ModuleType("picmi2osiris.picmi", "PICMI implementation that writes OSIRIS decks")
    module.codename = CODENAME
    module.constants = constants
    module.__file__ = __file__
    for name in dir(picmistandard):
        base = getattr(picmistandard, name)
        if not (name.startswith("PICMI_") and isinstance(base, type)):
            continue
        short = name[len("PICMI_"):]
        fields, annotations = _EXTENSIONS.get(short, ({}, {}))
        namespace = {"__module__": __name__, "__annotations__": annotations, **fields}
        if short == "Simulation":
            namespace.update(_SIMULATION_METHODS)
        setattr(module, short, type(base)(short, (_Mixin, base), namespace))
    picmistandard.PICMI_MultiSpecies.Species_class = module.Species

    def foreign(name):
        if name.startswith("__"):
            raise AttributeError(name)
        return ForeignObject._named(name)
    module.__getattr__ = foreign
    return module


def _ext(alias, description):
    return Field(default=None, alias=alias, description=description)


_EXTENSIONS = {
    "Simulation": ({
        "n0_cm3": _ext("osiris_n0_cm3", "Reference density of the deck [cm^-3]"),
        "node_number": _ext("osiris_node_number", "MPI ranks along x1, x2, x3 (OSIRIS axes)"),
        "n_threads": _ext("osiris_n_threads", "OpenMP threads per rank"),
        "grid_axes": _ext("osiris_grid_axes", "Axes of a 1D/2D grid: 'x', 'z', 'xy' or 'xz'"),
        "x1_axis": _ext("osiris_x1", "PICMI axis that becomes x1: 'x', 'y' or 'z'"),
        "extra": _ext("osiris_extra", "Extra deck entries: {'section' or 'section[name]': {key: value}}"),
    }, {"n0_cm3": float | None, "node_number": list[int] | None, "n_threads": int | None,
        "grid_axes": str | None, "x1_axis": str | None, "extra": dict | None}),
    "Species": ({
        "num_par_x": _ext("osiris_num_par_x", "Particles per cell along x1, x2, x3 (overrides the layout)"),
        "num_par_max": _ext("osiris_num_par_max", "Size of the particle buffer per rank"),
        "push_type": _ext("osiris_push_type", "OSIRIS pusher (overrides method)"),
    }, {"num_par_x": list[int] | None, "num_par_max": int | None, "push_type": str | None}),
    "ElectromagneticSolver": ({
        "solver_name": _ext("osiris_solver", "OSIRIS solver (overrides method)"),
        "emf_solver": _ext("osiris_emf_solver", "Entries of the emf_solver section"),
    }, {"solver_name": str | None, "emf_solver": dict | None}),
    "GaussianLaser": ({
        "launch": _ext("osiris_launch", "'box' (zpulse) or 'wall' (zpulse_wall); default: automatic"),
    }, {"launch": str | None}),
}


def _sim_post_init(self, context):
    _session.simulations.append(self)


def _sim_step(self, nsteps=None, **kw):
    """OSIRIS is not driven from Python: the number of steps is recorded for the deck"""
    if nsteps is None:
        nsteps = self.max_steps if self.max_steps is not None else 1
    _steps_taken[id(self)] = _steps_taken.get(id(self), 0) + int(nsteps)
    if not _session.deferred_output:
        _write(self, "os-stdin")


def _sim_run(self):
    _sim_step(self, self.max_steps) if self.max_steps else _sim_write(self, "os-stdin")


def _sim_write(self, file_name="os-stdin"):
    _requested.add(id(self))
    if not _session.deferred_output:
        _write(self, file_name)


def _skipping_foreign(method, kind):
    def wrapper(self, obj, *args, **kw):
        if isinstance(obj, ForeignObject):
            return None
        return getattr(picmistandard.PICMI_Simulation, method)(self, obj, *args, **kw)
    return wrapper


def _write(sim, file_name):
    deck = Converter(sim, file_name=file_name).convert()
    deck.write(file_name)
    print(deck.report(file_name), file=sys.stderr)


_steps_taken = {}
_requested = set()
_SIMULATION_METHODS = {
    "model_post_init": _sim_post_init, "step": _sim_step, "run": _sim_run,
    "write_input_file": _sim_write,
    "add_diagnostic": _skipping_foreign("add_diagnostic", "diagnostic"),
    "add_interaction": _skipping_foreign("add_interaction", "interaction"),
    "add_applied_field": _skipping_foreign("add_applied_field", "applied field"),
}
picmi = _build_picmi_module()

# =========================================================================================
# Analytic expressions: PICMI (SI, Python-like) -> OSIRIS function parser (normalized)
# =========================================================================================


def _num(value):
    """A real number for the deck, in the shortest form with 10 significant digits"""
    value = float(value) + 0.  # no negative zero
    if not math.isfinite(value):
        raise ConversionError(f"The value {value} cannot be written to the deck")
    text = f"{value:.10g}"
    if "e" in text:
        mantissa, exponent = text.split("e")
        text = f"{mantissa if '.' in mantissa else mantissa + '.0'}e{int(exponent)}"
    elif "." not in text:
        text += ".0"
    return text


def _number(value):
    """A number inside an expression"""
    text = _num(value)
    return text[:-2] if text.endswith(".0") else text


def _operand(value):
    """The right-hand side of an operator: the OSIRIS parser does not accept 'x1>-2'"""
    text = value if isinstance(value, str) else (str(value) if isinstance(value, Lin) else _number(value))
    return f"({text})" if text.startswith("-") else text


class Lin:
    """A linear combination of atoms (strings) plus a constant.

    Keeping expressions in this form pushes the unit conversions into the coefficients, so
    '1e23*(1+tanh((z-20e-6)/10e-6))/2' becomes '0.5+0.5*tanh(1.68*x1-2)'.
    """
    __slots__ = ("terms", "const")

    def __init__(self, terms=None, const=0.):
        self.terms = {atom: coef for atom, coef in (terms or {}).items() if coef != 0.}
        self.const = float(const)

    @property
    def is_const(self):
        return not self.terms

    def __add__(self, other):
        terms = dict(self.terms)
        for atom, coef in other.terms.items():
            terms[atom] = terms.get(atom, 0.) + coef
        return Lin(terms, self.const + other.const)

    def scaled(self, factor):
        return Lin({atom: coef * factor for atom, coef in self.terms.items()}, self.const * factor)

    def __str__(self):
        out = ""
        if self.const != 0. or not self.terms:
            out = _number(self.const)
        for atom, coef in self.terms.items():
            sign = "-" if coef < 0 else ("+" if out else "")
            size = abs(coef)
            if atom.startswith("1/"):
                body = _number(size) + atom[1:]
            elif math.isclose(size, 1., rel_tol=1e-12):
                # '-f(a,g(b,c))' is mis-parsed by OSIRIS, '-1*f(...)' is not
                body = atom if sign != "-" or out else "1*" + atom
            else:
                body = _number(size) + "*" + atom
            out += sign + body
        return out

    def atom(self):
        """As a factor of a product"""
        if self.is_const:
            text = _number(self.const)
            return f"({text})" if self.const < 0 else text
        if self.const == 0. and len(self.terms) == 1:
            (atom, coef), = self.terms.items()
            if coef == 1.:
                return atom
        return f"({self})"

    def split(self):
        """(coefficient, atom): a numeric factor is pulled out, so that the units cancel"""
        if self.const == 0. and len(self.terms) == 1:
            (atom, coef), = self.terms.items()
            return coef, atom
        if self.is_const:
            return 1., self.atom()
        factor = abs(self.const) or max(map(abs, self.terms.values()))
        return factor, self.scaled(1. / factor).atom()


def _simple(atom):
    """Whether an atom can be raised to a power or divide something without parentheses"""
    if re.fullmatch(r"[A-Za-z_]\w*|[\d.]+", atom):
        return atom
    match = re.match(r"[A-Za-z_]\w*(?=\()|(?=\()", atom)
    if match:
        depth = 0
        for i in range(match.end(), len(atom)):
            depth += {"(": 1, ")": -1}.get(atom[i], 0)
            if depth == 0:
                return atom if i == len(atom) - 1 else f"({atom})"
    return f"({atom})"


_FUNCTIONS = {  # PICMI name -> (OSIRIS name, numpy function)
    "sqrt": ("sqrt", np.sqrt), "exp": ("exp", np.exp), "log": ("log", np.log),
    "log10": ("log10", np.log10), "sin": ("sin", np.sin), "cos": ("cos", np.cos),
    "tan": ("tan", np.tan), "asin": ("asin", np.arcsin), "acos": ("acos", np.arccos),
    "atan": ("atan", np.arctan), "sinh": ("sinh", np.sinh), "cosh": ("cosh", np.cosh),
    "tanh": ("tanh", np.tanh), "abs": ("abs", np.abs), "floor": ("floor", np.floor),
    "ceil": ("ceiling", np.ceil), "atan2": ("atan2", np.arctan2), "fmod": ("modulo", np.mod),
}
_ALIASES = {"arcsin": "asin", "arccos": "acos", "arctan": "atan", "arctan2": "atan2",
            "fabs": "abs", "ceiling": "ceil", "ln": "log", "modulo": "fmod", "mod": "fmod",
            "where": "if_", "minimum": "min", "maximum": "max", "power": "pow"}
_PARSER_CONSTANTS = {
    "pi": math.pi, "clight": constants.c, "epsilon0": constants.ep0, "mu0": constants.mu0,
    "q_e": constants.q_e, "m_e": constants.m_e, "m_p": constants.m_p, "m_u": constants.m_u,
    "hbar": constants.hbar, "kb": constants.kb, "True": 1., "False": 0.,
}
_COMPARE = {ast.Lt: "<", ast.LtE: "<=", ast.Gt: ">", ast.GtE: ">=", ast.Eq: "==", ast.NotEq: "!="}


class Expression:
    """An analytic PICMI expression: can be evaluated and translated"""

    def __init__(self, text, parameters=None):
        self.text = str(text)
        self.parameters = dict(parameters or {})
        source = self.text.replace("\n", " ").replace("^", "**")
        source = source.replace("&&", " and ").replace("||", " or ")
        source = re.sub(r"!(?!=)", " not ", source)
        source = re.sub(r"\bif\s*\(", "if_(", source).strip()
        try:
            self.tree = ast.parse(source, mode="eval").body
        except SyntaxError as err:
            raise ConversionError(f"Cannot read the expression '{self.text}': {err.msg}") from None

    def names(self):
        calls = {id(n.func) for n in ast.walk(self.tree) if isinstance(n, ast.Call)}
        names = set()
        for node in ast.walk(self.tree):
            if isinstance(node, ast.Name) and id(node) not in calls:
                if node.id in self.parameters and isinstance(self.parameters[node.id], str):
                    names |= Expression(self.parameters[node.id], self.parameters).names()
                elif node.id not in self.parameters:
                    names.add(node.id)
        return names

    def _lookup(self, name):
        if name in self.parameters:
            value = self.parameters[name]
            if isinstance(value, str):
                return Expression(value, {k: v for k, v in self.parameters.items() if k != name})
            return float(value)
        if name in _PARSER_CONSTANTS:
            return _PARSER_CONSTANTS[name]
        raise ConversionError(f"'{name}' in the expression '{self.text}' is neither a coordinate nor a given parameter")

    @staticmethod
    def _call_name(node):
        name = node.func.attr if isinstance(node.func, ast.Attribute) else getattr(node.func, "id", "?")
        return _ALIASES.get(name, name)

    # --- numerical value
    def __call__(self, **variables):
        with np.errstate(all="ignore"):
            return np.asarray(self._value(self.tree, variables), dtype=float)

    def _value(self, node, v):
        val = lambda n: self._value(n, v)  # noqa: E731
        if isinstance(node, ast.Constant):
            return float(node.value)
        if isinstance(node, ast.Name):
            if node.id in v:
                return v[node.id]
            found = self._lookup(node.id)
            return found(**v) if isinstance(found, Expression) else found
        if isinstance(node, ast.UnaryOp):
            x = val(node.operand)
            return -x if isinstance(node.op, ast.USub) else (
                np.where(np.asarray(x) == 0, 1., 0.) if isinstance(node.op, ast.Not) else x)
        if isinstance(node, ast.BinOp):
            a, b, op = val(node.left), val(node.right), type(node.op)
            if op is ast.Pow:
                return np.power(np.asarray(a, dtype=float), b)
            if op in (ast.BitAnd, ast.BitOr):
                a, b = np.asarray(a) != 0, np.asarray(b) != 0
                return np.where(a & b if op is ast.BitAnd else a | b, 1., 0.)
            table = {ast.Add: np.add, ast.Sub: np.subtract, ast.Mult: np.multiply,
                     ast.Div: np.divide, ast.Mod: np.mod}
            if op in table:
                return table[op](a, b)
        if isinstance(node, ast.Compare):
            out, left = 1., val(node.left)
            table = {"<": np.less, "<=": np.less_equal, ">": np.greater, ">=": np.greater_equal,
                     "==": np.equal, "!=": np.not_equal}
            for op, right in zip(node.ops, node.comparators):
                right = val(right)
                out = out * np.where(table[_COMPARE[type(op)]](left, right), 1., 0.)
                left = right
            return out
        if isinstance(node, ast.BoolOp):
            parts = [np.asarray(val(n)) != 0 for n in node.values]
            join = np.logical_and if isinstance(node.op, ast.And) else np.logical_or
            out = parts[0]
            for part in parts[1:]:
                out = join(out, part)
            return np.where(out, 1., 0.)
        if isinstance(node, ast.IfExp):
            return np.where(np.asarray(val(node.test)) != 0, val(node.body), val(node.orelse))
        if isinstance(node, ast.Call):
            name, args = self._call_name(node), [val(a) for a in node.args]
            if name == "if_":
                return np.where(np.asarray(args[0]) != 0, args[1], args[2])
            if name in ("min", "max"):
                join = np.minimum if name == "min" else np.maximum
                out = args[0]
                for arg in args[1:]:
                    out = join(out, arg)
                return out
            if name == "pow":
                return np.power(np.asarray(args[0], dtype=float), args[1])
            if name == "heaviside":
                return np.heaviside(args[0], args[1] if len(args) > 1 else 1.)
            if name in _FUNCTIONS:
                return _FUNCTIONS[name][1](*args)
            raise ConversionError(f"The function {name}() in '{self.text}' does not exist in OSIRIS")
        raise ConversionError(f"Cannot translate '{ast.unparse(node)}' in '{self.text}'")

    # --- translation
    def translate(self, variables):
        """As a Lin; variables maps the PICMI coordinates to Lin objects"""
        return self._lin(self.tree, variables)

    def _lin(self, node, v):
        lin = lambda n: self._lin(n, v)  # noqa: E731
        if isinstance(node, ast.Constant):
            return Lin(const=float(node.value))
        if isinstance(node, ast.Name):
            if node.id in v:
                return v[node.id]
            found = self._lookup(node.id)
            return found.translate(v) if isinstance(found, Expression) else Lin(const=found)
        if isinstance(node, ast.UnaryOp):
            x = lin(node.operand)
            if isinstance(node.op, ast.USub):
                return x.scaled(-1.)
            if isinstance(node.op, ast.Not):
                return Lin({f"not({x})": 1.}) if not x.is_const else Lin(const=float(x.const == 0.))
            return x
        if isinstance(node, ast.BinOp):
            a, b, op = lin(node.left), lin(node.right), type(node.op)
            if op is ast.Add:
                return a + b
            if op is ast.Sub:
                return a + b.scaled(-1.)
            if op is ast.Mult:
                return self._product(a, b)
            if op is ast.Div:
                return self._product(a, self._power(b, Lin(const=-1.)))
            if op is ast.Pow:
                return self._power(a, b)
            if op is ast.Mod:
                return self._function("fmod", [a, b])
            if op in (ast.BitAnd, ast.BitOr):
                return self._logic([a, b], "&&" if op is ast.BitAnd else "||")
        if isinstance(node, ast.Compare):
            left, parts = lin(node.left), []
            for op, right in zip(node.ops, node.comparators):
                right = lin(right)
                symbol = _COMPARE[type(op)]
                if left.is_const and right.is_const:
                    parts.append(Lin(const=float(eval(f"{left.const!r}{symbol}{right.const!r}"))))  # two floats
                else:
                    parts.append(self._comparison(left, symbol, right))
                left = right
            return self._logic(parts, "&&")
        if isinstance(node, ast.BoolOp):
            return self._logic([lin(n) for n in node.values], "&&" if isinstance(node.op, ast.And) else "||")
        if isinstance(node, ast.IfExp):
            return self._if(lin(node.test), lin(node.body), lin(node.orelse))
        if isinstance(node, ast.Call):
            name, args = self._call_name(node), [lin(a) for a in node.args]
            if name == "if_":
                return self._if(*args)
            if name in ("min", "max"):
                out = args[0]
                for arg in args[1:]:
                    if out.is_const and arg.is_const:
                        out = Lin(const=(min if name == "min" else max)(out.const, arg.const))
                    else:
                        out = Lin({f"{name}({out},{arg})": 1.})
                return out
            if name == "pow":
                return self._power(*args)
            if name == "heaviside":
                at_zero = args[1].const if len(args) > 1 else 1.
                if at_zero == 1.:
                    return Lin({f"step({args[0]})": 1.})
                return Lin({f"if({args[0]}>0,1,if({args[0]}==0,{_number(at_zero)},0))": 1.})
            if name in _FUNCTIONS:
                return self._function(name, args)
            raise ConversionError(f"The function {name}() in '{self.text}' does not exist in OSIRIS")
        raise ConversionError(f"Cannot translate '{ast.unparse(node)}' in '{self.text}'")

    @staticmethod
    def _comparison(left, symbol, right):
        """Variables on the left, the normalized constant on the right"""
        difference = left + right.scaled(-1.)
        if difference.is_const:
            return Lin(const=float(eval(f"{difference.const!r}{symbol}0.")))  # two floats
        factor = max(difference.terms.values(), key=abs)
        if factor < 0:
            symbol = {"<": ">", "<=": ">=", ">": "<", ">=": "<="}.get(symbol, symbol)
        difference = difference.scaled(1. / factor)
        return Lin({f"({Lin(difference.terms)}{symbol}{_operand(Lin(const=-difference.const))})": 1.})

    @staticmethod
    def _product(a, b):
        if a.is_const:
            return b.scaled(a.const)
        if b.is_const:
            return a.scaled(b.const)
        (ca, aa), (cb, ab) = a.split(), b.split()
        if ab.startswith("1/"):
            return Lin({aa + ab[1:]: ca * cb})
        if aa.startswith("1/"):
            return Lin({ab + aa[1:]: ca * cb})
        return Lin({f"{aa}*{ab}": ca * cb})

    @staticmethod
    def _power(a, b):
        if not b.is_const:
            return Lin({f"pow({a},{b})": 1.})
        if a.is_const:
            return Lin(const=a.const ** b.const)
        if b.const == 0.:
            return Lin(const=1.)
        if b.const == 1.:
            return a
        coef, atom = a.split()
        if b.const != int(b.const):  # '^' truncates the exponent to an integer in OSIRIS
            if coef < 0.:
                coef, atom = 1., a.atom()
            if abs(b.const) == 0.5:
                inner = atom[1:-1] if _simple(atom) == atom and atom.startswith("(") else atom
                atom = f"sqrt({inner})"
            else:
                return Lin({f"pow({atom},{_number(b.const)})": coef ** b.const})
            return Lin({atom if b.const > 0 else f"1/{atom}": coef ** b.const})
        n = int(b.const)
        atom = _simple(atom)
        if abs(n) > 1:
            atom = f"{atom}^{abs(n)}"
        return Lin({atom if n > 0 else f"1/{atom}": coef ** n})

    @staticmethod
    def _logic(parts, symbol):
        variable = [p for p in parts if not p.is_const]
        for p in parts:
            if p.is_const and (p.const == 0.) == (symbol == "&&"):
                return Lin(const=float(symbol == "||"))
        if not variable:
            return Lin(const=float(symbol == "&&"))
        if len(variable) == 1:
            return variable[0]
        return Lin({"(" + symbol.join(p.atom() for p in variable) + ")": 1.})

    @staticmethod
    def _if(test, yes, no):
        if test.is_const:
            return yes if test.const != 0. else no
        return Lin({f"if({test},{yes},{no})": 1.})

    @staticmethod
    def _function(name, args):
        if all(a.is_const for a in args):
            return Lin(const=float(_FUNCTIONS[name][1](*[a.const for a in args])))
        return Lin({f"{_FUNCTIONS[name][0]}({','.join(map(str, args))})": 1.})


def _checked(text):
    """Limits of the OSIRIS function parser (os-fparser.f90)"""
    if len(text) > 1024:
        raise ConversionError(f"An expression has {len(text)} characters, OSIRIS accepts 1024: {text[:80]}...")
    if len(re.findall(r"(?<![\w.])\d+\.?\d*(?:e-?\d+)?", text)) > 64:
        raise ConversionError(f"An expression has more than 64 numbers, the OSIRIS limit: {text[:80]}...")
    return text


# =========================================================================================
# The deck
# =========================================================================================


class Section:
    def __init__(self, name, entries=(), label=None, comment=None):
        self.name, self.label, self.comment = name, label, comment
        self.entries = OrderedDict(entries)

    @staticmethod
    def _format(value):
        if isinstance(value, (list, tuple, np.ndarray)):
            return ", ".join(Section._format(v) for v in value)
        if isinstance(value, (bool, np.bool_)):
            return ".true." if value else ".false."
        if isinstance(value, (int, np.integer)):
            return str(int(value))
        if isinstance(value, (float, np.floating)):
            return _num(value)
        return '"' + str(value).replace('"', "'") + '"'

    def __str__(self):
        lines = [f"!----- {self.comment} -----"] if self.comment else []
        lines += [self.name, "{"]
        for key, value in self.entries.items():
            if value is not None:
                lines.append(f"  {key} = {self._format(value)},")
        return "\n".join(lines + ["}"])


class Deck:
    def __init__(self):
        self.sections, self.header, self.notes = [], [], []
        self.files = []  # (file name, function that writes it)

    def add(self, name, entries=(), label=None, comment=None):
        self.sections.append(Section(name, entries, label, comment))
        return self.sections[-1]

    def note(self, kind, text):
        """kind: 'CHOICE' (settled here), 'CHANGED' (approximated) or 'NOT CONVERTED'"""
        if (kind, text) not in self.notes:
            self.notes.append((kind, text))

    def override(self, extra):
        for target, entries in (extra or {}).items():
            match = re.fullmatch(r"(\w+)(?:\[(.+)\])?", target)
            found = [s for s in self.sections
                     if match and s.name == match[1] and match[2] in (None, s.label)]
            if not found:
                known = sorted({s.name + (f"[{s.label}]" if s.label else "") for s in self.sections})
                raise ConversionError(f"No section '{target}' in the deck. Sections: {', '.join(known)}")
            for section in found:
                for key, value in entries.items():
                    for old in list(section.entries):
                        if old.split("(")[0] == key.split("(")[0]:
                            del section.entries[old]
                    section.entries[key] = value

    def __str__(self):
        head = [f"! {line}".rstrip() for line in self.header]
        if self.notes:
            head += ["!", "! Conversion notes:"]
            for kind, text in self.notes:
                head += _wrap(f"[{kind}] {text}")
        return "\n".join(head) + "\n\n" + "\n\n".join(map(str, self.sections)) + "\n"

    def write(self, file_name):
        with open(file_name, "w") as f:
            f.write(str(self))
        for name, writer in self.files:
            writer(os.path.join(os.path.dirname(os.path.abspath(file_name)), name))

    def report(self, file_name):
        lines = [f"picmi2osiris: wrote {file_name}" + "".join(f" and {n}" for n, _ in self.files)]
        lines += ["  " + line for line in self.header[2:] if line]
        lines += [f"  [{kind}] {text}" for kind, text in self.notes]
        return "\n".join(lines)


def _wrap(text, width=94):
    lines, line = [], "!  -"
    for word in text.split():
        if len(line) + len(word) + 1 > width:
            lines.append(line)
            line = "!   "
        line += " " + word
    return lines + [line]


# =========================================================================================
# The converter
# =========================================================================================

def _kind(obj):
    """The name of the PICMI class of an object, e.g. 'UniformDistribution'"""
    for cls in type(obj).__mro__:
        if cls.__name__.startswith("PICMI_"):
            return cls.__name__[len("PICMI_"):]
    return type(obj).__name__


def _axis_of(vector, what):
    """The axis name and sign of a vector that is parallel to an axis"""
    vector = np.asarray(vector, dtype=float)
    size = np.linalg.norm(vector)
    i = int(np.argmax(np.abs(vector)))
    if size == 0. or abs(abs(vector[i]) / size - 1.) > 1e-9:
        raise ConversionError(f"{what} {list(vector)} is not parallel to an axis, which OSIRIS pulses require")
    return "xyz"[i], float(np.sign(vector[i]))


class Converter:
    def __init__(self, sim, file_name="os-stdin", **options):
        self.sim, self.file_name = sim, file_name
        self.opt = {k: v for k, v in options.items() if v is not None}
        self.deck = Deck()
        self.note = self.deck.note

    def option(self, name, attribute=None):
        return self.opt.get(name, getattr(self.sim, attribute or name, None))

    # ------------------------------------------------------------------------------ driver
    def convert(self):
        self._check_simulation()
        self._collect_species()
        self._set_axes()
        self._set_grid()
        self._set_solver()
        self._set_reference()
        self._set_time()
        self._set_ionization()
        self._set_diagnostics()

        self._write_setup()
        self._write_fields()
        self._write_particles()
        self._write_lasers()
        self._write_current()

        for names, text in ((_session.foreign_arguments, "parameters of other codes"),
                            (_session.foreign_objects, "objects that are not part of the PICMI standard")):
            if names:
                self.note("NOT CONVERTED", f"{text}: {', '.join(names)}")
        self.deck.override(getattr(self.sim, "extra", None))
        self.deck.override(self.opt.get("extra"))
        self._write_header()
        return self.deck

    def _check_simulation(self):
        sim = self.sim
        if sim.solver is None:
            raise ConversionError("The simulation has no solver, so there is no grid either")
        if _kind(sim.solver) != "ElectromagneticSolver":
            raise ConversionError(f"{_kind(sim.solver)}: OSIRIS solves the full Maxwell equations only")
        if sim.gamma_boost not in (None, 1.):
            if not self.opt.get("lab_frame"):
                raise ConversionError(
                    f"gamma_boost = {sim.gamma_boost}: boosted-frame runs are not converted, since OSIRIS expects "
                    "the plasma, the box and the times in the boosted frame. Use --lab-frame to write the same "
                    "problem in the lab frame (give the length of the run with --tmax-fs)")
            self.note("CHANGED", f"gamma_boost = {sim.gamma_boost} dropped: this deck is in the lab frame")
        if sim.load_balancing is not None:
            self.note("NOT CONVERTED", "load_balancing (code dependent): set lb_type in the grid section")

    # ----------------------------------------------------------------------------- species
    def _collect_species(self):
        """Flatten MultiSpecies and lists of distributions into one entry per OSIRIS species"""
        self.species = []
        for i, item in enumerate(self.sim.species):
            members = item.species_instances_list if _kind(item) == "MultiSpecies" else [item]
            for sp in members:
                if self.sim.injection_plane_positions[i] is not None:
                    raise ConversionError(f"Species {sp.name}: injection through a plane is not converted "
                                          "(OSIRIS uses the cathode section)")
                dists, layouts = sp.initial_distribution, self.sim.layouts[i]
                dists = dists if isinstance(dists, list) else [dists]
                layouts = layouts if isinstance(layouts, list) else [layouts] * len(dists)
                q, m, element = self._charge_and_mass(sp)
                name = re.sub(r"[^\w+.-]", "_", sp.name or sp.particle_type or f"species_{len(self.species) + 1}")
                if len(dists) > 1:
                    self.note("CHANGED", f"species {name} has {len(dists)} distributions: one OSIRIS species for each")
                for j, (dist, layout) in enumerate(zip(dists, layouts)):
                    label = name if len(dists) == 1 else f"{name}_{j + 1}"
                    while label in [s["name"] for s in self.species]:
                        label += "_"
                    self.species.append(dict(
                        name=label, picmi=sp, dist=dist, layout=layout, q=q, m=m, element=element,
                        scale=1. if sp.density_scale is None else sp.density_scale,
                        self_field=self.sim.initialize_self_fields[i]))

    @staticmethod
    def _charge_and_mass(sp):
        """Charge [e], mass [kg] and element of a species"""
        q = m = element = None
        kind = sp.particle_type
        if kind is not None:
            key = kind.lower().replace("-", "").replace("_", "")
            isotope = re.fullmatch(r"#?(\d*)([A-Z][a-z]?)", kind)
            named = {"hydrogen": "H", "helium": "He", "lithium": "Li", "carbon": "C", "nitrogen": "N",
                     "oxygen": "O", "neon": "Ne", "argon": "Ar", "aluminium": "Al", "xenon": "Xe"}.get(key)
            if key in ELEMENTARY:
                q, m = ELEMENTARY[key]
            elif key in ("photon", "gamma"):
                raise ConversionError("Photon species are not converted")
            elif named or (isotope and isotope[2] in ATOMIC_MASS):
                element = named or isotope[2]
                number = int(isotope[1]) if isotope and isotope[1] else None
                m = ISOTOPE_MASS.get((element, number), number or ATOMIC_MASS[element]) * constants.m_u
                q = 0. if sp.charge_state is None else float(sp.charge_state)
            elif sp.charge is None or sp.mass is None:
                raise ConversionError(f"Unknown particle type '{kind}': give charge and mass explicitly")
        if sp.charge is not None:
            q = sp.charge / constants.q_e
        if sp.mass is not None:
            m = sp.mass
        if q is None or m is None:
            raise ConversionError(f"Species {sp.name}: neither a particle type nor both charge and mass are given")
        return q, m, element

    # -------------------------------------------------------------------------------- axes
    def _set_axes(self):
        """Choose the axes of the PICMI grid and their order in OSIRIS"""
        grid = self.grid = self.sim.solver.grid
        kind = _kind(grid)
        self.cylindrical = kind == "CylindricalGrid"
        dims = {"Cartesian1DGrid": 1, "Cartesian2DGrid": 2, "Cartesian3DGrid": 3, "CylindricalGrid": 2}
        if kind not in dims:
            raise ConversionError(f"Unknown grid {kind}")
        self.ndim = dims[kind]
        laser_axes = [_axis_of(l.propagation_direction, "The laser direction")[0]
                      for l in self.sim.lasers if hasattr(l, "propagation_direction")]
        if self.cylindrical:
            self.axes = ["r", "z"]
            self.x = ["z", "r"]
            self.p = [("z", 1.), ("r", 1.), ("t", 1.)]
            return
        if self.ndim == 3:
            self.axes = ["x", "y", "z"]
        else:
            self.axes = self._guess_plane(laser_axes)

        first = self.option("x1_axis")
        if first is None:
            first = next((a for a in laser_axes if a in self.axes), None)
            window = self._window_vector()
            if first is None and any(window):
                first = self.axes[int(np.argmax(np.abs(window)))]
            if first is None:
                for s in self.species:
                    u = np.abs(self._directed(s["dist"]))
                    if u.max() > 2 * constants.c and "xyz"[int(np.argmax(u))] in self.axes:
                        first = "xyz"[int(np.argmax(u))]
            if first is None:
                first = "z" if "z" in self.axes else self.axes[0]
        if first not in self.axes:
            raise ConversionError(f"x1 cannot be {first}: the grid has the axes {', '.join(self.axes)}")

        if self.ndim == 3:
            i = "xyz".index(first)
            self.x = ["xyz"[(i + k) % 3] for k in range(3)]  # cyclic, so it stays right-handed
            self.p = [(a, 1.) for a in self.x]
        else:
            self.x = [first] + [a for a in self.axes if a != first]
            e1 = np.eye(3)["xyz".index(first)]
            second = self.x[1] if self.ndim == 2 else "xyz"[("xyz".index(first) + 1) % 3]
            e3 = np.cross(e1, np.eye(3)["xyz".index(second)])
            third = int(np.argmax(np.abs(e3)))
            self.p = [(first, 1.), (second, 1.), ("xyz"[third], float(np.sign(e3[third])))]

    def _guess_plane(self, laser_axes):
        """The standard names the axes of a 2D grid x, y (1D: x), WarpX uses x, z (1D: z)"""
        choices = {1: ("x", "z"), 2: ("xy", "xz")}[self.ndim]
        given = self.option("grid_axes")
        if given is not None:
            if given not in choices:
                raise ConversionError(f"The axes of a {self.ndim}D grid are one of {', '.join(choices)}, not {given}")
            return list(given)
        uses = set(laser_axes)
        for s in self.species:
            dist = s["dist"]
            for name in ("density_expression", "momentum_expressions", "momentum_spread_expressions"):
                values = getattr(dist, name, None) or []
                for text in [values] if isinstance(values, str) else values:
                    if text is not None:
                        uses |= Expression(text, dist.user_defined_kw).names()
            if dist is not None:
                u = np.abs(self._directed(dist))
                if u.any():
                    uses.add("xyz"[int(np.argmax(u))])
                for bound in (getattr(dist, "lower_bound", None) or []), (getattr(dist, "upper_bound", None) or []):
                    uses |= {a for a, b in zip("xyz", bound) if b is not None}
        other = "y" if self.ndim == 2 else "x"
        if "z" in uses and (other not in uses or "z" in laser_axes):
            axes, why = choices[1], "the script uses z"
        elif "z" not in uses and other in uses:
            axes, why = choices[0], f"the script uses {other}"
        elif _session.source_code == "pywarpx":
            axes, why = choices[1], "the WarpX convention"
        else:
            axes, why = choices[0], "the PICMI convention"
        self.note("CHOICE", f"the {self.ndim}D grid is taken as {', '.join(axes)} ({why}); change it with --axes")
        return list(axes)

    @staticmethod
    def _directed(dist):
        u = getattr(dist, "centroid_velocity", None) or getattr(dist, "directed_velocity", None) or [0., 0., 0.]
        return np.asarray(u, dtype=float)

    def _by_grid(self, values):
        """Values given per grid axis (or per x, y, z) in OSIRIS order"""
        values = list(values)
        if len(values) == 3 and self.ndim < 3 and not self.cylindrical:
            return [values["xyz".index(a)] for a in self.x]
        return [values[self.axes.index(a)] for a in self.x]

    def _position(self, vector):
        """A vector (x, y, z) as a position on the OSIRIS axes"""
        if self.cylindrical:
            return [vector[2], vector[0]]
        return [vector["xyz".index(a)] for a in self.x]

    def _vector(self, vector):
        """The components of a vector (x, y, z) along x1, x2, x3"""
        if self.cylindrical:
            return [vector[2], vector[0], vector[1]]
        return [sign * vector["xyz".index(a)] if vector["xyz".index(a)] else 0. for a, sign in self.p]

    def _component(self, axis):
        """The OSIRIS index of a PICMI vector component, and its sign"""
        axis = {"x": "r", "y": "t"}.get(axis, axis) if self.cylindrical else axis
        for i, (a, sign) in enumerate(self.p):
            if a == axis:
                return i + 1, sign
        raise ConversionError(f"There is no component {axis} in this geometry")

    # -------------------------------------------------------------------------------- grid
    def _window_vector(self):
        v = self.grid.moving_window_velocity
        if v is None:
            return [0.] * self.ndim
        v = list(v)
        if len(v) == 3 and self.ndim < 3:
            return [v["xyz".index({"r": "x"}.get(a, a))] for a in self.axes]
        return v

    def _set_grid(self):
        grid = self.grid
        self.nx = [int(n) for n in self._by_grid(grid.number_of_cells)]
        self.xmin = np.array(self._by_grid(grid.lower_bound), dtype=float)  # SI
        self.xmax = np.array(self._by_grid(grid.upper_bound), dtype=float)
        self.dx = (self.xmax - self.xmin) / self.nx
        window = np.array(self._by_grid(self._window_vector()), dtype=float)
        if (window < 0).any():
            raise ConversionError("The OSIRIS window moves towards +x1 only: mirror the problem in the script")
        self.window = window
        low = [b.lower() if isinstance(b, str) else b for b in self._by_grid(grid.lower_boundary_conditions)]
        high = [b.lower() if isinstance(b, str) else b for b in self._by_grid(grid.upper_boundary_conditions)]
        self.periodic = []
        for a, lo, hi in zip(self.x, low, high):
            if (lo == "periodic") != (hi == "periodic"):
                raise ConversionError(f"Only one boundary along {a} is periodic")
            self.periodic.append(lo == "periodic")
        self.field_bc = list(zip(low, high))
        plow = self._by_grid(grid.lower_boundary_conditions_particles)
        phigh = self._by_grid(grid.upper_boundary_conditions_particles)
        self.particle_bc = [tuple(b.lower() if isinstance(b, str) else b for b in pair) for pair in zip(plow, phigh)]
        if list(grid.lower_bound_particles) != list(grid.lower_bound) or \
                list(grid.upper_bound_particles) != list(grid.upper_bound):
            self.note("NOT CONVERTED", "particle boundaries that differ from the field boundaries")
        if self.cylindrical and self.xmin[1] != 0.:
            raise ConversionError("A cylindrical OSIRIS grid starts on the axis: rmin must be 0")
        for a, moving, periodic in zip(self.x, window, self.periodic):
            if moving and periodic:
                raise ConversionError(f"The window moves along {a}, which is periodic: OSIRIS does not allow that")
        if getattr(grid, "refined_regions", None):
            self.note("NOT CONVERTED", "refined_regions: OSIRIS has no mesh refinement, the coarse grid is used")
        self.modes = getattr(grid, "n_azimuthal_modes", None) or 1
        if self.cylindrical and self.opt.get("axisymmetric") and self.modes > 1:
            self.note("CHANGED", f"n_azimuthal_modes = {self.modes} reduced to the axisymmetric mode")
            self.modes = 1
        self.quasi3d = self.cylindrical and self.modes > 1
        if self.quasi3d:
            self.note("CHOICE", f"n_azimuthal_modes = {self.modes} needs the quasi-3D algorithm, which the open-source "
                                "OSIRIS does not have. UNTESTED: the quasi-3D keywords (algorithm, n_cyl_modes, "
                                "num_par_theta, *_cyl_m reports) must be checked against your branch")

    def _field_boundaries(self):
        table = {"open": "open", "absorbing_silver_mueller": "lindman", "dirichlet": "conducting",
                 "reflective": "conducting", "neumann": "reflecting", "pec": "conducting", "pmc": "reflecting"}
        out = []
        for i, pair in enumerate(self.field_bc):
            if self.periodic[i] or self.window[i]:
                out.append(None)  # periodic and moving-window boundaries override the local ones
                continue
            types_ = []
            for side, bc in enumerate(pair):
                if self.cylindrical and i == 1 and side == 0:
                    types_.append("axial")
                elif bc in table:
                    types_.append(table[bc])
                else:
                    raise ConversionError(f"Field boundary condition '{bc}' along {self.x[i]} is not known to OSIRIS")
            out.append(types_)
        walls = {i for i, t in enumerate(out) if t and {"conducting", "reflecting"} & set(t)}
        lindman = [i for i, t in enumerate(out) if t and "lindman" in t]
        absorbing = [i for i, t in enumerate(out) if t and {"open", "lindman"} & set(t)]
        if len(lindman) > 1:
            self.note("CHANGED", "Silver-Mueller boundaries in more than one direction: perfectly matched layers instead")
            out = [t and ["open" if b == "lindman" else b for b in t] for t in out]
        elif any(walls - {i} for i in absorbing if "open" in out[i]):
            # OSIRIS refuses perfectly matched layers that touch conducting or reflecting walls
            if len(absorbing) > 1:
                raise ConversionError("OSIRIS cannot combine open boundaries in several directions with conducting ones")
            i = absorbing[0]
            out[i] = ["lindman" if b == "open" else b for b in out[i]]
            self.note("CHANGED", f"open boundaries along {self.x[i]} use Lindman conditions: OSIRIS does not allow "
                                 "perfectly matched layers that touch conducting walls")
        return out

    # ------------------------------------------------------------------------------ solver
    def _set_solver(self):
        solver, dx, c = self.sim.solver, self.dx, constants.c
        method = solver.method
        yee = 1. / math.sqrt(sum(1. / dx**2)) / c
        # largest time step of the PICMI method, which cfl refers to
        self.picmi_limit = yee if method in (None, "Yee", "ECT", "DS") else min(dx) / c
        high_order = 1. / math.sqrt((math.pi / 2 / dx[0])**2 + sum(1. / dx[1:]**2)) / c
        xu = dict(type="xu", solver_ord=2, n_coef=16, weight_n=10, weight_w=0.3, correct_current=True)
        name, entries = "yee", {}
        if method == "CKC":
            name = "ndfx"
        elif method == "Lehe":
            name = "lehe"
        elif method in ("PSATD", "GPSTD"):
            name, entries = "custom", xu
        elif method == "PSTD":
            name, entries = "custom", dict(type="standard", solver_ord=16, n_coef=8, correct_current=True)
        elif method in ("DS", "ECT"):
            self.note("CHANGED", f"the {method} solver does not exist in OSIRIS: Yee solver instead")
        if self.ndim == 1 and name != "yee":
            self.note("CHANGED", f"{method} solver: OSIRIS has only the Yee solver in 1D")
            name, entries = "yee", {}
        elif self.cylindrical and name in ("ndfx", "lehe"):
            self.note("CHANGED", f"{method} solver: not available in cylindrical geometry, Yee solver instead")
            name = "yee"
        elif name == "ndfx" and any(dx[1:] < dx[0] * (1 - 1e-9)):
            self.note("CHANGED", "CKC solver: the OSIRIS equivalent (ndfx) needs dx1 <= dx2, dx3. Yee solver instead")
            name = "yee"
        elif name == "ndfx":
            self.note("CHANGED", "CKC solver: replaced by ndfx (Pukhov 1999), which is also free of dispersion along x1")
        elif name == "custom":
            what = "xu (n_coef = 16), nearly free of dispersion along x1" if method != "PSTD" else "standard, order 16 along x1"
            self.note("CHANGED", f"{method} is not available in OSIRIS: customized finite-difference solver '{what}'")
        if solver.solver_name is not None:
            name, entries = solver.solver_name, {}
        if self.opt.get("solver"):
            name, entries = self.opt["solver"], {}
        if solver.emf_solver:
            entries = solver.emf_solver
        self.solver, self.solver_entries = name, entries
        limits = {"yee": yee, "ndfx": dx[0] / c, "lehe": dx[0] / c, "custom": high_order, "fei": high_order}
        self.osiris_limit = limits.get(name, yee)
        self.limit_reason = f"the limit of the OSIRIS {name} solver"
        if name in ("ndfx", "lehe") and any({"open", "lindman"} & set(t) for t in self._field_boundaries() if t):
            # OSIRIS accepts dt = dx1, but then the fields grow exponentially from the absorbing layers,
            # which use the Yee scheme. Found by scanning dt in vacuum: ndfx is stable up to the Yee limit, lehe up to ~0.9 dx1
            self.osiris_limit = yee if name == "ndfx" else 0.9 * yee
            self.limit_reason = f"the OSIRIS {name} solver becomes unstable at open boundaries above this step"
        for flag in ("galilean_velocity", "divE_cleaning", "divB_cleaning", "pml_divE_cleaning", "pml_divB_cleaning",
                     "subcycling"):
            value = getattr(solver, flag)
            if value and np.any(value):
                why = "the OSIRIS current deposition conserves charge" if "div" in flag else "no equivalent in OSIRIS"
                self.note("NOT CONVERTED", f"solver.{flag}: {why}")
        if solver.stencil_order is not None and method not in ("Yee", None):
            self.note("NOT CONVERTED", f"solver.stencil_order = {solver.stencil_order}")
        for item in ("pml_cells", "guard_cells"):
            value = getattr(self.grid, item)
            if value and item == "guard_cells":
                self.note("NOT CONVERTED", "guard_cells: OSIRIS sets them from the solver and the interpolation")

    # --------------------------------------------------------------------------- reference
    def _density(self, dist, x, y, z):
        """Number density [m^-3] of a distribution at given positions (arrays)"""
        kind = _kind(dist)
        one = np.ones(np.broadcast(x, y, z).shape)
        if kind == "GaussianBunchDistribution":
            size = np.array(dist.rms_bunch_size, dtype=float)
            arg = sum(((v - c0) / s)**2 for v, c0, s in zip((x, y, z), dist.centroid_position, size))
            return one * dist.n_physical_particles / ((2 * math.pi)**1.5 * size.prod()) * np.exp(-arg / 2)
        if kind in ("ParticleListDistribution", "FromFileDistribution"):
            return 0. * one
        if kind == "UniformDistribution":
            n = dist.density * one
        elif kind == "AnalyticDistribution":
            n = one * Expression(dist.density_expression, dist.user_defined_kw)(x=x, y=y, z=z, r=np.hypot(x, y))
        elif kind == "FoilDistribution":
            s = dict(x=x, y=y, z=z)[self._propagation()] * one
            n = dist.density * np.where((s >= dist.front) & (s <= dist.front + dist.thickness), 1., 0.)
            for length, cut, depth in ((dist.exponential_pre_plasma_length, dist.exponential_pre_plasma_cutoff, dist.front - s),
                                       (dist.exponential_post_plasma_length, dist.exponential_post_plasma_cutoff,
                                        s - dist.front - dist.thickness)):
                if length:
                    inside = (depth > 0) & (depth < (cut if cut is not None else np.inf))
                    n = n + dist.density * np.where(inside, np.exp(-np.abs(depth) / length), 0.)
        else:
            raise ConversionError(f"{kind} is not converted (OSIRIS injects from walls with the cathode section)")
        for v, lo, hi in zip((x, y, z), dist.lower_bound, dist.upper_bound):
            n = n * (1. if lo is None else (v >= lo)) * (1. if hi is None else (v <= hi))
        return np.nan_to_num(n, nan=0., posinf=0., neginf=0.)

    def _propagation(self):
        return self.x[0]

    def _sample_positions(self, dist, travel):
        """Positions (x, y, z) that cover the box, where the window goes, and the distribution"""
        grids = {}
        for i, a in enumerate(self.x):
            lo, hi = self.xmin[i], self.xmax[i] + (travel if self.window[i] else 0.)
            points = np.linspace(lo, hi, {1: 4001, 2: 801, 3: 201}[self.ndim] if i == 0 else 41)
            extra = [0.] if lo <= 0 <= hi else []
            if a in "xyz":
                k = "xyz".index(a)
                for bound in (getattr(dist, "lower_bound", None), getattr(dist, "upper_bound", None)):
                    if bound and bound[k] is not None and lo <= bound[k] <= hi:
                        extra.append(bound[k])
                for c0 in [getattr(dist, "centroid_position", None)]:
                    if c0:
                        extra.append(c0[k])
            grids[a] = np.unique(np.concatenate([points, extra]))
        self.samples = grids
        if self.cylindrical:
            z, x = np.meshgrid(grids["z"], grids["r"], indexing="ij")
            return x, np.zeros_like(x), z
        mesh = dict(zip(self.x, np.meshgrid(*[grids[a] for a in self.x], indexing="ij")))
        shape = next(iter(mesh.values()))
        return tuple(mesh.get(a, np.zeros_like(shape)) for a in "xyz")

    def _set_reference(self):
        """The density that the deck is normalized to"""
        steps = self._number_of_steps()
        self.travel = 0. if self.sim.max_time is None and steps is None else \
            self.window.max() * (self.sim.max_time or steps * self._picmi_dt())
        for s in self.species:
            s["peak"] = s["axis"] = 0.
            if s["dist"] is not None:
                n = self._density(s["dist"], *self._sample_positions(s["dist"], self.travel)) * s["scale"]
                s["peak"] = s["axis"] = float(n.max())
                for i in range(self.ndim - 1, 0, -1):  # along x1, through the middle of the box
                    middle = 0. if self.cylindrical else (self.xmin[i] + self.xmax[i]) / 2
                    n = np.take(n, np.argmin(np.abs(self.samples[self.x[i]] - middle)), axis=i)
                s["axis"] = float(n.max()) or s["peak"]
                if s["peak"] <= 0. and _kind(s["dist"]) not in ("ParticleListDistribution", "FromFileDistribution"):
                    self.note("CHOICE", f"species {s['name']}: the density is zero everywhere that this run reaches")
        bunches = ("GaussianBunchDistribution", "ParticleListDistribution", "FromFileDistribution")
        n0, why = self.option("n0_cm3"), "given"
        if n0 is None:
            plasma = [s for s in self.species if s["peak"] > 0 and _kind(s["dist"]) not in bunches]
            # a density given by an expression may also describe a relativistic beam
            plasma = [s for s in plasma if np.abs(self._directed(s["dist"])).max() < constants.c] or plasma
            electrons = [s for s in plasma if s["q"] < 0]
            beams = [s for s in self.species if s["peak"] > 0]
            lasers = [l for l in self.sim.lasers if hasattr(l, "wavelength")]
            if electrons or plasma:
                best = max(electrons or plasma, key=lambda s: s["axis"] * max(abs(s["q"]), 1e-9))
                n0, why = best["axis"] * (abs(best["q"]) or 1.) * 1e-6, f"peak density of {best['name']}" + \
                    (" on axis" if self.ndim > 1 else "")
            elif lasers:
                n0, why = (2 * math.pi * constants.c / lasers[0].wavelength / OSIRIS_WP_PER_SQRT_N0)**2, "critical density of the laser"
            elif beams:
                n0, why = max(s["peak"] for s in beams) * 1e-6, "peak beam density"
            else:
                raise ConversionError("No plasma, laser or beam to take a reference density from: use --n0-cm3")
            if why != "critical density of the laser":
                n0 = float(f"{n0:.3e}")  # the maximum of a sampled profile is not exact anyway
        self.n0 = float(n0)                       # [cm^-3]
        self.wp = OSIRIS_WP_PER_SQRT_N0 * math.sqrt(self.n0)
        self.L = constants.c / self.wp            # [m]
        self.E0 = constants.m_e * constants.c * self.wp / constants.q_e   # [V/m]
        self.B0 = self.E0 / constants.c           # [T]
        self.n0_reason = why
        self.variables = {a: Lin({f"x{i + 1}": self.L}) for i, a in enumerate(self.x)}
        if self.cylindrical:
            self.variables.update(x=self.variables["r"], y=Lin())
        for a in "xyz":
            self.variables.setdefault(a, Lin())
        self.variables["t"] = Lin({"t": 1. / self.wp})

    def _expression(self, text, parameters, scale, what):
        """Translate an expression, dividing its value by scale"""
        expr = Expression(text, parameters)
        if self.cylindrical:
            self._check_axisymmetric(expr, what)
        return expr.translate(self.variables).scaled(1. / scale)

    def _check_axisymmetric(self, expr, what):
        r = np.linspace(0.013, 0.97, 23)[:, None, None] * self.xmax[1]
        z = np.linspace(self.xmin[0], self.xmax[0] + self.travel, 37)[None, :, None]
        angle = np.array([0., 0.7, 1.9, 3.4, 5.1])[None, None, :]
        value = np.broadcast_to(expr(x=r * np.cos(angle), y=r * np.sin(angle), z=z, r=r, t=0.), (23, 37, 5))
        value = np.nan_to_num(value)
        # a sharp edge may flip single points by rounding, so a few are tolerated
        bad = np.abs(value - value[..., :1]).max(axis=-1) > 1e-6 * (np.abs(value).max() + 1e-300)
        if bad.mean() > 0.01:
            raise ConversionError(f"{what} depends on the azimuthal angle, which an r-z grid cannot hold: {expr.text}")

    # -------------------------------------------------------------------------------- time
    def _picmi_dt(self):
        if self.sim.time_step_size is not None:
            return self.sim.time_step_size
        if self.sim.solver.cfl is not None:
            return self.sim.solver.cfl * self.picmi_limit
        raise ConversionError("Neither time_step_size nor the cfl of the solver is given")

    def _number_of_steps(self):
        if self.opt.get("steps"):
            return self.opt["steps"]
        return _steps_taken.get(id(self.sim)) or self.sim.max_steps

    def _set_time(self):
        dt = self._picmi_dt()
        safe = (1 - 1e-5) * self.osiris_limit  # OSIRIS stops if dt exceeds the limit by a rounding error
        if "unstable" in self.limit_reason:
            safe *= 0.999
        self.dt = min(dt, safe)
        self.dt_ratio = 1. if dt / self.dt < 1.0001 else dt / self.dt
        steps = self._number_of_steps()
        if self.opt.get("tmax_fs"):
            tmax = self.opt["tmax_fs"] * 1e-15
        elif steps is not None:
            tmax = steps * dt
        elif self.sim.max_time is not None:
            tmax = self.sim.max_time
        else:
            raise ConversionError("The script sets neither max_steps nor max_time nor calls step(): use --steps")
        self.steps = max(1, round(tmax / self.dt)) if self.dt_ratio == 1. else math.ceil(tmax / self.dt - 1e-6)
        if self.dt_ratio > 1.:
            self.note("CHANGED", f"time step reduced by a factor {1 / self.dt_ratio:.4g}: {self.limit_reason}. The physical "
                                 f"run time and output times are kept ({self.steps} steps)")

    # -------------------------------------------------------------------------- ionization
    def _set_ionization(self):
        interactions = list(self.sim.interactions)
        for s in self.species:
            interactions += [i for i in s["picmi"].interactions if i not in interactions]
        self.ionized = []
        for item in interactions:
            if _kind(item) != "FieldIonization":
                self.note("NOT CONVERTED", f"interaction {type(item).__name__}")
                continue
            if item.model.upper() != "ADK":
                self.note("CHANGED", f"ionization model {item.model}: OSIRIS uses ADK rates")
            shared = sum(_kind(i) == "FieldIonization" and i.product_species is item.product_species for i in interactions) > 1
            targets = [s for s in self.species if s["picmi"] is item.ionized_species]
            products = [s for s in self.species if s["picmi"] is item.product_species]
            if not targets:
                raise ConversionError(f"The ionized species {item.ionized_species.name} is not part of the simulation")
            for s in targets:
                if s["element"] not in OSIRIS_GASES:
                    raise ConversionError(f"OSIRIS has no ionization rates for {s['element'] or s['name']} "
                                          f"(it has {', '.join(OSIRIS_GASES)})")
                wanted = products[0]["name"] if products else (item.product_species.name or "electrons")
                s["ionization"], s["product_picmi"] = True, item.product_species
                separate = shared or len(targets) > 1 or (products and products[0]["dist"] is not None)
                s["product"] = f"{s['name']}_{wanted}" if separate else wanted
                self.ionized.append(s)
                if separate:
                    self.note("CHANGED", f"electrons from the ionization of {s['name']} go to their own species "
                                         f"{s['product']}: each OSIRIS neutral fills a species of its own")
        products = {id(i.product_species) for i in interactions if _kind(i) == "FieldIonization"}
        kept = []
        for s in self.species:
            if s["dist"] is None:
                if id(s["picmi"]) not in products:
                    self.note("NOT CONVERTED", f"species {s['name']} has no initial distribution")
            elif s["q"] == 0. and not s.get("ionization"):
                self.note("NOT CONVERTED", f"species {s['name']} is neutral and is not ionized, so it has no effect")
            else:
                kept.append(s)
        self.species = kept

    # ------------------------------------------------------------------------- diagnostics
    def _set_diagnostics(self):
        self.reports = dict(emf=[], current=[], charge=[], species=set(), raw=set())
        self.n_ave = None
        periods = {"grid": [], "raw": []}
        starts = []
        for d in self.sim.diagnostics:
            kind, label = _kind(d), d.name or type(d).__name__
            if kind in ("FieldDiagnostic", "ElectrostaticFieldDiagnostic"):
                self._field_diagnostic(d, label)
                periods["grid"].append(d.period)
            elif kind == "ParticleDiagnostic":
                wanted = d.species if isinstance(d.species, list) else ([d.species] if d.species is not None else None)
                members = None
                if wanted is not None:
                    members = []
                    for item in wanted:
                        members += item.species_instances_list if _kind(item) == "MultiSpecies" else [item]
                chosen = lambda sp: members is None or any(sp is m for m in members)  # noqa: E731
                self.reports["raw"] |= {s["name"] for s in self.species if chosen(s["picmi"])}
                self.reports["raw"] |= {s["product"] for s in self.ionized if chosen(s["product_picmi"])}
                for s in self.ionized:
                    if members is not None and chosen(s["picmi"]) and not self._can_move(s):
                        self.note("NOT CONVERTED", f"particle diagnostic of {s['name']}: these ions are a fixed density "
                                                   "in OSIRIS, not particles")
                periods["raw"].append(d.period)
            else:
                self.note("NOT CONVERTED", f"diagnostic {label} ({kind})")
                continue
            if getattr(d, "step_max", None) is not None:
                self.note("NOT CONVERTED", f"step_max of diagnostic {label}")
            starts.append(d.step_min or 0)
        self.dump_start = 0
        if starts and max(starts) > 0:
            self.dump_start = round(min(starts) * self.dt_ratio)
            if min(starts) != max(starts):
                self.note("CHANGED", f"step_min: OSIRIS has one start for all diagnostics, step {self.dump_start} is used")
        self.ndump_fac, every = {}, []
        for what, values in periods.items():
            values = sorted({max(1, round(v * self.dt_ratio)) for v in values if v > 0})
            if len(values) > 1:
                self.note("CHANGED", f"{what} diagnostics with periods {values}: OSIRIS has one period, {values[0]} is used")
            self.ndump_fac[what] = values[0] if values else 0
            every += values[:1]
        self.ndump = math.gcd(*every) if every else 0
        for what in self.ndump_fac:
            self.ndump_fac[what] = self.ndump_fac[what] // self.ndump if self.ndump else 0

    def _field_diagnostic(self, d, label):
        data = d.data_list if d.data_list is not None else ["E", "B", "J", "rho"]
        every = "r t z".split() if self.cylindrical else "x y z".split()
        suffix = ""
        if d.number_of_cells is not None and list(d.number_of_cells) != list(self.grid.number_of_cells):
            wanted = self._by_grid(d.number_of_cells)
            ratio = [n / w for n, w in zip(self.nx, wanted)]
            if all(abs(r - round(r)) < 1e-9 and r >= 1 for r in ratio) and self.n_ave in (None, [round(r) for r in ratio]):
                self.n_ave = [round(r) for r in ratio]
                suffix = ", savg"
            else:
                self.note("CHANGED", f"diagnostic {label}: number_of_cells is not a fraction of the grid, full grids are written")
        for side, name in ((d.lower_bound, "lower_bound"), (d.upper_bound, "upper_bound")):
            if side is not None and list(side) != list(getattr(self.grid, name)):
                self.note("NOT CONVERTED", f"{name} of diagnostic {label}: the whole box is written")
        mode = "_cyl_m" if self.quasi3d else ""
        for item in data:
            match = re.fullmatch(r"([EBJ])([xyzrt]?)", item)
            if match:
                for a in [match[2]] if match[2] else every:
                    i, sign = self._component(a)
                    target = "current" if match[1] == "J" else "emf"
                    report = f"{match[1].lower()}{i}{mode}{suffix}"
                    if report not in self.reports[target]:
                        self.reports[target].append(report)
                    if sign < 0:
                        self.note("CHOICE", f"{match[1]}{a} is -{match[1].lower()}{i} of the deck")
            elif item in ("rho", "charge"):
                report = f"charge{mode}{suffix}"
                if report not in self.reports["charge"]:
                    self.reports["charge"].append(report)
            elif item.startswith("rho_"):
                names = [s["name"] for s in self.species if item[4:] in (s["name"], s["picmi"].name)]
                names += [s["product"] for s in self.ionized if item[4:] in (s["product"], s["product_picmi"].name)]
                if names:
                    self.reports["species"] |= set(names)
                else:
                    self.note("NOT CONVERTED", f"{item} of diagnostic {label}")
            elif item in ("divE", "divB"):
                self.reports["emf"].append(f"div_{item[-1].lower()}{suffix}")
            else:
                self.note("NOT CONVERTED", f"{item} of diagnostic {label}")

    def _report_entries(self, reports):
        if not reports or not self.ndump:
            return {}
        entries = {"reports": sorted(reports)}
        if any("savg" not in r for r in reports):
            entries["ndump_fac"] = self.ndump_fac["grid"]
        if any("savg" in r for r in reports):
            entries["ndump_fac_ave"] = self.ndump_fac["grid"]
            entries[f"n_ave(1:{self.ndim})"] = self.n_ave
        return entries

    # ---------------------------------------------------------------- simulation and fields
    def _write_setup(self):
        add, nd = self.deck.add, self.ndim
        add("simulation", {"algorithm": "quasi-3D" if self.quasi3d else None, "n0": self.n0},
            comment="reference density [cm^-3]")
        nodes = self.opt.get("node_number") or self.sim.node_number or [1] * nd
        if len(nodes) != nd:
            raise ConversionError(f"The node configuration needs {nd} numbers, not {list(nodes)}")
        needed = 4 * self.solver_entries.get("n_coef", 0) - 1  # guard cells of the customized solvers
        if self.nx[0] < needed * nodes[0]:
            raise ConversionError(f"The '{self.solver_entries['type']}' solver needs at least {needed} cells per rank along x1, "
                                  f"not {self.nx[0] // nodes[0]}. Use fewer ranks along x1, a smaller n_coef, or --solver yee")
        add("node_conf", {f"node_number(1:{nd})": list(map(int, nodes)), f"if_periodic(1:{nd})": self.periodic,
                          "n_threads": self.option("n_threads")}, comment="node configuration")
        add("grid", {f"nx_p(1:{nd})": self.nx, "coordinates": "cylindrical" if self.cylindrical else "cartesian",
                     "n_cyl_modes": self.modes - 1 if self.quasi3d else None}, comment="spatial grid")
        add("time_step", {"dt": self.dt * self.wp, "ndump": self.ndump,
                          "dump_start": self.dump_start or None}, comment="time step and diagnostics period")
        add("restart", {"ndump_fac": 0, "if_restart": False})
        space = {f"xmin(1:{nd})": self.xmin / self.L, f"xmax(1:{nd})": self.xmax / self.L,
                 f"if_move(1:{nd})": [bool(v) for v in self.window]}
        speed = self.window.max() / constants.c
        if speed > 0 and abs(speed - 1) > 1e-6:
            if speed > 1:
                raise ConversionError(f"The window moves at {speed:.6g} c: OSIRIS windows move at c or slower")
            space["move_u"] = speed / math.sqrt(1 - speed**2)
        if sum(v > 0 for v in self.window) > 1:
            raise ConversionError("The window moves along more than one axis")
        add("space", space, comment="simulation box [c/wp]")
        # OSIRIS runs while t < tmax: half a step less avoids an extra step from rounding errors
        add("time", {"tmin": 0., "tmax": (self.steps - 0.5) * self.dt * self.wp},
            comment=f"duration [1/wp], {self.steps} steps")

    def _write_fields(self):
        fields = {"solver": self.solver}
        smoother = self.sim.solver.field_smoother
        if smoother is not None:
            fields["smooth_type"] = "stand"
        fields.update(self._applied_fields())
        self.deck.add("el_mag_fld", fields, comment="field solver and external fields")
        bounds = OrderedDict()
        for i, types_ in enumerate(self._field_boundaries()):
            if types_:
                bounds[f"type(1:2,{i + 1})"] = types_
        pml = self.grid.pml_cells
        if pml and any("open" in t for t in bounds.values()):
            bounds["vpml_bnd_size"] = int(max(self._by_grid(pml)))
        self.deck.add("emf_bound", bounds, comment="field boundaries")
        if self.solver_entries:
            self.deck.add("emf_solver", self.solver_entries)
        if smoother is not None:
            self.deck.add("smooth", self._smooth(smoother, "field_smoother"), label="field", comment="field smoothing")
        self.deck.add("diag_emf", self._report_entries(self.reports["emf"]), comment="field diagnostics")

    def _applied_fields(self):
        """External fields: sums of constants and expressions, in normalized units"""
        total = {(f, i): Lin() for f in "eb" for i in range(3)}
        for item in self.sim.applied_fields:
            kind = _kind(item)
            if kind not in ("ConstantAppliedField", "AnalyticAppliedField"):
                raise ConversionError(f"{kind} is not converted")
            box = []
            bounds = zip("xyz", item.lower_bound, item.upper_bound)
            for a, lo, hi in bounds:
                if (lo is not None or hi is not None) and (a not in self.variables or self.variables[a].is_const):
                    continue
                for value, symbol in ((lo, ">="), (hi, "<=")):
                    if value is not None and math.isfinite(value):
                        box.append(f"({self.variables[a]}{symbol}{_operand(value)})")
            for f, unit in (("E", self.E0), ("B", self.B0)):
                for a in "xyz":
                    value = getattr(item, f + a if kind == "ConstantAppliedField" else f"{f}{a}_expression")
                    if value in (None, 0.):
                        continue
                    if kind == "ConstantAppliedField":
                        lin = Lin(const=value / unit)
                    else:
                        lin = self._expression(value, item.user_defined_kw, unit, f"The applied field {f}{a}")
                    if self.cylindrical and a != "z":
                        raise ConversionError(f"An applied {f}{a} is not axisymmetric, or not zero on the axis")
                    if box:
                        lin = Lin({f"if({'&&'.join(box)},{lin},0)": 1.})
                    i, sign = self._component(a)
                    total[f.lower(), i - 1] += lin.scaled(sign)
        if all(v.is_const and v.const == 0. for v in total.values()):
            return {}
        out = OrderedDict(ext_fld="dynamic" if any(re.search(r"\bt\b", str(v)) for v in total.values()) else "static")
        for f in "be":
            parts = [total[f, i] for i in range(3)]
            if all(p.is_const for p in parts):
                if any(p.const for p in parts):
                    out[f"ext_{f}0(1:3)"] = [p.const for p in parts]
                continue
            out[f"type_ext_{f}(1:3)"] = ["uniform" if p.is_const else "math func" for p in parts]
            out[f"ext_{f}0(1:3)"] = [p.const if p.is_const else 0. for p in parts]
            for i, p in enumerate(parts):
                if not p.is_const:
                    out[f"ext_{f}_mfunc({i + 1})"] = _checked(str(p))
        return out

    def _smooth(self, smoother, what):
        nd = self.ndim
        pick = lambda v, default: [default] * nd if v is None else self._by_grid(v)  # noqa: E731
        passes = [int(n) for n in pick(smoother.n_pass, 1)]
        compensation = pick(smoother.compensation, False)
        if any(s not in (None, 1) for s in pick(smoother.stride, 1)):
            self.note("NOT CONVERTED", f"{what}: stride (OSIRIS filters adjacent cells)")
        alpha = pick(smoother.alpha, 0.5)
        types_, order, custom = [], [], OrderedDict()
        for i, (n, comp, a) in enumerate(zip(passes, compensation, alpha)):
            if n == 0:
                types_.append("none")
                order.append(0)
            elif abs(a - 0.5) > 1e-12:
                kernels = [((1 - a) / 2, a, (1 - a) / 2)] * n
                if comp:  # one more pass with unit sum that removes the k^2 term
                    a2 = n - a * (n - 1) - a + 1
                    kernels.append(((1 - a2) / 2, a2, (1 - a2) / 2))
                types_.append("custom")
                order.append(len(kernels))
                for j, kernel in enumerate(kernels):
                    custom[f"swfj(1:3,{j + 1},{i + 1})"] = list(kernel)
            else:
                types_.append("compensated" if comp else "binomial")
                order.append(n + 1 if comp else n)  # the last pass is the compensator
        if max(order) > 15:
            raise ConversionError(f"{what}: OSIRIS allows 15 passes including the compensator")
        return {f"type(1:{nd})": types_, f"order(1:{nd})": order, **custom}

    # --------------------------------------------------------------------------- particles
    def _write_particles(self):
        shapes = {"NGP": 1, "linear": 1, "quadratic": 2, "cubic": 3}
        order = []
        for s in self.species or [None]:
            shape = s and s["picmi"].particle_shape
            shape = self.sim.particle_shape if shape is None else shape
            if shape == "NGP":
                self.note("CHANGED", "NGP particles: the lowest order in OSIRIS is linear")
            order.append(shapes.get(shape, shape) or 1)
        order = max(order)
        if order not in (1, 2, 3, 4):
            raise ConversionError(f"Particle shape of order {order}: OSIRIS has orders 1 to 4")
        self.order = order
        if len({s["picmi"].particle_shape for s in self.species}) > 1:
            self.note("CHANGED", "OSIRIS uses one particle shape for all species: the highest order is taken")
        moving, frozen = [s for s in self.ionized if self._can_move(s)], [s for s in self.ionized if not self._can_move(s)]
        plain = [s for s in self.species if not s.get("ionization")]
        entries = {"interpolation": ["linear", "quadratic", "cubic", "quartic"][order - 1],
                   "num_species": len(plain), "num_neutral": len(frozen) or None,
                   "num_neutral_mov_ions": len(moving) or None}
        entries.update(self._report_entries(self.reports["charge"]))
        self.deck.add("particles", entries, comment="particles")
        for s in plain:
            self._write_species(s)
        for s in frozen + moving:
            self._write_neutral(s, s in moving)

    @staticmethod
    def _can_move(s):
        # OSIRIS neutrals with moving ions have a single ionization level
        return s["element"] == "H" and s["q"] == 0

    def _write_species(self, s):
        name, dist, kind = s["name"], s["dist"], _kind(s["dist"])
        ppc = self._particles_per_cell(s)
        entries = {"name": name}
        if s["picmi"].num_par_max:
            entries["num_par_max"] = s["picmi"].num_par_max
        entries["rqm"] = s["m"] / constants.m_e / s["q"]
        push = self._push_type(s)
        if push == "radcool":
            entries["q_real"] = s["q"]
        entries[f"num_par_x(1:{self.ndim})"] = ppc
        if self.quasi3d:
            entries["num_par_theta"] = self._particles_in_angle(s)
        if push == "free":
            entries["free_stream"] = True
        elif push:
            entries["push_type"] = push
        from_file = kind in ("ParticleListDistribution", "FromFileDistribution")
        udist = {} if from_file else self._momentum(s)
        drift = 0. if from_file else udist.get("ufl(1:3)", [0.])[0]
        if from_file:
            entries["init_type"] = "file"
        if s["self_field"]:
            if drift and self.ndim > 1 and not self.quasi3d:
                entries["init_fields"] = True
                causes = ["boundaries are periodic"] * any(self.periodic) + \
                         ["currents are smoothed"] * (self.sim.solver.source_smoother is not None)
                if causes:
                    self.note("CHANGED", f"initial field of {name}: OSIRIS computes it for open space and without smoothing. "
                                         f"Here {' and '.join(causes)}, so a weak transient is radiated at the start")
            else:
                self.note("NOT CONVERTED", f"initialize_self_field of {name}: OSIRIS does this in 2D, 3D and r-z for "
                                           "species that drift along x1")
        self.deck.add("species", entries, label=name, comment=f"species {name}")
        if not from_file:
            self.deck.add("udist", udist, label=name)
        profile = self._particle_file(s) if from_file else self._profile(s, abs(s["q"]))
        self.deck.add("profile", profile, label=name)
        self._write_species_tail(name, s)

    def _write_species_tail(self, name, s, reported_as=None):
        self.deck.add("spe_bound", self._particle_boundaries(s), label=name)
        diag = {}
        if self.ndump and name in self.reports["species"]:
            diag.update(ndump_fac=self.ndump_fac["grid"], reports=["charge_cyl_m" if self.quasi3d else "charge"])
        if self.ndump and (reported_as or name) in self.reports["raw"]:
            diag.update(ndump_fac_raw=self.ndump_fac["raw"])
        self.deck.add("diag_species", diag, label=name)

    def _write_neutral(self, s, moving):
        name, level = s["name"], int(round(s["q"]))
        top = OSIRIS_GAS_LEVELS[s["element"]]
        if level >= top:
            raise ConversionError(f"{name} is already fully ionized")
        ppc = self._particles_per_cell(s)
        if np.prod(ppc) < top:
            self.note("CHANGED", f"{name}: {np.prod(ppc)} particles per cell cannot resolve {top} ionization levels, since "
                                 "each OSIRIS particle carries (levels / particles per cell) electrons per atom. "
                                 "Raise num_par_x or lower multi_max")
        if level:
            self.note("CHANGED", f"{name} starts at charge state {level}: OSIRIS starts from neutral atoms, so "
                                 f"multi_min = {level} discards the first {level} electrons of each atom")
        if not moving:
            self.note("CHANGED", f"{name} ions do not move: OSIRIS allows moving ions only for a single ionization level")
        self.deck.add("neutral_mov_ions" if moving else "neutral",
                      {"name": name, "neutral_gas": s["element"], "multi_min": level or None}, label=name,
                      comment=f"field ionization of {name}")
        self.deck.add("profile", self._profile(s, 1.), label=name)
        wanted = self.ndump and name in self.reports["species"]
        self.deck.add("diag_neutral", {"ndump_fac": self.ndump_fac["grid"], "reports": ["ion_charge"]} if wanted else {},
                      label=name)
        self.deck.add("species", {"name": s["product"], "rqm": -1., f"num_par_x(1:{self.ndim})": ppc,
                                  "num_par_theta": self._particles_in_angle(s) if self.quasi3d else None},
                      label=s["product"], comment=f"electrons from {name}")
        self._write_species_tail(s["product"], s)
        if moving:
            ions = name + "_ions"
            self.deck.add("species", {"name": ions, "rqm": s["m"] / constants.m_e, f"num_par_x(1:{self.ndim})": ppc},
                          label=ions, comment=f"ions from {name}")
            self._write_species_tail(ions, s, reported_as=name)

    def _push_type(self, s):
        sp = s["picmi"]
        if sp.push_type:
            return sp.push_type
        method = sp.method
        if method is None:
            return None
        if method.startswith("other:"):
            return method[len("other:"):]
        table = {"Boris": None,  # the default, also in its SIMD version
                 "Vay": "vay", "Higuera-Cary": "cary", "Li": "exact", "free-streaming": "free", "LLRK4": "radcool"}
        return table[method]

    def _particles_per_cell(self, s):
        sp, layout, nd = s["picmi"], s["layout"], self.ndim
        if sp.num_par_x:
            if len(sp.num_par_x) != nd:
                raise ConversionError(f"osiris_num_par_x of {s['name']} needs {nd} values")
            return list(sp.num_par_x)
        kind = _kind(layout)
        if _kind(s["dist"]) in ("ParticleListDistribution", "FromFileDistribution"):
            return [1] * nd  # the particles come from the file
        if layout is None:
            raise ConversionError(f"Species {s['name']} has no layout, so the particles per cell are unknown")
        if kind == "GriddedLayout":
            n = list(layout.n_macroparticles_per_cell)
            if self.cylindrical and len(n) == 3:  # r, theta, z
                if not self.quasi3d and n[1] > 1:
                    self.note("CHANGED", f"{s['name']}: the {n[1]} particles along theta are dropped in axisymmetric geometry")
                return [n[2], n[0]]
            if len(n) not in (nd, 3):
                raise ConversionError(f"The layout of {s['name']} needs {nd} numbers per cell, not {n}")
            return [int(v) for v in self._by_grid(n)]
        if layout.n_macroparticles_per_cell is not None:
            wanted = layout.n_macroparticles_per_cell
            why = f"{wanted} random particles per cell"
        else:
            cells = self._occupied_cells(s["dist"])
            wanted = layout.n_macroparticles / cells
            why = f"{layout.n_macroparticles} random particles in {cells:.4g} cells"
        ppc = _factorize(wanted, nd)
        self.note("CHANGED", f"{s['name']}: {why} become {' x '.join(map(str, ppc))} per cell on a regular lattice "
                             "with variable weights, as OSIRIS loads them")
        return ppc

    def _particles_in_angle(self, s):
        layout = s["layout"]
        n = getattr(layout, "n_macroparticles_per_cell", None)
        if isinstance(n, list) and len(n) == 3:
            return int(n[1])
        return 4 * self.modes

    def _occupied_cells(self, dist):
        """Number of cells that a distribution fills inside the box"""
        if _kind(dist) == "GaussianBunchDistribution":
            half = 4 * np.array(self._position(dist.rms_bunch_size))
            center = np.array(self._position(dist.centroid_position))
            lo, hi = center - half, center + half
        else:
            full = lambda b, d: [d[i] if v is None else v for i, v in enumerate(self._position(b))]  # noqa: E731
            lo, hi = np.array(full(dist.lower_bound, self.xmin)), np.array(full(dist.upper_bound, self.xmax))
        lo, hi = np.maximum(lo, self.xmin), np.minimum(hi, self.xmax)
        return max(1., float(np.prod(np.maximum(hi - lo, 0.) / self.dx)))

    # --- momenta
    def _momentum(self, s):
        dist, c, kind = s["dist"], constants.c, _kind(s["dist"])
        uth = np.abs(self._vector(dist.rms_velocity)) / c
        ufl = np.array(self._vector(self._directed(dist))) / c
        if self.cylindrical and not self.quasi3d:
            if ufl[1] or ufl[2]:
                raise ConversionError(f"{s['name']}: a drift along x or y is not axisymmetric")
        if self.cylindrical and abs(uth[1] - uth[2]) > 1e-9 * max(uth[1], uth[2]):
            self.note("CHANGED", f"{s['name']}: rms_velocity along x is used for p_r, along y for p_theta")
        out = OrderedDict()
        spatial = {"ufl": [None] * 3, "uth": [None] * 3}
        if kind == "GaussianBunchDistribution" and any(dist.velocity_divergence):
            for a, rate, center in zip("xyz", dist.velocity_divergence, dist.centroid_position):
                if not rate or self.variables[a].is_const:
                    continue
                if self.cylindrical and a == "y":
                    continue
                i, sign = self._component(a)
                spread = (self.variables[a] + Lin(const=-center)).scaled(rate / c * sign)
                spatial["ufl"][i - 1] = spread + Lin(const=ufl[i - 1])
        for name, key in (("momentum_expressions", "ufl"), ("momentum_spread_expressions", "uth")):
            for a, text in zip("xyz", getattr(dist, name, None) or []):
                if text is None:
                    continue
                if self.cylindrical and a != "z":
                    raise ConversionError(f"{s['name']}: {name} along {a} is not converted in r-z geometry")
                i, sign = self._component(a)
                spatial[key][i - 1] = self._expression(text, dist.user_defined_kw, c * (sign if key == "ufl" else 1.),
                                                       f"{name} of {s['name']}")
        # ufl(1) also sets the Lorentz factor of the self-field solver, so it is always written
        for key, values in (("uth", uth), ("ufl", ufl)):
            if np.any(values):
                out[f"{key}(1:3)"] = [float(v) for v in values]
            if any(v is not None for v in spatial[key]):
                out[f"use_spatial_{key}"] = True
                for i, lin in enumerate(spatial[key]):
                    out[f"spatial_{key}({i + 1})"] = _checked(str(Lin(const=values[i]) if lin is None else lin))
        has_uth = np.any(uth) or "use_spatial_uth" in out
        has_ufl = np.any(ufl) or "use_spatial_ufl" in out
        if has_uth and has_ufl:
            # PICMI adds a Gaussian to the mean of gamma*v; by default OSIRIS boosts it instead
            out["use_classical_uadd"] = True
        return out

    # --- density
    def _profile(self, s, charge):
        """The profile section: OSIRIS densities are charge densities in units of e n0"""
        dist, kind, nd = s["dist"], _kind(s["dist"]), self.ndim
        unit = s["scale"] * charge / (self.n0 * 1e6)
        if kind == "GaussianBunchDistribution":
            size, center = np.array(dist.rms_bunch_size, dtype=float), np.array(dist.centroid_position, dtype=float)
            if (size <= 0).any():
                raise ConversionError(f"{s['name']}: the bunch has zero size along an axis")
            if self.cylindrical and (abs(size[0] - size[1]) > 1e-6 * size[0] or center[0] or center[1]):
                raise ConversionError(f"{s['name']}: an r-z grid needs a round bunch on the axis")
            density = dist.n_physical_particles / ((2 * math.pi)**1.5 * size.prod())
            if nd < 3 and not self.cylindrical:
                self.note("CHOICE", f"{s['name']}: the {nd}D bunch has the peak density of the 3D bunch, not its charge")
            return {f"profile_type(1:{nd})": ["gaussian"] * nd, "density": density * unit,
                    f"gauss_center(1:{nd})": [v / self.L for v in self._position(center)],
                    f"gauss_sigma(1:{nd})": [v / self.L for v in self._position(size)],
                    f"gauss_n_sigma(1:{nd})": [4] * nd}
        lower, upper = list(dist.lower_bound), list(dist.upper_bound)
        if self.cylindrical:
            lower, upper = self._radial_bounds(s, lower, upper)
        bounds = [(None if lo is None or not math.isfinite(lo) else lo / self.L,
                   None if hi is None or not math.isfinite(hi) else hi / self.L)
                  for lo, hi in zip(self._position(lower), self._position(upper))]
        if not self.cylindrical:
            for a, lo, hi in zip("xyz", lower, upper):
                if a not in self.x and ((lo is not None and lo > 0) or (hi is not None and hi < 0)):
                    raise ConversionError(f"{s['name']} does not cross the plane of the {nd}D grid ({a} = 0)")
        if kind == "FoilDistribution":
            return self._foil(dist, unit, bounds)
        if kind == "UniformDistribution":
            return self._box_profile(dist.density * unit, bounds)
        lin = self._expression(dist.density_expression, dist.user_defined_kw, 1. / unit, f"The density of {s['name']}")
        if lin.is_const:
            return self._box_profile(lin.const, bounds)
        return self._function_profile(lin, bounds)

    def _radial_bounds(self, s, lower, upper):
        """Transverse x, y bounds as a radial bound"""
        outer = [abs(v) for v in lower[:2] + upper[:2] if v is not None and math.isfinite(v)]
        if outer:
            radius = min(outer)
            if max(outer) - radius > 1e-9 * radius or any(v is not None and v > 0 for v in lower[:2]):
                self.note("CHANGED", f"{s['name']}: the bounds in x and y become r < {radius:.4g} m")
            elif radius < self.xmax[1] * (1 - 1e-9):
                self.note("CHANGED", f"{s['name']}: the square bounds in x and y become the cylinder r < {radius:.4g} m")
            return [None, None, lower[2]], [radius, None, upper[2]]
        return [None, None, lower[2]], [None, None, upper[2]]

    def _box_profile(self, density, bounds):
        nd = self.ndim
        if all(b == (None, None) for b in bounds):
            return {"profile_type(1)": "uniform", "density": density}
        out = OrderedDict({f"profile_type(1:{nd})": ["uniform" if b == (None, None) else "piecewise-linear" for b in bounds],
                           "density": density, "num_x": 4})
        for i, (lo, hi) in enumerate(bounds):
            if (lo, hi) == (None, None):
                continue
            # steps that are narrow compared to a cell, but resolved by single precision
            far = 10 * (abs(self.xmin[i]) + abs(self.xmax[i]) + self.travel) / self.L + abs(lo or 0.) + abs(hi or 0.)
            step = lambda v: max(1e-3 * self.dx[i] / self.L, 2e-6 * abs(v))  # noqa: E731
            lo_fx, hi_fx = (1. if lo is None else 0.), (1. if hi is None else 0.)
            lo, hi = (-far if lo is None else lo), (far if hi is None else hi)
            out[f"x(1:4,{i + 1})"] = [lo - step(lo), lo, hi, hi + step(hi)]
            out[f"fx(1:4,{i + 1})"] = [lo_fx, 1., 1., hi_fx]
        return out

    def _function_profile(self, lin, bounds):
        box = []
        for i, (lo, hi) in enumerate(bounds):
            if lo is not None and lo > self.xmin[i] / self.L:
                box.append(f"(x{i + 1}>={_operand(lo)})")
            reach = (self.xmax[i] + (self.travel if self.window[i] else 0.)) / self.L
            if hi is not None and hi < reach * (1 + 1e-9):
                box.append(f"(x{i + 1}<={_operand(hi)})")
        text = f"if({'&&'.join(box)},{lin},0)" if box else str(lin)
        return {"profile_type(1)": "math func", "density": 1., "math_func_expr": _checked(text)}

    def _foil(self, dist, unit, bounds):
        L, n = self.L, dist.density * unit
        front, back = dist.front / L, (dist.front + dist.thickness) / L
        pre, post = dist.exponential_pre_plasma_length, dist.exponential_post_plasma_length
        if not pre and not post:
            lo, hi = bounds[0]
            bounds[0] = (front if lo is None else max(lo, front), back if hi is None else min(hi, back))
            return self._box_profile(n, bounds)
        text = f"if((x1>={_operand(front)})&&(x1<={_operand(back)}),{_number(n)},0)"
        if post:
            edge = "" if dist.exponential_post_plasma_cutoff is None else \
                f"&&(x1<{_operand(back + dist.exponential_post_plasma_cutoff / L)})"
            text = f"if((x1>{_operand(back)}){edge},{_number(n)}*exp({_number(-L / post)}*(x1-({_number(back)}))),{text})"
        if pre:
            edge = "" if dist.exponential_pre_plasma_cutoff is None else \
                f"&&(x1>{_operand(front - dist.exponential_pre_plasma_cutoff / L)})"
            text = f"if((x1<{_operand(front)}){edge},{_number(n)}*exp({_number(L / pre)}*(x1-({_number(front)}))),{text})"
        return self._function_profile(Lin({text: 1.}), bounds)

    # --- particles from lists and files
    def _particle_file(self, s):
        dist, name = s["dist"], s["name"]
        if _kind(dist) == "FromFileDistribution":
            x, u, w = _read_openpmd(dist.file_path, s["m"])
        else:
            x = np.array([dist.x, dist.y, dist.z], dtype=float)
            u = np.array([dist.ux, dist.uy, dist.uz], dtype=float)
            w = np.broadcast_to(np.asarray(dist.weight, dtype=float), x.shape[1:]).copy()
        w = w * s["scale"]
        n0 = self.n0 * 1e6
        if self.cylindrical:
            if self.quasi3d:
                raise ConversionError(f"{name}: particle lists are not converted for quasi-3D runs")
            r = np.hypot(x[0], x[1])
            angle = np.arctan2(x[1], x[0])
            position = np.array([x[2], r])
            momentum = np.array([u[2], u[0] * np.cos(angle) + u[1] * np.sin(angle),
                                 u[1] * np.cos(angle) - u[0] * np.sin(angle)])
            # ring charges: q = (n / n0) (r wp / c)
            charge = w / (2 * math.pi * n0 * self.dx[0] * self.dx[1] * self.L)
        else:
            position = np.array([x["xyz".index(a)] for a in self.x])
            momentum = np.array([sign * u["xyz".index(a)] for a, sign in self.p])
            charge = w / (n0 * np.prod(self.dx))
            if self.ndim < 3:
                self.note("CHOICE", f"{name}: weights are taken as particles per {['square metre', 'metre'][self.ndim - 1]}")
        inside = np.all((position >= self.xmin[:, None]) & (position < self.xmax[:, None]), axis=0)
        if not inside.all():
            self.note("CHANGED", f"{name}: {np.count_nonzero(~inside)} of {inside.size} particles outside the box are dropped")
        position, momentum = position[:, inside] / self.L, momentum[:, inside] / constants.c
        charge = charge[inside] * s["q"]
        file_name = f"{os.path.basename(self.file_name)}-{name}.h5"

        def writer(path):
            import h5py
            with h5py.File(path, "w") as f:
                for i, values in enumerate(position):
                    f[f"x{i + 1}"] = values
                for i, values in enumerate(momentum):
                    f[f"p{i + 1}"] = values
                f["q"] = charge
        self.deck.files.append((file_name, writer))
        return {"file_name": file_name}

    # --- particle boundaries
    def _particle_boundaries(self, s):
        table = {"open": "open", "absorbing": "open", "absorbing_silver_mueller": "open", "reflect": "reflecting",
                 "reflecting": "reflecting", "reflective": "reflecting", "neumann": "reflecting", "pmc": "reflecting",
                 "thermal": "thermal"}
        out = OrderedDict()
        for i, pair in enumerate(self.particle_bc):
            if self.periodic[i] or self.window[i]:
                continue
            types_ = []
            for side, bc in enumerate(pair):
                if self.cylindrical and i == 1 and side == 0:
                    types_.append("axial")
                elif bc in ("dirichlet", "pec"):
                    types_.append("open")
                    self.note("CHOICE", "particles are absorbed at conducting walls (no particle boundary was given)")
                elif bc in table:
                    types_.append(table[bc])
                else:
                    raise ConversionError(f"Particle boundary condition '{bc}' along {self.x[i]} is not known to OSIRIS")
            out[f"type(1:2,{i + 1})"] = types_
            if "thermal" in types_:
                spread = getattr(s["dist"], "rms_velocity", None)
                uth = np.abs(self._vector(spread)) / constants.c if spread else np.zeros(3)
                if uth[i] <= 0:
                    raise ConversionError(f"{s['name']}: thermal boundaries need a non-zero rms_velocity")
                for side in (1, 2):
                    if types_[side - 1] == "thermal":
                        out[f"uth_bnd(1:3,{side},{i + 1})"] = [float(v) for v in uth]
        return out

    # ------------------------------------------------------------------------------ lasers
    def _write_lasers(self):
        for laser, injection in zip(self.sim.lasers, self.sim.laser_injection_methods):
            if _kind(laser) != "GaussianLaser":
                raise ConversionError(f"{_kind(laser)} is not converted: OSIRIS pulses are built from named profiles")
            self._write_gaussian_laser(laser, injection)

    def _write_gaussian_laser(self, laser, injection):
        label = laser.name or "laser"
        axis, sign = _axis_of(laser.propagation_direction, f"The direction of {label}")
        axis = "z" if self.cylindrical and axis == "z" else axis
        if axis not in self.x:
            raise ConversionError(f"{label} propagates along {axis}, which is not an axis of the {self.ndim}D grid")
        if self.cylindrical and not self.quasi3d:
            raise ConversionError(f"{label}: a linearly polarized laser needs azimuthal mode 1 (n_azimuthal_modes >= 2)")
        d = self.x.index(axis)  # 0-based direction
        if laser.fill_in is False:
            self.note("NOT CONVERTED", f"fill_in = False of {label}")
        for name in ("zeta", "beta"):
            if getattr(laser, name):
                self.note("NOT CONVERTED", f"{name} of {label}: OSIRIS has no spatial chirp or angular dispersion")

        # transverse axes of the pulse, in the order that OSIRIS uses for this direction
        order = [(d + k) % 3 for k in range(3)]
        if self.ndim == 2 and d == 1:
            order = [1, 0, 2]
        e = np.asarray(laser.polarization_direction, dtype=float)
        e = np.array(self._vector(e / np.linalg.norm(e)))
        if abs(e[order[0]]) > 1e-9:
            raise ConversionError(f"The polarization of {label} is not perpendicular to its direction")
        in_plane = -1. if self.ndim == 2 and d == 1 else 1.  # OSIRIS mirrors x1 when it transposes in 2D
        angle = math.degrees(math.atan2(e[order[2]], in_plane * e[order[1]]))
        if d > 0:
            self.note("CHOICE", f"{label} uses direction = {d + 1}: in the open-source OSIRIS (commit a858fe1) such pulses "
                                "get wrong fields, because transpose_vdf does not update the buffer pointer. "
                                "osiris-transpose-buffer.patch fixes that")

        k0 = 2 * math.pi * self.L / laser.wavelength
        rayleigh = k0 * (laser.waist / self.L)**2 / 2
        tau = laser.duration * self.wp                   # field ~ exp(-t^2 / tau^2)
        centroid = np.array([v / self.L for v in self._position(laser.centroid_position)])
        focus = np.array([v / self.L for v in self._position(laser.focal_position)])
        phase = -(laser.phi0 or 0.)
        a0, chirp = laser.a0, None
        if laser.phi2:
            b = 2 * laser.phi2 / laser.duration**2
            a0 *= (1 + b**2)**-0.25
            stretched = tau * math.sqrt(1 + b**2)
            chirp = -b / stretched**2
            phase += 0.5 * math.atan(b)
            tau = stretched
            self.note("CHOICE", f"phi2 of {label}: positive values put the red part in front, and a0 is that of the "
                                "pulse before stretching (the FBPIC convention)")

        lo, hi = self.xmin[d] / self.L, self.xmax[d] / self.L
        ahead = (hi - centroid[d]) if sign > 0 else (centroid[d] - lo)
        behind = (centroid[d] - lo) if sign > 0 else (hi - centroid[d])
        launch = laser.launch or self.opt.get("launch")
        wall_open = not self.periodic[d] and not self.window[d] and \
            (self._field_boundaries()[d] or [""])[0 if sign > 0 else 1] in ("open", "lindman")
        inside = min(ahead, behind) >= 2.5 * tau
        if launch is None:
            launch = "box" if inside or not (wall_open and d == 0) else "wall"
        if launch not in ("box", "wall"):
            raise ConversionError(f"osiris_launch is 'box' or 'wall', not '{launch}'")

        common = OrderedDict(a0=a0, omega0=k0, pol=angle,
                             propagation="forward" if sign > 0 else "backward", direction=d + 1)
        transverse = OrderedDict()
        if self.ndim == 1:
            transverse["per_type"] = "plane"
            self.note("CHOICE", f"{label} is a plane wave in 1D, with the a0 that it has at focus")
        else:
            others = [k for k in order[1:] if k < self.ndim]
            off = [abs(centroid[k] - focus[k]) for k in others]
            if max(off) > 1e-6 * laser.waist / self.L:
                raise ConversionError(f"The centroid and the focus of {label} are not on one line along {axis}")
            n = len(others)
            center = [focus[k] for k in others]
            transverse["per_type"] = "gaussian"
            transverse["per_center(1:%d)" % n if n > 1 else "per_center(1)"] = center
            transverse["per_w0(1)"] = laser.waist / self.L
            transverse["per_focus(1)"] = focus[d]
            if self.ndim == 2 and not self.cylindrical:
                self.note("CHOICE", f"{label} is a 2D Gaussian beam: a0 is the value at focus, and away from it the "
                                    "field falls as sqrt(w0/w), not w0/w")

        half = 4 * tau                                   # the envelope is cut where it is 1e-7
        if launch == "box":
            if not inside:
                if centroid[d] < lo or centroid[d] > hi:
                    raise ConversionError(
                        f"{label} is centred at {axis} = {centroid[d] * self.L:.4g} m, outside the box, and cannot enter it "
                        "(OSIRIS launches from walls only in a static box with open boundaries). Shift the pulse or the box")
                cut = math.exp(-(min(ahead, behind) / tau)**2)
                self.note("CHANGED", f"{label} does not fit into the box at t = 0: it is cut where the field is still "
                                     f"{cut:.2g} of the peak")
            entries = common
            phase += self._gouy_correction(sign * (centroid[d] - focus[d]), rayleigh)
            entries["phase"] = math.degrees(sign * phase)  # OSIRIS takes it along +x for both directions
            entries["lon_type"] = "gaussian"
            entries["lon_duration"] = math.sqrt(2) * tau  # OSIRIS: exp(-2 (x/duration)^2)
            entries["lon_x0"] = centroid[d]
            entries["lon_range"] = 2 * half
            if chirp:
                entries["chirp_order"], entries["chirp_coefs(1)"] = 1, chirp
            entries.update(transverse)
            self.deck.add("zpulse", entries, label=label, comment=f"{label}, in the box at t = 0")
            if _kind(injection) == "LaserAntenna":
                self.note("CHOICE", f"{label} is initialized in the box at t = 0 instead of being emitted by the antenna: "
                                    "its centroid lies inside the box. The field in vacuum is the same")
                self._check_overlap(label, centroid, tau, d)
        else:
            if d != 0 or not wall_open:
                raise ConversionError(f"{label}: a wall launch needs a static, open boundary along x1")
            shift = 0.5 * self.dx[0] / self.L if self.order in (2, 4) else 0.  # OSIRIS grids for even orders
            # the wave starts at the first magnetic field node, half a cell inside the wall
            source = (lo if sign > 0 else hi) + shift + sign * 0.5 * self.dx[0] / self.L
            distance = sign * (source - centroid[0])
            start = distance - half
            wall = (lo if sign > 0 else -hi) + shift  # the coordinate that enters the phase in OSIRIS
            cep = laser.phi0 or 0.
            total = (cep - k0 * half) if self.ndim == 1 else \
                (k0 * (2 * half - wall) - cep + self._gouy_correction(sign * (source - focus[0]), rayleigh))
            if laser.phi2:
                raise ConversionError(f"{label}: a chirped pulse cannot be launched from a wall")
            if distance < 0 or start < -half:
                cut = math.exp(-(min(distance, 0.) / tau)**2)
                self.note("CHANGED", f"{label}: the part of the pulse that is already in the box at t = 0 is lost")
            elif start < 0 and math.exp(-(distance / tau)**2) > 0.01:
                self.note("CHANGED", f"{label}: the front of the pulse has already entered the box at t = 0 and is lost")
            entries = common
            entries["phase"] = math.degrees(math.remainder(total, 2 * math.pi))
            entries["tenv_type"] = "gaussian"
            entries["tenv_duration"] = math.sqrt(2) * tau
            entries["tenv_range"] = 2 * half
            entries["launch_time"] = start
            entries.update(transverse)
            self.deck.add("zpulse_wall", entries, label=label, comment=f"{label}, launched from the x1 wall")
            self.note("CHOICE", f"{label} is launched from the {'lower' if sign > 0 else 'upper'} x1 boundary, not from the "
                                "position of the antenna. The pulse inside the box is the same")

    def _gouy_correction(self, distance, rayleigh):
        """OSIRIS gives 2D pulses the Gouy phase of 3D ones, which is twice as large: without this
        the carrier-envelope phase at the focus would be off"""
        return 0.5 * math.atan2(distance, rayleigh) if self.ndim == 2 and not self.cylindrical else 0.

    def _check_overlap(self, label, centroid, tau, d):
        """An antenna would not have put the laser on top of plasma"""
        if self.cylindrical:
            return
        points = {a: np.array([centroid[i] * self.L]) for i, a in enumerate(self.x)}
        points[self.x[d]] = centroid[d] * self.L + np.linspace(-1.5, 1.5, 31) * tau * self.L
        xyz = [points.get(a, np.zeros(1)) for a in "xyz"]
        for s in self.species:
            if _kind(s["dist"]) in ("ParticleListDistribution", "FromFileDistribution", "GaussianBunchDistribution"):
                continue
            n = float(np.max(self._density(s["dist"], *xyz))) * s["scale"]
            if n > 0.01 * self.n0 * 1e6:
                self.note("CHANGED", f"{label} overlaps {s['name']} (up to {n * 1e-6:.3g} cm^-3) at t = 0, so that plasma "
                                     "is hit by the pulse at once instead of by its rising edge")

    # ----------------------------------------------------------------------------- current
    def _write_current(self):
        smoother = self.sim.solver.source_smoother
        if smoother is not None:
            self.deck.add("smooth", self._smooth(smoother, "source_smoother"), label="current", comment="current smoothing")
        self.deck.add("diag_current", self._report_entries(self.reports["current"]), comment="current diagnostics")

    # ------------------------------------------------------------------------------ header
    def _write_header(self):
        names = ["x1", "x2", "x3"]
        axes = ", ".join(f"{names[i]} = {a}" for i, a in enumerate(self.x))
        binary = f"osiris-{self.ndim}D"
        cells = " x ".join(map(str, self.nx))
        spacing = ", ".join(f"{v / self.L:.4g}" for v in self.dx)
        head = [
            f"OSIRIS input deck written by picmi2osiris {__version__} (PICMI standard {picmistandard.__version__})", "",
            f"Binary: {binary}{' (cylindrical r-z)' if self.cylindrical else ''}    Axes: {axes}",
            f"n0 = {self.n0:.6g} cm^-3 ({self.n0_reason}), wp = {self.wp:.6g} rad/s",
            f"length c/wp = {self.L:.6g} m, time 1/wp = {1 / self.wp:.6g} s",
            f"field: 1 = {self.E0:.6g} V/m = {self.B0:.6g} T",
            f"Cells: {cells}, dx = {spacing} c/wp, dt = {self.dt * self.wp:.6g} /wp, {self.steps} steps "
            f"({self.steps * self.dt:.4g} s)"]
        for laser in self.sim.lasers:
            if hasattr(laser, "wavelength"):
                head.append(f"{laser.name or 'laser'}: w0/wp = {2 * math.pi * self.L / laser.wavelength:.5g}, "
                            f"{laser.wavelength / self.dx[0]:.3g} cells per wavelength along x1")
        self.deck.header = head


def _factorize(wanted, ndim):
    """Particles per cell along each axis whose product is close to the wanted number"""
    wanted = max(1., wanted)
    if ndim == 1:
        return [max(1, round(wanted))]
    best = None
    top = int(min(64, wanted)) + 1
    for a in range(1, top + 1):
        rest = range(1, a + 1)
        for other in ([(b,) for b in rest] if ndim == 2 else [(b, c) for b in rest for c in range(1, b + 1)]):
            n = (a, *other)
            score = 4 * abs(np.prod(n) / wanted - 1) + 0.5 * math.log(n[0] / n[-1])
            if best is None or score < best[0] - 1e-12:
                best = (score, n)
    return list(best[1])


def _read_openpmd(path, mass):
    """Positions [m], proper velocities [m/s] and weights of the first species of an openPMD file"""
    import h5py
    with h5py.File(path, "r") as f:
        iteration = f["data"][sorted(f["data"], key=int)[-1]]
        species = iteration[f.attrs.get("particlesPath", b"particles/").decode().strip("/")
                            if isinstance(f.attrs.get("particlesPath", b""), bytes)
                            else f.attrs["particlesPath"].strip("/")]
        data = species[sorted(species)[0]]

        def record(name, default=None):
            if name not in data:
                return default
            item = data[name]
            if isinstance(item, h5py.Dataset):
                return item[()] * item.attrs.get("unitSI", 1.)
            return np.full(item.attrs["shape"], item.attrs["value"]) * item.attrs.get("unitSI", 1.)
        x = np.array([record(f"position/{a}") + record(f"positionOffset/{a}", 0.) for a in "xyz"])
        u = np.array([record(f"momentum/{a}") for a in "xyz"]) / mass
        return x, u, np.asarray(record("weighting"), dtype=float)


# =========================================================================================
# Reading scripts that were written for other codes
# =========================================================================================


def _provide_modules(source):
    """Make 'from <code> import picmi' find this module, whatever the code is"""
    wanted, tree = {}, ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            names = [alias.name for alias in node.names]
            if "picmi" in names or node.module.split(".")[-1] == "picmi":
                wanted.setdefault(node.module.split(".")[0], set()).update(names)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.endswith(".picmi"):
                    wanted.setdefault(alias.name.split(".")[0], set())
    for root in wanted:
        if root in ("picmi2osiris", __name__, "picmistandard"):
            continue
        _session.source_code = _session.source_code or root
        fake = types.ModuleType(root)
        fake.__path__ = []
        fake.picmi = picmi
        fake.__getattr__ = picmi.__getattr__
        sys.modules[root] = fake
        sys.modules[f"{root}.picmi"] = picmi
        for node in ast.walk(tree):  # helpers such as pywarpx.callbacks
            names = [node.module] if isinstance(node, ast.ImportFrom) and node.level == 0 else \
                [alias.name for alias in node.names] if isinstance(node, ast.Import) else []
            for name in names:
                if name.startswith(root + ".") and name != f"{root}.picmi":
                    helper = types.ModuleType(name)
                    helper.__getattr__ = picmi.__getattr__
                    sys.modules[name] = helper
    if any(isinstance(n, ast.Import) and any(a.name == "picmi" for a in n.names) for n in ast.walk(tree)):
        sys.modules["picmi"] = picmi


def load_script(path, arguments=()):
    """Run a PICMI script and return the simulations that it defines"""
    _session.__init__()
    _session.deferred_output = True
    _steps_taken.clear()
    _requested.clear()
    sys.modules.setdefault("picmi2osiris", sys.modules[__name__])
    with open(path) as f:
        _provide_modules(f.read())
    argv, sys.argv = sys.argv, [path, *arguments]
    folder = os.path.dirname(os.path.abspath(path))
    sys.path.insert(0, folder)
    failure = None
    try:
        runpy.run_path(path, run_name="__main__")
    except SystemExit:
        pass
    except Exception as err:
        failure = err
    finally:
        sys.argv = argv
        sys.path.remove(folder)
        _session.deferred_output = False
    started = [s for s in _session.simulations if id(s) in _steps_taken or id(s) in _requested]
    if failure is not None:
        if not started:
            raise failure
        # typically the analysis of results that do not exist, since nothing was run
        print(f"picmi2osiris: the script stopped after the simulation was set up ({type(failure).__name__}: {failure})",
              file=sys.stderr)
    return started or _session.simulations


def convert_script(path, output="os-stdin", arguments=(), **options):
    """Convert a PICMI script; returns the decks that were written, by file name"""
    sims = load_script(path, arguments)
    if not sims:
        raise ConversionError("The script does not create a picmi.Simulation")
    decks = OrderedDict()
    for i, sim in enumerate(sims):
        name = output if i == 0 else f"{output}-{i + 1}"
        decks[name] = Converter(sim, file_name=name, **options).convert()
    for name, deck in decks.items():
        deck.write(name)
    return decks


def _parse_set(items):
    extra = OrderedDict()
    for item in items or []:
        match = re.fullmatch(r"(\w+(?:\[[^\]]+\])?)\.([^=]+)=(.*)", item)
        if not match:
            raise ConversionError(f"--set needs section.key=value or section[name].key=value, not '{item}'")
        text = match[3].strip()
        try:
            value = {".true.": True, ".false.": False}[text.lower()] if text.lower() in (".true.", ".false.") \
                else ast.literal_eval(text)
        except (ValueError, SyntaxError):
            value = text
        extra.setdefault(match[1], OrderedDict())[match[2].strip()] = value
    return extra


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="picmi2osiris.py", description="Convert a PICMI input script into an OSIRIS input deck.")
    parser.add_argument("script", help="PICMI script, written for any code")
    parser.add_argument("arguments", nargs="*", help="arguments passed on to the script (after --)")
    parser.add_argument("-o", "--output", default="os-stdin", help="deck to write (default: os-stdin)")
    integers = lambda text: [int(v) for v in text.split(",")]  # noqa: E731
    parser.add_argument("--nodes", type=integers, dest="node_number", metavar="N1,N2,N3", help="MPI ranks along x1, x2, x3")
    parser.add_argument("--threads", type=int, dest="n_threads", help="OpenMP threads per rank")
    parser.add_argument("--n0-cm3", type=float, help="reference density [cm^-3] (default: peak plasma density)")
    parser.add_argument("--x1", dest="x1_axis", choices=list("xyz"), help="PICMI axis that becomes x1 (default: laser direction)")
    parser.add_argument("--axes", dest="grid_axes", choices=["x", "z", "xy", "xz"], help="axes of a 1D or 2D grid")
    parser.add_argument("--solver", help="OSIRIS field solver, e.g. yee, instead of the automatic choice")
    parser.add_argument("--launch", choices=["box", "wall"], help="how lasers enter (default: automatic)")
    parser.add_argument("--steps", type=int, help="number of PICMI time steps, if the script does not say")
    parser.add_argument("--tmax-fs", type=float, help="run time [fs], instead of the number of steps")
    parser.add_argument("--axisymmetric", action="store_true", default=None, help="r-z grids: keep only azimuthal mode 0")
    parser.add_argument("--lab-frame", action="store_true", default=None, help="drop gamma_boost")
    parser.add_argument("--set", action="append", metavar="SECTION.KEY=VALUE", help="add or replace a deck entry, e.g. "
                        "grid.lb_type=dynamic or 'species[electrons].num_par_max=100000'")
    parser.add_argument("--strict", action="store_true", help="fail if anything could not be converted")
    parser.add_argument("--debug", action="store_true", help="show Python tracebacks")
    args = vars(parser.parse_args(argv))
    script, output, strict, debug = (args.pop(k) for k in ("script", "output", "strict", "debug"))
    try:
        args["extra"] = _parse_set(args.pop("set"))
        decks = convert_script(script, output, args.pop("arguments"), **args)
    except Exception as err:
        if debug:
            traceback.print_exc()
        where = ""
        if not isinstance(err, ConversionError):
            frames = [f for f in traceback.extract_tb(err.__traceback__) if f.filename.endswith(os.path.basename(script))]
            where = f" ({type(err).__name__}" + (f" at {script}:{frames[-1].lineno})" if frames else ")")
        print(f"picmi2osiris: cannot convert {script}{where}: {err}", file=sys.stderr)
        return 1
    for name, deck in decks.items():
        print(deck.report(name), file=sys.stderr)
    if strict and any(kind == "NOT CONVERTED" for deck in decks.values() for kind, _ in deck.notes):
        print("picmi2osiris: --strict: some input was not converted", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.modules["picmi2osiris"] = sys.modules["__main__"]
    sys.exit(main())
