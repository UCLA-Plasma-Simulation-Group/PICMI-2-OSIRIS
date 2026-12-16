"""Lasers in OSIRIS runs against the field that the PICMI standard defines"""
import math

import numpy as np
import pytest

from picmi2osiris import ConversionError, Converter, constants as cst, picmi

LAMBDA, WAIST, TAU = 0.8e-6, 4e-6, 8e-15


def gaussian_field(laser, points, t, ndim):
    """E vector of the laser [V/m] at points (x, y, z); a 2D beam focuses along one axis only"""
    n, e = np.array(laser.propagation_direction, float), np.array(laser.polarization_direction, float)
    x0, xf = np.array(laser.centroid_position, float), np.array(laser.focal_position, float)
    k = 2 * math.pi / laser.wavelength
    along = lambda p, o: sum(a * (q - b) for a, q, b in zip(n, p, o))  # noqa: E731
    s = along(points, x0) - cst.c * t
    d = along(points, xf)
    r2 = sum((q - b)**2 for q, b in zip(points, xf)) - d**2
    zr = k * laser.waist**2 / 2
    w2 = laser.waist**2 * (1 + (d / zr)**2)
    power = {1: 0, 2: 0.5, 3: 1}[ndim]
    amplitude = laser.E0 * (laser.waist**2 / w2)**(power / 2)
    gouy = {1: 0, 2: 0.5, 3: 1}[ndim] * np.arctan2(d, zr)
    if ndim == 1:
        r2, curvature = 0., 0.
    else:
        curvature = k * r2 * d / 2 / (d**2 + zr**2)
    b = 2 * (laser.phi2 or 0.) / laser.duration**2
    tau2 = (cst.c * laser.duration)**2 * (1 + b**2)
    phase = k * s + curvature - gouy - (laser.phi0 or 0.) - b * s**2 / tau2 + 0.5 * math.atan(b)
    scalar = amplitude * (1 + b**2)**-0.25 * np.exp(-r2 / w2 - s**2 / tau2) * np.cos(phase)
    return [c * scalar for c in e], n


def compare_fields(result, laser, index, tolerance):
    conv = result.conv
    peak = laser.E0
    seen = 0.
    for kind, unit in (("e", 1.), ("b", cst.c)):
        for i in range(1, 4):
            got, x, t = result.field(f"{kind}{i}", index)
            mesh = dict(zip(conv.x, np.meshgrid(*x, indexing="ij")))
            points = [mesh.get(a, np.zeros(got.shape)) for a in "xyz"]
            e, n = gaussian_field(laser, points, t, conv.ndim)
            vector = e if kind == "e" else np.cross(n, np.moveaxis(np.array(e), 0, -1))
            vector = e if kind == "e" else [vector[..., j] for j in range(3)]
            want = sum(sign * vector["xyz".index(a)] for j, (a, sign) in enumerate(conv.p) if j == i - 1)
            axis = conv.p[i - 1][0]
            if axis == "xyz"[int(np.argmax(np.abs(n)))]:
                continue  # the longitudinal field is not part of the PICMI formula
            error = np.abs(got * unit - want).max() / peak
            assert error < tolerance, (kind, i, error, np.abs(got * unit).max() / peak, np.abs(want).max() / peak)
            seen = max(seen, np.abs(got * unit).max() / peak)
    return seen


def simulation(direction, polarization, ndim=2, plane="xz", launch=None, centroid=0., focus=0., steps=10, shape="linear",
               span=10e-6, bc="open", **laser_options):
    """A box centred on 0, with a pulse along direction whose centroid is at a distance from the centre"""
    direction = np.array(direction, float)
    main = "xyz"[int(np.argmax(np.abs(direction)))]
    axes = {1: main, 2: plane, 3: "xyz"}[ndim]
    size = [span if a == main else 2.6 * WAIST for a in axes]
    cells = [int(round(2 * s / LAMBDA * (25 if a == main else 5 if ndim == 3 else 8))) for a, s in zip(axes, size)]
    grid = {1: picmi.Cartesian1DGrid, 2: picmi.Cartesian2DGrid, 3: picmi.Cartesian3DGrid}[ndim](
        number_of_cells=cells, lower_bound=[-s for s in size], upper_bound=size,
        lower_boundary_conditions=[bc] * ndim, upper_boundary_conditions=[bc] * ndim)
    solver = picmi.ElectromagneticSolver(grid=grid, cfl=0.95, method="Yee")
    sim = picmi.Simulation(solver=solver, max_steps=steps, particle_shape=shape)
    laser = picmi.GaussianLaser(
        wavelength=LAMBDA, waist=WAIST, duration=TAU, propagation_direction=list(direction),
        polarization_direction=list(polarization), centroid_position=list(direction * centroid),
        focal_position=list(direction * focus), a0=0.5, osiris_launch=launch, **laser_options)
    sim.add_laser(laser, injection_method=None)
    sim.add_diagnostic(picmi.FieldDiagnostic(grid=grid, period=steps, data_list=["E", "B"]))
    return sim, laser


def time_step(sim):
    grid = sim.solver.grid
    dx = (np.array(grid.upper_bound) - grid.lower_bound) / grid.number_of_cells
    return sim.solver.cfl / math.sqrt(sum(1 / dx**2)) / cst.c


S = 1 / math.sqrt(2)


@pytest.mark.parametrize("direction, polarization", [
    ([0, 0, 1], [1, 0, 0]), ([0, 0, 1], [0, 1, 0]), ([0, 0, 1], [S, S, 0]), ([0, 0, -1], [S, -S, 0]),
    ([1, 0, 0], [0, 0, 1]), ([1, 0, 0], [0, S, S]), ([-1, 0, 0], [0, S, S])])
@pytest.mark.parametrize("x1", ["z", "x"])
def test_2d_box(osiris, direction, polarization, x1):
    sim, laser = simulation(direction, polarization, phi0=0.7, focus=3e-6)
    result = osiris(sim, x1_axis=x1, grid_axes="xz")
    assert compare_fields(result, laser, 0, 0.04) > 0.5
    assert compare_fields(result, laser, 1, 0.06) > 0.5


@pytest.mark.parametrize("direction, polarization", [([1, 0, 0], [0, S, S]), ([0, 1, 0], [S, 0, S]), ([0, -1, 0], [S, 0, S])])
def test_2d_xy_plane(osiris, direction, polarization):
    sim, laser = simulation(direction, polarization, plane="xy", phi0=-0.4)
    result = osiris(sim, grid_axes="xy")
    assert compare_fields(result, laser, 0, 0.04) > 0.5


@pytest.mark.parametrize("direction, polarization", [
    ([0, 0, 1], [0.8, 0.6, 0]), ([0, 0, -1], [0.8, 0.6, 0]), ([1, 0, 0], [0, 0.8, 0.6]), ([0, 1, 0], [0.6, 0, 0.8])])
@pytest.mark.parametrize("x1", ["z", None])
def test_3d_box(osiris, direction, polarization, x1):
    sim, laser = simulation(direction, polarization, ndim=3, phi0=0.7, focus=20e-6, steps=4, span=6e-6)
    result = osiris(sim, x1_axis=x1)
    assert compare_fields(result, laser, 0, 0.03) > 0.5


@pytest.mark.parametrize("direction", [1, -1])
def test_1d_box(osiris, direction):
    sim, laser = simulation([0, 0, direction], [0.6, 0.8, 0], ndim=1, phi0=1.1, phi2=40e-30, steps=200)
    result = osiris(sim)
    assert compare_fields(result, laser, 0, 0.04) > 0.5
    assert compare_fields(result, laser, 1, 0.05) > 0.5


@pytest.mark.parametrize("shape", ["linear", "quadratic"])
@pytest.mark.parametrize("direction", [1, -1])
@pytest.mark.parametrize("ndim", [1, 2])
def test_wall(osiris, ndim, direction, shape):
    """A pulse that starts outside the box arrives where the formula says"""
    sim, laser = simulation([0, 0, direction], [0.6, 0.8, 0], ndim=ndim, centroid=-20e-6, focus=0., phi0=0.5, shape=shape,
                            steps=1)
    sim.max_steps = int(20e-6 / cst.c / time_step(sim))
    sim.diagnostics[0].period = sim.max_steps
    result = osiris(sim)
    assert any(s.name == "zpulse_wall" for s in result.deck.sections)
    assert compare_fields(result, laser, 0, 1e-6) < 1e-6
    assert compare_fields(result, laser, 1, 0.12) > 0.5


def test_wall_3d(osiris):
    sim, laser = simulation([0, 0, 1], [0.6, 0.8, 0], ndim=3, centroid=-14e-6, focus=4e-6, phi0=0.5, span=6e-6, steps=1)
    sim.max_steps = int(14e-6 / cst.c / time_step(sim))
    sim.diagnostics[0].period = sim.max_steps
    result = osiris(sim)
    assert compare_fields(result, laser, 1, 0.12) > 0.5


def test_two_crossed_lasers(osiris):
    sim, first = simulation([0, 0, 1], [0, 1, 0])
    sim.lasers[0].name = "first"
    second = picmi.GaussianLaser(wavelength=LAMBDA, waist=WAIST, duration=TAU, propagation_direction=[1, 0, 0],
                                 polarization_direction=[0, 0, 1], centroid_position=[0, 0, 0], focal_position=[0, 0, 0], a0=0.2)
    sim.add_laser(second, injection_method=None)
    result = osiris(sim)
    e3, _, _ = result.field("e3", 0)
    e1, _, _ = result.field("e1", 0)
    assert np.isclose(np.abs(e3).max(), first.E0, rtol=0.02)
    assert np.isclose(np.abs(e1).max(), second.E0, rtol=0.05)


def test_pulses_that_cannot_be_launched():
    sim, _ = simulation([0, 0, 1], [1, 0, 0], centroid=-20e-6, bc="periodic")
    with pytest.raises(ConversionError, match="outside the box"):
        Converter(sim).convert()
    sim, _ = simulation([0, 0, 1], [1, 0, 0])
    sim.lasers[0].propagation_direction = [0.1, 0, 1]
    with pytest.raises(ConversionError, match="not parallel"):
        Converter(sim).convert()
