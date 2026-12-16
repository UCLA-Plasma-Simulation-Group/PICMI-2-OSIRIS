"""Particles, fields and diagnostics in OSIRIS runs against the PICMI input"""
import math

import numpy as np
import pytest

from picmi2osiris import ConversionError, Converter, constants as cst, picmi

N = 2e24  # m^-3


def box(ndim=2, cells=None, size=20e-6, bc="periodic", names="xyz", window=None, **kw):
    cells = cells or {1: [200], 2: [40, 80], 3: [16, 18, 30]}[ndim]
    cls = {1: picmi.Cartesian1DGrid, 2: picmi.Cartesian2DGrid, 3: picmi.Cartesian3DGrid}[ndim]
    bc = bc if isinstance(bc, list) else [bc] * ndim
    return cls(number_of_cells=cells, lower_bound=[-size / 2] * ndim, upper_bound=[size / 2] * ndim,
               lower_boundary_conditions=bc, upper_boundary_conditions=bc, moving_window_velocity=window, **kw)


def simulate(grid, steps=1, shape="linear", method="Yee", cfl=0.5, **kw):
    return picmi.Simulation(solver=picmi.ElectromagneticSolver(grid=grid, cfl=cfl, method=method), max_steps=steps,
                            particle_shape=shape, **kw)


def add(sim, dist, ppc, name="plasma", kind="electron", raw=True, rho=True, period=1, **kw):
    species = picmi.Species(particle_type=kind, name=name, initial_distribution=dist, **kw)
    layout = ppc if not isinstance(ppc, (list, int)) else picmi.GriddedLayout(n_macroparticles_per_cell=ppc)
    sim.add_species(species, layout=layout)
    if rho:
        sim.add_diagnostic(picmi.FieldDiagnostic(grid=sim.solver.grid, period=period, data_list=[f"rho_{name}"]))
    if raw:
        sim.add_diagnostic(picmi.ParticleDiagnostic(period=period, species=species))
    return species


def check_density(result, name, dist, factor, tolerance=0.02, skip=0):
    rho, x, _ = result.charge(name)
    conv = result.conv
    mesh = dict(zip(conv.x, np.meshgrid(*x, indexing="ij")))
    if conv.cylindrical:
        mesh["x"] = mesh["r"]
    want = conv._density(dist, *[mesh.get(a, np.zeros(rho.shape)) for a in "xyz"]) * factor * cst.q_e
    assert np.abs(want).max() > 0
    # compare where the density is smooth over two cells on each side, since edges are smeared
    edge = max(2, skip)
    pad = np.pad(want, 2, mode="edge")
    window = np.lib.stride_tricks.sliding_window_view(pad, (5,) * want.ndim)
    over = tuple(range(-want.ndim, 0))
    jump = window.max(axis=over) - window.min(axis=over)
    smooth = jump <= 0.35 * np.abs(window).max(axis=over)
    inner = np.zeros(want.shape, bool)
    inner[tuple(slice(edge, -edge) for _ in want.shape)] = True
    use = smooth & inner
    assert use.mean() > 0.2
    error = np.abs(rho - want)[use].max() / np.abs(want).max()
    assert error < tolerance, error


@pytest.mark.parametrize("ndim", [1, 2, 3])
@pytest.mark.parametrize("shape", ["linear", "quadratic", "cubic"])
def test_uniform_with_bounds(osiris, ndim, shape):
    sim = simulate(box(ndim), shape=shape)
    dist = picmi.UniformDistribution(density=N, lower_bound=[-5e-6, None, -3e-6], upper_bound=[7e-6, 6e-6, None])
    add(sim, dist, [2] * ndim, kind="C", charge_state=4, name="carbon", density_scale=0.3)
    check_density(osiris(sim, n0_cm3=7e17), "carbon", dist, 4 * 0.3)


@pytest.mark.parametrize("axes", ["xy", "xz"])
def test_analytic_density(osiris, axes):
    sim = simulate(box(2))
    second = axes[1]
    dist = picmi.AnalyticDistribution(
        density_expression=f"n0*(1+0.5*tanh({second}/a))*exp(-x**2/w**2)*(x>-b)", n0=N, a=3e-6, w=6e-6, b=8e-6,
        lower_bound=[None, None, None], upper_bound=[9e-6, None, None])
    add(sim, dist, [2, 2])
    check_density(osiris(sim, grid_axes=axes), "plasma", dist, -1)


def test_foil_with_ramps(osiris):
    sim = simulate(box(2, cells=[20, 400]))
    dist = picmi.FoilDistribution(density=N, front=-1e-6, thickness=3e-6, exponential_pre_plasma_length=1.5e-6,
                                  exponential_pre_plasma_cutoff=4e-6, exponential_post_plasma_length=0.8e-6,
                                  lower_bound=[-6e-6, None, None])
    add(sim, dist, [2, 4])
    check_density(osiris(sim, grid_axes="xz"), "plasma", dist, -1)
    plain = picmi.FoilDistribution(density=N, front=-1e-6, thickness=3e-6)
    sim = simulate(box(2, cells=[20, 400]))
    add(sim, plain, [2, 4])
    check_density(osiris(sim, grid_axes="xz"), "plasma", plain, -1)


def cylinder(cells=(40, 100), rmax=15e-6, modes=1, window=None, bc="open"):
    return picmi.CylindricalGrid(
        number_of_cells=list(cells), lower_bound=[0., -10e-6], upper_bound=[rmax, 10e-6], n_azimuthal_modes=modes,
        lower_boundary_conditions=[None, bc], upper_boundary_conditions=["open", bc], moving_window_velocity=window)


def test_cylindrical_density(osiris):
    sim = simulate(cylinder())
    dist = picmi.AnalyticDistribution(density_expression="n0*(0.2+(x**2+y**2)/w**2)*(1+z/l)", n0=N, w=15e-6, l=20e-6)
    add(sim, dist, [2, 1, 2])
    check_density(osiris(sim), "plasma", dist, -1, tolerance=0.03, skip=3)
    uneven = picmi.AnalyticDistribution(density_expression="n0*(1+x/w)", n0=N, w=15e-6)
    sim = simulate(cylinder())
    add(sim, uneven, [2, 1, 2])
    with pytest.raises(ConversionError, match="azimuthal"):
        Converter(sim).convert()


@pytest.mark.parametrize("ndim, axis", [(3, 2), (3, 0), (2, 2), (2, 0)])
def test_bunch(osiris, ndim, axis):
    """Charge, sizes and momenta of a bunch, in SI"""
    u0 = np.array([3., -2., 5.])
    u0[axis] = 200.
    size, center = [1.1e-6, 1.3e-6, 1.6e-6], [0.5e-6, 0., -1e-6]
    if ndim == 3:
        center[1] = -0.7e-6
    divergence = [2e5 * cst.c, 0., -1e5 * cst.c]
    dist = picmi.GaussianBunchDistribution(
        n_physical_particles=1e9, rms_bunch_size=size, centroid_position=center, rms_velocity=[0.2 * cst.c, 0.3 * cst.c, 0.5 * cst.c],
        centroid_velocity=list(u0 * cst.c), velocity_divergence=divergence)
    sim = simulate(box(ndim, cells=[48] * ndim, size=16e-6))
    add(sim, dist, [2] * ndim, name="beam")
    result = osiris(sim, **({"grid_axes": "xz"} if ndim == 2 else {}))
    raw, conv = result.raw("beam"), result.conv
    w = np.abs(raw["q"])
    if ndim == 3:
        charge = raw["q"].sum() * conv.n0 * 1e6 * np.prod(conv.dx)
        assert math.isclose(charge, -1e9, rel_tol=2e-3)
    else:
        rho = result.charge("beam")[0]
        assert math.isclose(rho.min(), -1e9 * cst.q_e / ((2 * math.pi)**1.5 * np.prod(size)), rel_tol=0.03)
    mean = lambda v: (v * w).sum() / w.sum()  # noqa: E731
    position = {}
    for i, a in enumerate(conv.x):
        k = "xyz".index(a)
        position[a] = raw[f"x{i + 1}"] * conv.L
        assert math.isclose(mean(position[a]), center[k], abs_tol=2e-8)
        assert math.isclose(math.sqrt(mean((position[a] - center[k])**2)), size[k], rel_tol=0.01)
    for i, (a, sign) in enumerate(conv.p):
        k = "xyz".index(a)
        u = raw[f"p{i + 1}"] * sign
        if a in position:
            u = u - divergence[k] / cst.c * (position[a] - center[k])
        assert math.isclose(mean(u), u0[k], abs_tol=0.02 if ndim == 3 else 0.08), (a, mean(u))
        assert math.isclose(math.sqrt(mean((u - u0[k])**2)), [0.2, 0.3, 0.5][k], rel_tol=0.03 if ndim == 3 else 0.1), a


def test_momentum_expressions(osiris):
    sim = simulate(box(2))
    dist = picmi.AnalyticDistribution(
        density_expression="n0", n0=N, momentum_expressions=["u0*sin(2*pi*z/L)", None, "0.1*c0*x/L"], u0=0.3 * cst.c, L=20e-6,
        c0=cst.c, directed_velocity=[0., 0.25 * cst.c, 0.], momentum_spread_expressions=[None, None, "0.01*c0*(z>0)"])
    add(sim, dist, [2, 2])
    result = osiris(sim, grid_axes="xz")
    raw, conv = result.raw("plasma"), result.conv
    z, x = raw["x1"] * conv.L, raw["x2"] * conv.L
    assert conv.x == ["z", "x"]
    assert np.allclose(raw["p2"], 0.3 * np.sin(2 * np.pi * z / 20e-6), atol=1e-5)
    assert np.allclose(raw["p3"], 0.25, atol=1e-6)
    rest = raw["p1"] - 0.1 * x / 20e-6
    assert np.abs(rest[z < -1e-7]).max() < 1e-5 and math.isclose(rest[z > 0].std(), 0.01, rel_tol=0.05)


def test_plasma_frequency(osiris):
    """An end-to-end check of the normalization: density, charge, mass, dt and the output times"""
    grid = picmi.Cartesian1DGrid(number_of_cells=[64], lower_bound=[0], upper_bound=[40e-6],
                                 lower_boundary_conditions=["periodic"], upper_boundary_conditions=["periodic"])
    wp = math.sqrt(N * cst.q_e**2 / cst.ep0 / cst.m_e)
    for n0_cm3 in (None, 3.3e17):
        sim = simulate(grid, cfl=0.1, steps=3000)
        dist = picmi.AnalyticDistribution(density_expression="n0", n0=N, momentum_expressions=["v*sin(2*pi*x/L)", None, None],
                                          v=1e-3 * cst.c, L=40e-6)
        add(sim, dist, [20], raw=False, rho=False)
        sim.add_diagnostic(picmi.FieldDiagnostic(grid=grid, period=10, data_list=["Ex"]))
        result = osiris(sim, n0_cm3=n0_cm3)
        signal, times = [], []
        for i in range(0, 301):
            e, x, t = result.field("e1", i)
            signal.append((e * np.sin(2 * np.pi * x[0] / 40e-6)).mean() * 2)
            times.append(t)
        signal, times = np.array(signal), np.array(times)
        crossing = np.nonzero(signal[:-1] * signal[1:] < 0)[0]
        zero = times[crossing] - signal[crossing] * (times[crossing + 1] - times[crossing]) / (signal[crossing + 1] - signal[crossing])
        measured = math.pi * (len(zero) - 1) / (zero[-1] - zero[0])
        assert math.isclose(measured, wp, rel_tol=2e-3), measured / wp
        amplitude = 1e-3 * cst.c * cst.m_e * wp / cst.q_e
        assert math.isclose(np.abs(signal).max(), amplitude, rel_tol=0.01)


@pytest.mark.parametrize("axes, x1", [("xz", "z"), ("xz", "x"), ("xy", "x"), ("xy", "y")])
def test_applied_fields(osiris, axes, x1):
    grid = box(2)
    sim = simulate(grid)
    sim.add_applied_field(picmi.ConstantAppliedField(Ex=1e9, Ey=2e9, Ez=3e9, Bx=4., By=5., Bz=6.))
    sim.add_applied_field(picmi.ConstantAppliedField(Ex=5e8, lower_bound=[0., None, None]))
    sim.add_applied_field(picmi.AnalyticAppliedField(By_expression="b*cos(2*pi*x/L)", b=3., L=20e-6))
    sim.add_diagnostic(picmi.FieldDiagnostic(grid=grid, period=1, data_list=["E"]))
    result = osiris(sim, grid_axes=axes, x1_axis=x1, n0_cm3=1e18,
                    extra={"diag_emf": {"reports": [f"ext_{f}{i}" for f in "eb" for i in (1, 2, 3)]}})
    conv = result.conv
    for f, values in (("e", [1e9, 2e9, 3e9]), ("b", [4., 5., 6.])):
        for i, (a, sign) in enumerate(conv.p):
            data, x, _ = result.grid(f"FLD/ext_{f}{i + 1}", f"ext_{f}{i + 1}", 0)
            data = data * (conv.E0 if f == "e" else conv.B0) * sign
            # ext_ files carry the offsets of the Yee grid, too
            px = np.broadcast_to(np.meshgrid(*x, indexing="ij")[conv.x.index("x")], data.shape)
            want = np.full(data.shape, values["xyz".index(a)])
            if f + a == "ex":
                want = want + 5e8 * (px >= 0)
            if f + a == "by":
                want = want + 3. * np.cos(2 * np.pi * px / 20e-6)
            assert (np.abs(data - want) > 0.03 * np.abs(want).max()).mean() < 0.03, (f, a)


@pytest.mark.parametrize("geometry", ["2D", "3D", "RZ"])
def test_particle_list(osiris, geometry, ranks=2):
    rng = np.random.default_rng(5)
    x = rng.uniform(-6e-6, 6e-6, (3, 50))
    u = rng.normal(0, 2, (3, 50)) * cst.c
    if geometry == "2D":
        x[1] = 0.
    w = rng.uniform(1e5, 2e5, 50)
    dist = picmi.ParticleListDistribution(x=x[0], y=x[1], z=x[2], ux=u[0], uy=u[1], uz=u[2], weight=w)
    grid = {"2D": box(2), "3D": box(3), "RZ": cylinder()}[geometry]
    sim = simulate(grid)
    add(sim, dist, None, name="probe", rho=False)
    result = osiris(sim, ranks=ranks, n0_cm3=1e18, node_number=[2, 1, 1][:3 if geometry == "3D" else 2],
                    **({"grid_axes": "xz"} if geometry == "2D" else {}))
    raw, conv = result.raw("probe"), result.conv
    order = lambda v: np.sort(np.asarray(v))  # noqa: E731
    assert raw["q"].size == 50
    i, j = np.argsort(raw["x1"]), np.argsort(x[2])
    assert np.allclose(raw["x1"][i] * conv.L, x[2][j], atol=1e-11)
    assert np.allclose(raw["p1"][i], u[2][j] / cst.c, atol=1e-5)
    if geometry == "RZ":
        r, angle = np.hypot(x[0], x[1]), np.arctan2(x[1], x[0])
        assert np.allclose(raw["x2"][i] * conv.L, r[j], atol=1e-11)
        assert np.allclose(raw["p2"][i], ((u[0] * np.cos(angle) + u[1] * np.sin(angle)) / cst.c)[j], atol=1e-5)
        volume = 2 * math.pi * conv.dx[0] * conv.dx[1] * conv.L
    else:
        assert np.allclose(raw["x2"][i] * conv.L, x[0][j], atol=1e-11)
        assert np.allclose(raw["p2"][i], u[0][j] / cst.c, atol=1e-5) and np.allclose(raw["p3"][i], u[1][j] / cst.c, atol=1e-5)
        volume = np.prod(conv.dx)
    assert np.allclose(order(-raw["q"] * conv.n0 * 1e6 * volume), order(w), rtol=1e-5)


def test_ring_charge(osiris):
    """The weight of r-z particles: a uniform plasma and a list of its particles give the same charge"""
    grid = cylinder(cells=(10, 12), rmax=10e-6)
    sim = simulate(grid)
    dist = picmi.UniformDistribution(density=N)
    add(sim, dist, [1, 1, 1])
    first = osiris(sim)
    raw, conv = first.raw("plasma"), first.conv
    r, dr, dz = raw["x2"] * conv.L, conv.dx[1], conv.dx[0]
    listed = picmi.ParticleListDistribution(x=r, y=[0.], z=raw["x1"] * conv.L, weight=N * 2 * math.pi * r * dr * dz)
    sim = simulate(grid)
    add(sim, listed, None)
    second = osiris(sim, n0_cm3=first.conv.n0)
    assert np.allclose(first.charge("plasma")[0], second.charge("plasma")[0], rtol=1e-4)


def test_openpmd_file(osiris, tmp_path):
    import h5py
    rng = np.random.default_rng(5)
    x, u, w = rng.uniform(-6e-6, 6e-6, (3, 40)), rng.normal(0, 2, (3, 40)) * cst.c, rng.uniform(1e5, 2e5, 40)
    with h5py.File(tmp_path / "beam.h5", "w") as f:
        f.attrs["particlesPath"] = "particles/"
        group = f.create_group("data/300/particles/beam")
        for i, a in enumerate("xyz"):
            group[f"position/{a}"] = x[i] * 1e6
            group[f"position/{a}"].attrs["unitSI"] = 1e-6
            group[f"momentum/{a}"] = u[i] * cst.m_e
            group[f"momentum/{a}"].attrs["unitSI"] = 1.
            offset = group.create_group(f"positionOffset/{a}")
            offset.attrs.update(value=0., shape=[40], unitSI=1.)
        group["weighting"] = w
    sim = simulate(box(3))
    add(sim, picmi.FromFileDistribution(file_path=str(tmp_path / "beam.h5")), None, name="probe", rho=False)
    result = osiris(sim, n0_cm3=1e18)
    raw, conv = result.raw("probe"), result.conv
    assert np.allclose(np.sort(raw["x1"] * conv.L), np.sort(x[2]), atol=1e-11)
    assert np.allclose(np.sort(raw["p3"]), np.sort(u[1] / cst.c), atol=1e-5)


@pytest.mark.parametrize("method", ["Yee", "CKC", "Lehe", "PSTD", "PSATD", "GPSTD", "DS", "ECT"])
@pytest.mark.parametrize("geometry", ["1D", "2D", "3D", "RZ"])
def test_solvers_run(osiris, method, geometry):
    """Every PICMI solver gives a deck that OSIRIS accepts at cfl = 1, with the physical time kept"""
    grid = {"1D": box(1), "2D": box(2, cells=[200, 40]), "3D": box(3, cells=[12, 12, 80]), "RZ": cylinder(cells=(40, 200))}[geometry]
    sim = simulate(grid, steps=20, method=method, cfl=1.)
    sim.solver.source_smoother = picmi.BinomialSmoother()
    add(sim, picmi.UniformDistribution(density=N, rms_velocity=[0.01 * cst.c] * 3), [1] * grid.number_of_dimensions, period=10)
    result = osiris(sim)
    conv = result.conv
    assert 0 <= conv.steps * conv.dt / (20 * conv._picmi_dt()) - 1 < 1 / conv.steps + 1e-4 or conv.steps == 20
    assert f"n = {conv.steps:10d}" in result.log and f"n = {conv.steps + 1:10d}" not in result.log
    p = result.raw("plasma", conv.steps // conv.ndump // max(1, conv.ndump_fac["raw"]))["p1"]
    assert np.isfinite(p).all() and np.abs(p).max() < 0.2


@pytest.mark.parametrize("low, high, plow, phigh", [
    ("open", "open", None, None), ("absorbing_silver_mueller", "absorbing_silver_mueller", "absorbing", "reflect"),
    ("dirichlet", "dirichlet", None, None), ("neumann", "dirichlet", "reflect", "thermal"), ("dirichlet", "open", "reflect", "absorbing")])
def test_boundaries_run(osiris, low, high, plow, phigh):
    for other in ("periodic", low):
        kw = {} if plow is None else dict(lower_boundary_conditions_particles=["periodic" if other == "periodic" else plow, plow],
                                          upper_boundary_conditions_particles=["periodic" if other == "periodic" else phigh, phigh])
        grid = picmi.Cartesian2DGrid(number_of_cells=[40, 40], lower_bound=[0, 0], upper_bound=[9e-6, 9e-6],
                                     lower_boundary_conditions=[other, low],
                                     upper_boundary_conditions=[other if other == "periodic" else high, high], **kw)
        sim = simulate(grid, steps=20)
        add(sim, picmi.UniformDistribution(density=N, rms_velocity=[0.1 * cst.c] * 3), [2, 2], rho=False, period=20)
        try:
            osiris(sim)
        except ConversionError as err:
            assert "conducting" in str(err) and other != "periodic"


@pytest.mark.parametrize("geometry", ["2D", "3D", "RZ"])
def test_beam_with_self_field(osiris, geometry):
    """The initial field of a relativistic bunch, against that of an infinitely long one"""
    grid = {"2D": box(2, cells=[100, 60], bc="open"), "3D": box(3, cells=[50, 50, 40], bc="open"),
            "RZ": cylinder(cells=(60, 60), rmax=10e-6)}[geometry]
    sim = simulate(grid)
    count, sigma, length = 5e8, 1e-6, 1.5e-6
    dist = picmi.GaussianBunchDistribution(n_physical_particles=count, rms_bunch_size=[sigma, sigma, length],
                                           centroid_velocity=[0, 0, 1000 * cst.c])
    beam = picmi.Species(particle_type="electron", name="beam", initial_distribution=dist)
    sim.add_species(beam, layout=picmi.GriddedLayout(n_macroparticles_per_cell=[2] * 3), initialize_self_field=True)
    sim.add_diagnostic(picmi.FieldDiagnostic(grid=grid, period=1, data_list=["E"]))
    result = osiris(sim, **({"grid_axes": "xz"} if geometry == "2D" else {}))
    e, x, _ = result.field("e2", 0)
    if geometry == "3D":
        e = e[:, :, np.argmin(np.abs(x[2]))]
    r, middle = x[1], np.argmin(np.abs(x[0]))
    line = count * cst.q_e / math.sqrt(2 * math.pi) / length
    good = (np.abs(r) > 0.5e-6) & (np.abs(r) < 4e-6)
    if geometry == "2D":
        from math import erf
        peak = count * cst.q_e / ((2 * math.pi)**1.5 * sigma**2 * length)
        want = -peak / cst.ep0 * sigma * math.sqrt(math.pi / 2) * np.array([erf(v / sigma / math.sqrt(2)) for v in r])
    else:
        want = -line / (2 * math.pi * cst.ep0 * r) * (1 - np.exp(-r**2 / 2 / sigma**2))
    assert np.allclose(e[middle][good], want[good], rtol=0.08), (e[middle][good] / want[good])


def test_ionization(osiris):
    """Nitrogen in a strong pulse: the outer five electrons are freed, the inner two are not"""
    grid = picmi.Cartesian1DGrid(number_of_cells=[600], lower_bound=[-15e-6], upper_bound=[9e-6],
                                 lower_boundary_conditions=["open"], upper_boundary_conditions=["open"])
    sim = simulate(grid, cfl=0.95, steps=900)
    gas = picmi.UniformDistribution(density=1e22, lower_bound=[None, None, 0.], upper_bound=[None, None, 5e-6])
    atoms = picmi.Species(particle_type="N", name="nitrogen", charge_state=0, initial_distribution=gas)
    hydrogen = picmi.Species(particle_type="H", name="hydrogen", charge_state=0, initial_distribution=gas)
    freed = picmi.Species(particle_type="electron", name="freed")
    layout = picmi.GriddedLayout(n_macroparticles_per_cell=[70])
    sim.add_species(atoms, layout=layout)
    sim.add_species(hydrogen, layout=layout)
    sim.add_species(freed, layout=None)
    sim.add_interaction(picmi.FieldIonization(model="ADK", ionized_species=atoms, product_species=freed))
    sim.add_interaction(picmi.FieldIonization(model="ADK", ionized_species=hydrogen, product_species=freed))
    sim.add_laser(picmi.GaussianLaser(wavelength=0.8e-6, waist=10e-6, duration=8e-15, propagation_direction=[0, 0, 1],
                                      polarization_direction=[1, 0, 0], focal_position=[0, 0, 0],
                                      centroid_position=[0, 0, -8e-6], a0=0.8), injection_method=None)
    sim.add_diagnostic(picmi.ParticleDiagnostic(period=900))
    result = osiris(sim)
    names = [s.entries["name"] for s in result.deck.sections if s.name == "species"]
    assert len(set(names)) == len(names) == 3, names
    cells = 5e-6 / result.conv.dx[0]
    n = 1e16 / result.conv.n0
    electrons = {name: -result.raw(name, 1)["q"].sum() / cells / n for name in names}
    nitrogen, proton = [v for k, v in electrons.items() if "nitrogen" in k][0], electrons["hydrogen_ions"]
    assert math.isclose(nitrogen, 5, rel_tol=0.05)
    assert math.isclose(-proton, 1, rel_tol=0.05)


def test_moving_window_and_periods(osiris):
    grid = box(2, cells=[40, 100], window=[0, 0.8 * cst.c], bc=["periodic", "open"])
    sim = simulate(grid, steps=60)
    dist = picmi.UniformDistribution(density=N, fill_in=True)
    add(sim, dist, [1, 1], period=20)
    result = osiris(sim, grid_axes="xz")
    moved = result.charge("plasma", 3)[1][0][0] - result.charge("plasma", 0)[1][0][0]
    assert math.isclose(moved, 0.8 * cst.c * 60 * result.conv.dt, abs_tol=1.5 * result.conv.dx[0])


def field_energy(result):
    import re
    rows = []
    for line in open(f"{result.folder}/HIST/fld_ene"):
        if line.split() and line.split()[0].isdigit():
            line = re.sub(r"(\d)([+-]\d{3})\b", r"\1e\2", line).replace("Infinity", "inf")
            rows.append([float(v) for v in line.split()])
    return np.array(rows)[:, 2:].sum(axis=1)


@pytest.mark.parametrize("boundary", ["open", "periodic"])
@pytest.mark.parametrize("method", ["Yee", "CKC", "Lehe", "PSTD", "PSATD"])
@pytest.mark.parametrize("ndim, ratio", [(2, 8.), (2, 2.), (2, 1.), (3, 4.)])
def test_long_runs_are_stable(osiris, ndim, ratio, method, boundary):
    """A pulse in a moving window with plasma at cfl = 1: the field energy must not grow"""
    nz, nt = (400, int(400 / ratio)) if ndim == 2 else (96, 30)
    dz = 0.8e-6 / 20
    size, width = nz * dz / 2, nt * dz * ratio / 2
    cls = picmi.Cartesian2DGrid if ndim == 2 else picmi.Cartesian3DGrid
    transverse = ndim - 1
    grid = cls(number_of_cells=[nt] * transverse + [nz], lower_bound=[-width] * transverse + [-size],
               upper_bound=[width] * transverse + [size], lower_boundary_conditions=[boundary] * transverse + ["open"],
               upper_boundary_conditions=[boundary] * transverse + ["open"], moving_window_velocity=[0.] * transverse + [cst.c])
    sim = simulate(grid, steps=1000 if ndim == 2 else 250, method=method, cfl=1., shape="quadratic")
    sim.solver.source_smoother = picmi.BinomialSmoother(compensation=[True] * ndim)
    add(sim, picmi.UniformDistribution(density=1e24, lower_bound=[None, None, 0.]), [1] * ndim, raw=False, rho=False)
    laser = picmi.GaussianLaser(wavelength=0.8e-6, waist=width / 3, duration=size / cst.c / 4, propagation_direction=[0, 0, 1],
                                polarization_direction=[1, 0, 0], centroid_position=[0, 0, 0], focal_position=[0, 0, 0], a0=0.5)
    sim.add_laser(laser, injection_method=None)
    result = osiris(sim, grid_axes="xz" if ndim == 2 else None,
                    extra={"time_step": {"ndump": 20}, "diag_emf": {"ndump_fac_ene_int": 1}})
    energy = field_energy(result)
    assert np.isfinite(energy).all() and energy.max() < 1.1 * energy[0], (result.conv.dt * cst.c / result.conv.dx[0], energy[-1] / energy[0])


@pytest.mark.parametrize("method", ["Boris", "Vay", "Higuera-Cary", "Li", "free-streaming", "LLRK4", "other:euler"])
def test_pushers(osiris, method):
    """Every pusher turns electrons in a magnetic field at the cyclotron frequency (or not at all)"""
    grid = box(2, cells=[20, 20])
    sim = simulate(grid, steps=40)
    sim.add_applied_field(picmi.ConstantAppliedField(By=500.))
    listed = picmi.UniformDistribution(density=1e15, directed_velocity=[0., 0., 2. * cst.c])
    add(sim, listed, [1, 1], rho=False, period=40, method=method)
    result = osiris(sim, grid_axes="xz", n0_cm3=1e18)
    raw, conv = result.raw("plasma", 1), result.conv
    assert conv.x == ["z", "x"]
    # initial half step: the momenta are known half a step before or after the output time
    angle = cst.q_e * 500. / cst.m_e / math.sqrt(5.) * 40 * conv.dt
    half = angle / 80
    got = np.arctan2(raw["p2"].mean(), raw["p1"].mean())
    want = 0. if method == "free-streaming" else angle  # dp/dt = -e v x B: from z towards +x for By > 0
    assert 0.5 < angle < 3 and math.isclose(got, want, abs_tol=1.5 * half + 1e-3), (got, want)


def test_smoothing_runs(osiris):
    sim = simulate(box(2), steps=10)
    sim.solver.source_smoother = picmi.BinomialSmoother(n_pass=[2, 3], compensation=[True, False], alpha=[0.6, 0.5])
    sim.solver.field_smoother = picmi.BinomialSmoother(n_pass=[1, 0], compensation=[False, False])
    add(sim, picmi.UniformDistribution(density=N, rms_velocity=[0.01 * cst.c] * 3), [2, 2], period=10)
    result = osiris(sim)
    text = str(result.deck)
    assert 'type(1:2) = "custom", "binomial"' in text and "order(1:2) = 3, 3" in text and "swfj(1:3,3,1) = -0.4, 1.8, -0.4" in text
    assert 'smooth_type = "stand"' in text and 'type(1:2) = "binomial", "none"' in text
