"""Reading scripts, options, and input that cannot be converted. Needs no OSIRIS."""
import os
import re
import subprocess
import sys
import textwrap

import pytest

from picmi2osiris import ConversionError, Converter, _steps_taken, constants as cst, picmi

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

WARPX_STYLE = """
    from pywarpx import callbacks, picmi
    from pywarpx.callbacks import callfromafterstep
    import sys

    constants = picmi.constants
    grid = picmi.Cartesian2DGrid(
        number_of_cells=[64, 128], lower_bound=[-10e-6, 0.], upper_bound=[10e-6, 40e-6],
        lower_boundary_conditions=["periodic", "periodic"], upper_boundary_conditions=["periodic", "periodic"],
        warpx_max_grid_size=32)
    solver = picmi.ElectromagneticSolver(grid=grid, method="yee", cfl=0.9, warpx_pml_ncell=10)
    electrons = picmi.Species(
        particle_type="electron", name="electrons", warpx_save_particles_at_xlo=1,
        initial_distribution=picmi.UniformDistribution(density=1e24, rms_velocity=[0.01 * constants.c] * 3))
    sim = picmi.Simulation(solver=solver, max_steps=50, verbose=1, warpx_use_filter=0)
    sim.add_species(electrons, layout=picmi.PseudoRandomLayout(n_macroparticles_per_cell=8, grid=grid))
    sim.add_diagnostic(picmi.FieldDiagnostic(name="diag", grid=grid, period=25, data_list=["E", "divE", "phi"]))
    sim.add_diagnostic(picmi.ReducedDiagnostic(diag_type="FieldEnergy", name="energy", period=1))

    @callfromafterstep
    def monitor():
        pass

    callbacks.installcallback("afterstep", monitor)
    sim.write_input_file(file_name="inputs")
    sim.step(int(sys.argv[1]) if len(sys.argv) > 1 else 10)
    data = open("diags/results.txt").read()  # results do not exist
"""

FBPIC_STYLE = """
    from fbpic import picmi
    from scipy_is_not_needed import nothing
"""


def run(tmp_path, source, *options):
    (tmp_path / "script.py").write_text(textwrap.dedent(source))
    done = subprocess.run([sys.executable, f"{HERE}/picmi2osiris.py", "script.py", "-o", "deck", *options],
                          cwd=tmp_path, capture_output=True, text=True)
    deck = (tmp_path / "deck").read_text() if (tmp_path / "deck").exists() else None
    return done.returncode, deck, done.stderr


def section(deck, name, number=0):
    found = re.findall(rf"^{name}\n{{\n(.*?)^}}", deck, re.S | re.M)
    return found[number]


def test_script_for_warpx(tmp_path):
    code, deck, log = run(tmp_path, WARPX_STYLE)
    assert code == 0, log
    assert "FileNotFoundError" in log and "ReducedDiagnostic" in log and "warpx_max_grid_size" in log
    assert "x, z (the WarpX convention)" in log
    assert "phi of diagnostic" in log
    assert '"div_e", "e1", "e2", "e3"' in section(deck, "diag_emf")
    assert "num_par_x(1:2) = 4, 2" in section(deck, "species") or "num_par_x(1:2) = 3, 3" in section(deck, "species")
    assert "n0 = 1.0e18" in section(deck, "simulation")
    assert "10 steps" in deck
    assert not (tmp_path / "inputs").exists()


def test_arguments_and_options(tmp_path):
    code, deck, log = run(tmp_path, WARPX_STYLE, "--nodes", "4,2", "--n0-cm3", "2e18", "--set", "grid.lb_type=dynamic",
                          "--set", "species[electrons].num_par_max=100000", "--set", "grid.load_balance=[True, False]", "--", "77")
    assert code == 0, log
    assert "77 steps" in deck
    assert "node_number(1:2) = 4, 2" in deck and "n0 = 2.0e18" in deck
    assert 'lb_type = "dynamic"' in deck and "num_par_max = 100000" in deck and "load_balance = .true., .false." in deck
    assert "density = 0.5," in section(deck, "profile")
    code, _, log = run(tmp_path, WARPX_STYLE, "--set", "specis.name=x")
    assert code == 1 and "No section 'specis'" in log


def test_strict(tmp_path):
    assert run(tmp_path, WARPX_STYLE, "--strict")[0] == 2


def test_errors_in_the_script(tmp_path):
    code, deck, log = run(tmp_path, FBPIC_STYLE)
    assert code == 1 and deck is None and "scipy_is_not_needed" in log
    code, _, log = run(tmp_path, "from fbpic import picmi\npicmi.Species(particle_typ='electron')\n")
    assert code == 1 and "particle_typ" in log
    code, _, log = run(tmp_path, "from pywarpx import picmi\npicmi.Simulation(solver=picmi.HybridPICSolver(Te=1.))\n")
    assert code == 1 and "HybridPICSolver is not part of the PICMI standard" in log
    assert run(tmp_path, "x = 1\n")[0] == 1


def test_example(tmp_path):
    done = subprocess.run([sys.executable, f"{HERE}/picmi2osiris.py", f"{HERE}/examples/lwfa_2d.py", "-o", "deck"],
                          cwd=tmp_path, capture_output=True, text=True)
    deck = (tmp_path / "deck").read_text()
    assert done.returncode == 0
    assert "n0 = 3.0e18" in deck and "(1+0.2734822688*x2^2)*if((x1<6.518706806)" in deck


def convert_standard_example(tmp_path, name, *options):
    done = subprocess.run([sys.executable, f"{HERE}/picmi2osiris.py", f"{HERE}/examples/picmi_standard/{name}", "-o", "deck",
                           *options], cwd=tmp_path, capture_output=True, text=True)
    deck = (tmp_path / "deck").read_text() if (tmp_path / "deck").exists() else None
    return done.returncode, deck, done.stderr


def test_laser_acceleration_of_the_picmi_repository(tmp_path):
    code, deck, log = convert_standard_example(tmp_path, "laser_acceleration_PICMI.py")
    assert code == 0, log
    assert "nx_p(1:3) = 480, 64, 64" in deck and "1000 steps" in deck and 'solver = "ndfx"' in deck
    assert "a0 = 4.0" in section(deck, "zpulse") and "multi_min = 5" in deck
    assert "init_fields = .true." in deck and "boundaries are periodic and currents are smoothed" in log


def test_boosted_frame_of_the_picmi_repository(tmp_path):
    code, deck, log = convert_standard_example(tmp_path, "lpa_boostedframe_PICMI.py")
    assert code == 1 and deck is None and "--lab-frame" in log
    code, deck, log = convert_standard_example(tmp_path, "lpa_boostedframe_PICMI.py", "--lab-frame", "--tmax-fs", "100")
    assert code == 0, log
    assert "nx_p(1:3) = 800, 100, 100" in deck and 'type = "xu"' in section(deck, "emf_solver")
    assert "gamma_boost = 10.0 dropped" in log and "galilean_velocity" in log and "LabFrameFieldDiagnostic" in log
    assert len(re.findall("^species$", deck, re.M)) == 3


def test_as_a_module(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    simple().write_input_file("my-deck")
    assert "species electrons" in (tmp_path / "my-deck").read_text()


def simple(modes=None, bc="open", grid=None, solver=picmi.ElectromagneticSolver, dist=None, kind="electron", layout=None,
           solver_options=None, **kw):
    if modes:
        grid = picmi.CylindricalGrid(number_of_cells=[30, 80], lower_bound=[0, 0], upper_bound=[10e-6, 20e-6], n_azimuthal_modes=modes,
                                     lower_boundary_conditions=[None, bc], upper_boundary_conditions=["open", bc])
    grid = grid or picmi.Cartesian3DGrid(number_of_cells=[20, 20, 80], lower_bound=[-5e-6, -5e-6, 0], upper_bound=[5e-6, 5e-6, 20e-6],
                                         lower_boundary_conditions=[bc] * 3, upper_boundary_conditions=[bc] * 3)
    options = dict(cfl=0.9) if solver is picmi.ElectromagneticSolver else {}
    sim = picmi.Simulation(solver=solver(grid=grid, **{**options, **(solver_options or {})}), **{"max_steps": 10, **kw})
    dist = dist or picmi.UniformDistribution(density=1e24)
    sim.add_species(picmi.Species(particle_type=kind, name=kind + "s", initial_distribution=dist),
                    layout=layout or picmi.GriddedLayout(n_macroparticles_per_cell=[2, 4, 2]))
    return sim


def laser(**kw):
    options = dict(wavelength=0.8e-6, waist=3e-6, duration=5e-15, propagation_direction=[0, 0, 1], polarization_direction=[0.6, 0.8, 0],
                   centroid_position=[0, 0, 10e-6], focal_position=[0, 0, 10e-6], a0=1.)
    return picmi.GaussianLaser(**{**options, **kw})


def test_quasi_3d_is_flagged():
    sim = simple(modes=2)
    sim.add_laser(laser(), injection_method=None)
    deck = str(Converter(sim).convert())
    assert 'algorithm = "quasi-3D"' in deck and "n_cyl_modes = 1" in deck and "num_par_theta = 4" in deck and "UNTESTED" in deck
    with pytest.raises(ConversionError, match="azimuthal mode 1"):
        Converter(sim, axisymmetric=True).convert()


@pytest.mark.parametrize("change, message", [
    (dict(gamma_boost=10.), "boosted-frame"),
    (dict(solver=picmi.ElectrostaticSolver), "Maxwell"),
    (dict(max_steps=None), "--steps"),
    (dict(solver_options=dict(cfl=None)), "cfl"),
    (dict(kind="unobtainium"), "Unknown particle type"),
    (dict(dist=picmi.AnalyticFluxDistribution(flux="1", flux_normal_axis="z", surface_flux_position=0., flux_direction=1)), "cathode"),
    (dict(dist=picmi.AnalyticDistribution(density_expression="n0*x")), "n0"),
    (dict(layout=picmi.GriddedLayout(n_macroparticles_per_cell=[2, 2])), "needs 3 numbers"),
])
def test_input_without_equivalent(change, message):
    with pytest.raises(ConversionError, match=message):
        Converter(simple(**change)).convert()


def test_lasers_without_equivalent():
    for change, message in ((dict(centroid_position=[1e-6, 0, 10e-6]), "not on one line"), (dict(polarization_direction=[0, 0, 1]), "not perpendicular"),
                            (dict(centroid_position=[0, 0, 90e-6]), "outside the box")):
        sim = simple(bc="periodic")
        sim.add_laser(laser(**change), injection_method=None)
        with pytest.raises(ConversionError, match=message):
            Converter(sim).convert()


def test_window_direction():
    grid = picmi.Cartesian3DGrid(number_of_cells=[20, 20, 80], lower_bound=[-5e-6, -5e-6, 0], upper_bound=[5e-6, 5e-6, 20e-6],
                                 lower_boundary_conditions=["open"] * 3, upper_boundary_conditions=["open"] * 3,
                                 moving_window_velocity=[0, 0, -cst.c])
    with pytest.raises(ConversionError, match="mirror"):
        Converter(simple(grid=grid)).convert()


def test_steps_do_not_leak():
    sim = simple()
    Converter(sim).convert()
    assert id(sim) not in _steps_taken
