#!/usr/bin/env python3
"""Laser wakefield acceleration in 2D with an external electron bunch: plain PICMI, for any code.

    python picmi2osiris.py examples/lwfa_2d.py -o os-stdin --nodes 4,1
"""
from pywarpx import picmi  # or fbpic, or picmi2osiris: the converter takes any of them

c = picmi.constants.c
wavelength = 0.8e-6
plasma_density = 3.0e24                 # [m^-3]
kp = (plasma_density * picmi.constants.q_e**2 / picmi.constants.ep0 / picmi.constants.m_e)**0.5 / c

grid = picmi.Cartesian2DGrid(           # x (transverse) and z (propagation)
    number_of_cells=[128, 1000], lower_bound=[-16e-6, -22e-6], upper_bound=[16e-6, 3e-6],
    lower_boundary_conditions=["open", "open"], upper_boundary_conditions=["open", "open"],
    moving_window_velocity=[0., c])
solver = picmi.ElectromagneticSolver(
    grid=grid, method="CKC", cfl=1., source_smoother=picmi.BinomialSmoother(n_pass=[1, 1], compensation=[True, True]))

laser = picmi.GaussianLaser(
    wavelength=wavelength, waist=6e-6, duration=10e-15, a0=1.5, propagation_direction=[0, 0, 1], polarization_direction=[0, 1, 0],
    centroid_position=[0, 0, -6e-6], focal_position=[0, 0, 30e-6])

plasma = picmi.Species(
    particle_type="electron", name="electrons", initial_distribution=picmi.AnalyticDistribution(
        density_expression="n0*(1 + r2/(w**2*kpw))*(if(z < ramp, 0.5*(1-cos(pi*z/ramp)), 1))".replace("r2", "x**2"),
        n0=plasma_density, w=6e-6, kpw=(kp * 6e-6)**2 / 4, ramp=20e-6, lower_bound=[-14e-6, None, 0.],
        upper_bound=[14e-6, None, None], fill_in=True))
bunch = picmi.Species(
    particle_type="electron", name="bunch", initial_distribution=picmi.GaussianBunchDistribution(
        n_physical_particles=2e6, rms_bunch_size=[0.5e-6, 0.5e-6, 0.7e-6], rms_velocity=[0.2 * c, 0.2 * c, 1. * c],
        centroid_position=[0., 0., -15e-6], centroid_velocity=[0., 0., 200. * c]))

sim = picmi.Simulation(solver=solver, max_time=3.0e-13, particle_shape="quadratic", warpx_current_deposition_algo="esirkepov")
sim.add_laser(laser, injection_method=picmi.LaserAntenna(position=[0., 0., 2e-6], normal_vector=[0., 0., 1.]))
sim.add_species(plasma, layout=picmi.GriddedLayout(grid=grid, n_macroparticles_per_cell=[2, 2]))
sim.add_species(bunch, layout=picmi.PseudoRandomLayout(grid=grid, n_macroparticles=20000))
sim.add_diagnostic(picmi.FieldDiagnostic(name="fields", grid=grid, period=1000, data_list=["E", "rho_electrons", "rho_bunch"]))
sim.add_diagnostic(picmi.ParticleDiagnostic(name="bunch", period=1000, species=[bunch]))
sim.run()
