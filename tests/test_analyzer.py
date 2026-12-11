"""Tests for the MoltenSaltAnalyzer class and the center-of-mass constraint of the simulator."""

# pylint: disable=redefined-outer-name
# pylint: disable=protected-access
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from ase import units
from ase.build import bulk
from ase.calculators.emt import EMT
from ase.constraints import FixCom
from ase.md.nose_hoover_chain import NoseHooverChainNVT
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution, Stationary

import moltensaltcalc as msc
from moltensaltcalc.simulator import _FixCom

BASE = Path(__file__).parent
EQ_FRAC = 0.6


# =========================================================
# Fixtures
# =========================================================


@pytest.fixture
def analyzer():
    """Create a lightweight analyzer instance."""
    return msc.MoltenSaltAnalyzer(
        traj_files_npt=[
            BASE / "test_analyzer_trajectories" / "npt_NaCl_1100K.traj",
            BASE / "test_analyzer_trajectories" / "npt_NaCl_1150K.traj",
            BASE / "test_analyzer_trajectories" / "npt_NaCl_1200K.traj",
        ],
        traj_files_nvt=[
            BASE / "test_analyzer_trajectories" / "nvt_NaCl_1100K.traj",
            BASE / "test_analyzer_trajectories" / "nvt_NaCl_1150K.traj",
            BASE / "test_analyzer_trajectories" / "nvt_NaCl_1200K.traj",
        ],
        temperatures_npt=[1100, 1150, 1200],
        temperatures_nvt=[1100, 1150, 1200],
        ids_npt=["npt_NaCl_1100K", "npt_NaCl_1150K", "npt_NaCl_1200K"],
        ids_nvt=["nvt_NaCl_1100K", "nvt_NaCl_1150K", "nvt_NaCl_1200K"],
    )


def run(constraint, steps=30):
    """Run a short Nose-Hoover chain NVT simulation of rattled bulk Cu.

    Args:
        constraint (ase.constraints.FixConstraint): Constraint applied to the atoms.
        steps (int, optional): Number of MD steps. Defaults to 30.

    Returns:
        tuple[ase.Atoms, int]: Final atoms and the number of model evaluations
            performed during the run.
    """
    atoms = bulk("Cu", cubic=True).repeat(3)
    atoms.rattle(0.05, seed=1)
    atoms.calc = EMT()
    np.random.seed(3)
    MaxwellBoltzmannDistribution(atoms, temperature_K=300)
    Stationary(atoms)
    atoms.set_constraint(constraint)
    dyn = NoseHooverChainNVT(atoms, timestep=1 * units.fs, temperature_K=300, tdamp=100 * units.fs)
    with patch.object(EMT, "calculate", autospec=True, side_effect=EMT.calculate) as spy:
        dyn.run(steps)
    return atoms, spy.call_count


# =========================================================
# Basic functionality tests
# =========================================================


def test_select_trajectory_preference(analyzer):
    """Test that a the preferred trajectory is selected."""
    traj, _ = analyzer._select_trajectory("npt", T=1100)
    assert traj is analyzer.trajs_npt[0]

    traj, _ = analyzer._select_trajectory("nvt", T=1100)
    assert traj is analyzer.trajs_nvt[0]


def test_select_trajectory_only_nvt():
    """Test that the fallback on the other trajectory is used when the preferred is not available."""
    ana = msc.MoltenSaltAnalyzer(
        traj_files_npt=[BASE / "test_analyzer_trajectories" / "npt_NaCl_1200K.traj"],
        traj_files_nvt=[BASE / "test_analyzer_trajectories" / "nvt_NaCl_1100K.traj"],
        temperatures_npt=[1200],
        temperatures_nvt=[1100],
    )
    traj, _ = ana._select_trajectory("npt", T=1100)
    assert traj is ana.trajs_nvt[0]  # type: ignore


def test_init_string_input():
    """Test that paths can be provided as strings."""
    ana = msc.MoltenSaltAnalyzer(
        traj_files_npt=str(BASE / "test_analyzer_trajectories" / "npt_NaCl_1100K.traj"),
        traj_files_nvt=str(BASE / "test_analyzer_trajectories" / "nvt_NaCl_1100K.traj"),
        temperatures_npt=[1100],
        temperatures_nvt=[1100],
    )
    assert len(ana.trajs_npt) == 1  # type: ignore
    assert len(ana.trajs_nvt) == 1  # type: ignore


def test_get_eq_indices():
    """Test that the equilibrium times are correctly extracted."""
    ana = msc.MoltenSaltAnalyzer()
    times = np.array([0, 10, 20, 30, 40])
    idx = ana._get_eq_indices(0.5, times)
    assert np.array_equal(idx, np.array([2, 3, 4]))


def test_trajectory_without_time_fs():
    """Test that for a trajectory without time_fs in the info dict, the default timestep is set and can be changed."""
    with pytest.warns(UserWarning) as ws:
        ana = msc.MoltenSaltAnalyzer(
            traj_files_npt=[BASE / "test_analyzer_trajectories" / "npt_NaCl_1100K_no_time_fs.traj"],
            temperatures_npt=[1100],
        )
    assert any("WARNING: No time_fs found in" in str(w.message) for w in ws)
    assert np.allclose(ana.timestep_fs, np.diff(ana.times_fs_npt))  # type: ignore
    ana.recompute_times(timestep_fs=5.0)
    assert np.isclose(ana.timestep_fs, 5.0)
    assert np.allclose(ana.timestep_fs, np.diff(ana.times_fs_npt))  # type: ignore


def test_compute_temperature_vs_time(analyzer):
    """Test that the computed temperature vs. time is correct."""
    temperatures, times = analyzer.compute_temperature_vs_time(T=1100, eq_fraction=EQ_FRAC)
    assert isinstance(temperatures, np.ndarray), "Temperatures is not a numpy array"
    assert isinstance(times, np.ndarray), "Times is not a numpy array"
    assert len(temperatures) == len(times), "Length of temperatures and times do not match"
    temperatures_ref, times_ref = np.array([1075.03787606, 1087.58775654, 1021.26207237]), np.array([3, 4, 5])
    assert np.allclose(temperatures, temperatures_ref, atol=1e-5), (
        f"Temperatures is {temperatures} instead of {temperatures_ref}"
    )
    assert np.allclose(times, times_ref, atol=1e-5), f"Times is {times} instead of {times_ref}"


def test_compute_density_vs_time(analyzer):
    """Test that the computed density vs. time is correct."""
    densities, times = analyzer.compute_density_vs_time(T=1100)
    assert isinstance(densities, np.ndarray), "Densities is not a numpy array"
    assert isinstance(times, np.ndarray), "Times is not a numpy array"
    assert len(densities) == len(times), "Length of densities and times do not match"
    ini_density, ini_density_ref = densities[0], 1.54200
    assert np.isclose(ini_density, ini_density_ref, atol=1e-5), (
        f"Initial density is {ini_density:.5f} instead of {ini_density_ref:.5f}"
    )
    final_density, final_density_ref = densities[-1], 1.50515
    assert np.isclose(final_density, final_density_ref, atol=1e-5), (
        f"Final density is {final_density:.5f} instead of {final_density_ref:.5f}"
    )
    ini_time, ini_time_ref = times[0], 0.0
    assert np.isclose(ini_time, ini_time_ref, atol=1e-5), (
        f"Initial time is {ini_time:.5f} instead of {ini_time_ref:.5f}"
    )
    final_time, final_time_ref = times[-1], 100.0
    assert np.isclose(final_time, final_time_ref, atol=1e-5), (
        f"Final time is {final_time:.5f} instead of {final_time_ref:.5f}"
    )


def test_compute_eq_density(analyzer):
    """Test that the equilibrium density is computed correctly."""
    eq_density = analyzer.compute_eq_density(T=1100, eq_fraction=EQ_FRAC)
    assert isinstance(eq_density, float), "Equilibrium density is not a float"
    eq_density_ref = 1.52253
    assert np.isclose(eq_density, eq_density_ref, atol=1e-5), (
        f"Equilibrium density is {eq_density:.5f} instead of {eq_density_ref:.5f}"
    )


def test_compute_thermal_expansion(analyzer):
    """Test that the thermal expansion is computed correctly."""
    thermal_expansion = analyzer.compute_thermal_expansion(eq_fraction=EQ_FRAC, ids=analyzer.ids_npt)
    assert isinstance(thermal_expansion, dict), "Thermal expansion results are not returned as a dictionary"
    assert "thermal_expansion" in thermal_expansion, (
        "Thermal expansion results do not contain the key 'thermal_expansion'"
    )
    thm_exp_coeff, thm_exp_coeff_ref = thermal_expansion["thermal_expansion"], 0.00027
    assert np.isclose(thm_exp_coeff, thm_exp_coeff_ref, atol=1e-5), (
        f"Thermal expansion coefficient is {thm_exp_coeff:.5f} instead of {thm_exp_coeff_ref:.5f}"
    )


def test_compute_heat_capacity_cp(analyzer):
    """Test that the heat capacity at constant pressure is computed correctly."""
    heat_capacity = analyzer.compute_heat_capacity_cp(T=1175, ids=analyzer.ids_npt, eq_fraction=EQ_FRAC)
    assert isinstance(heat_capacity, float), "Heat capacity is not a float"
    heat_capacity_ref = 1.65877
    assert np.isclose(heat_capacity, heat_capacity_ref, atol=1e-5), (
        f"Heat capacity is {heat_capacity:.5f} instead of {heat_capacity_ref:.5f}"
    )


def test_compute_heat_capacity_cv(analyzer):
    """Test that the heat capacity at constant volume is computed correctly."""
    heat_capacity = analyzer.compute_heat_capacity_cv(T=1200, eq_fraction=EQ_FRAC)
    assert isinstance(heat_capacity, float), "Heat capacity is not a float"
    heat_capacity_ref = 0.00023
    assert np.isclose(heat_capacity, heat_capacity_ref, atol=1e-5), (
        f"Heat capacity is {heat_capacity:.5f} instead of {heat_capacity_ref:.5f}"
    )


def test_compute_diffusion_coefficient_arr_fit(analyzer):
    """Test that the diffusion coefficient is computed correctly."""
    diff_coeffs = []
    temps = [1100, 1150, 1200]
    for T in temps:
        diffusion_coeff = analyzer.compute_diffusion_coefficient(T=T, eq_fraction=1.0, fit_min_fs=0)
        diff_coeffs.append(diffusion_coeff["Na"])
        if T == 1100:
            assert isinstance(diffusion_coeff, dict), f"Diffusion coefficient is not a dict for T = {T} K"
            diffusion_coeffs_ref = {"Na": 0.00109, "Cl": 0.00092}
            for symbol, diff_coeff in diffusion_coeff.items():
                assert np.isclose(diff_coeff, diffusion_coeffs_ref[symbol], atol=1e-5), (
                    f"Diffusion coefficient at {T} K for {symbol} is {diff_coeff:.5f} instead of {diffusion_coeffs_ref[symbol]:.5f}"
                )

    arr_fit = analyzer.fit_arrhenius(temperatures=temps, diffusion_coeffs=diff_coeffs)
    assert isinstance(arr_fit, dict), "Arrhenius fit results are not returned as a dictionary"
    assert "Ea" in arr_fit, "Arrhenius fit results do not contain the key 'Ea'"
    Ea, ref = arr_fit["Ea"], 22647.316935701216
    assert np.isclose(Ea, ref, atol=1e-1), f"Activation energy is {Ea:.1f} instead of {ref:.1f}"


def test_compute_rdf(analyzer):
    """Test that the radial distribution function is computed correctly."""
    nbins = 5
    pair = (11, "Na")
    rdf_data = analyzer.compute_rdf(
        max_num_frames=3,
        rmax=5.0,
        nbins=nbins,
        pairs=[pair],
        T=1200,
        cell_constraints=[(-np.inf, np.inf) for _ in range(3)],
    )
    assert isinstance(rdf_data, dict), "Radial distribution function results are not returned as a dictionary"
    assert pair in rdf_data, f"Radial distribution function results do not contain the key '{pair}'"
    (distances, avg_rdf, std_rdf), distances_ref, avg_rdf_ref, std_rdf_ref = (
        rdf_data[pair],
        [0.5, 1.5, 2.5, 3.5, 4.5],
        [0.0, 0.0, 0.01664065, 1.17638912, 1.66206463],
        [0.0, 0.0, 0.0, 0.01611298, 0.01710353],
    )
    assert isinstance(distances, np.ndarray), "Distances are not a numpy array"
    assert isinstance(avg_rdf, np.ndarray), "Average RDF is not a numpy array"
    assert len(distances) == len(avg_rdf), (
        f"Length of distances ({len(distances)}) and RDF ({len(avg_rdf)}) do not match"
    )
    assert len(distances) == nbins, (
        f"Length of distances ({len(distances)}) and set number of bins ({nbins}) do not match"
    )
    assert np.allclose(distances, distances_ref, atol=1e-5), f"Distances are {distances} instead of {distances_ref}"
    assert np.allclose(avg_rdf, avg_rdf_ref, atol=1e-5), f"Average RDF is {avg_rdf} instead of {avg_rdf_ref}"
    assert np.allclose(std_rdf, std_rdf_ref, atol=1e-5), (
        f"Standard deviation of the RDF is {std_rdf} instead of {std_rdf_ref}"
    )


def test_rdf_auto_pairs_multiprocessing(analyzer):
    """Test that the multiprocessing for RDF computation doesn't crash."""
    rdf = analyzer.compute_rdf(T=1100, max_num_frames=2, nbins=2, rmax=2.0, n_workers=2)
    assert isinstance(rdf, dict)
    rdf_keys, rdf_keys_ref = (
        set(rdf.keys()),
        {("Na", "Na"), ("Na", "Cl"), ("Cl", "Cl")},
    )
    assert rdf_keys == rdf_keys_ref, f"RDF auto-pairs {rdf_keys} do not match expected {rdf_keys_ref}"


def test_autocorr_fft_known_signal(analyzer):
    """Test that the autocorrelation function is computed correctly."""
    x = np.array([1.0, 2.0, 3.0])
    ac = analyzer._autocorr_fft(x, nmax=3)
    expected = np.array([14 / 3, 4.0, 3.0])
    assert np.allclose(ac, expected), f"Autocorrelation function is {ac} instead of {expected}"


def test_compute_viscosity(analyzer):
    """Test that the shear viscosity is computed correctly."""
    tmax_fs = [40, 60, 80]
    viscosity = analyzer.compute_viscosity(T=1200, tmax_fs=tmax_fs, eq_fraction=1.0)
    assert isinstance(viscosity, tuple), "Viscosity results are not returned as a tuple"
    assert len(viscosity) == 2, "Viscosity results do are not of expected length 2"
    eta, eta_ref = viscosity[0], [1.49408632e-04, 9.24734496e-05, -3.76017491e-05]
    assert np.allclose(eta, eta_ref, atol=1e-5), f"Viscosity is {eta} instead of {eta_ref}"
    (autocorrelation, times), autocorrelation_ref, times_ref = (
        viscosity[1],
        [6.78166120e-07, 4.15856007e-07, -5.36254178e-08, -5.01309146e-07, -7.66504895e-07],
        [0.0, 20.0, 40.0, 60.0, 80.0],
    )
    assert np.allclose(autocorrelation, autocorrelation_ref, atol=1e-5), (
        f"Autocorrelation function is {autocorrelation} instead of {autocorrelation_ref}"
    )
    assert np.allclose(times, times_ref, atol=1e-5), f"Autocorrelation times are {times} instead of {times_ref}"
    res = analyzer.viscosity_vs_tmax_find_plateau(
        tmax_fs_list=tmax_fs, eta_Pa_s_list=eta, min_window_size_fs=40, slope_threshold=1e-5
    )
    eta_mean, eta_mean_ref = res[0], 6.809344412561431e-05
    eta_std, eta_std_ref = res[1], 9.585931955734695e-05
    plateau_t, plateau_t_ref = res[2], [40.0, 60.0, 80.0]
    assert len(plateau_t) == len(plateau_t_ref), (
        f"Plateau times length is {len(plateau_t)} instead of {len(plateau_t_ref)}"
    )
    assert np.allclose(plateau_t, plateau_t_ref), f"Plateau times are {plateau_t} instead of {plateau_t_ref}"
    assert np.isclose(eta_mean, eta_mean_ref), f"Plateau mean is {eta_mean} instead of {eta_mean_ref}"
    assert np.isclose(eta_std, eta_std_ref), f"Plateau std is {eta_std} instead of {eta_std_ref}"


def test_one_force_evaluation_per_step():
    """_FixCom allows at most one model evaluation per step.

    The 30 steps need 31 evaluations (initial plus one per step); one extra is tolerated.
    """
    _, n_calls = run(_FixCom())
    assert n_calls <= 31 + 1


def test_same_trajectory_as_fixcom():
    """_FixCom reproduces the trajectory obtained with ASE's FixCom.

    Final positions and momenta must agree to within 1e-8.
    """
    old, _ = run(FixCom())
    new, _ = run(_FixCom())
    assert np.abs(old.get_positions() - new.get_positions()).max() < 1e-8
    assert np.abs(old.get_momenta() - new.get_momenta()).max() < 1e-8


# =========================================================
# Error handling tests
# =========================================================


def test_init_missing_traj_file():
    """Test that a warning is raised when a trajectory file doesn't exist."""
    with pytest.warns(UserWarning) as ws:
        analyzer = msc.MoltenSaltAnalyzer(
            traj_files_npt=[
                BASE / "test_analyzer_trajectories" / "npt_NaCl_1100K.traj",
                BASE / "test_analyzer_trajectories" / "nonexistent.traj",
            ],
            temperatures_npt=[1100, 1],
            n_workers_load_traj=1,
        )
    assert len(analyzer.trajs_npt) == 1, "Trajectory file that exists was not loaded"  # type: ignore
    assert any("Trajectory file" in str(w.message) and "nonexistent.traj" in str(w.message) for w in ws)


def test_invalid_traj_file():
    """Test that a warning is raised when a trajectory file is invalid."""
    with pytest.warns(UserWarning) as ws:
        analyzer = msc.MoltenSaltAnalyzer(
            traj_files_npt=[
                BASE / "test_analyzer_trajectories" / "npt_NaCl_1100K.traj",
                BASE / "test_analyzer_trajectories" / "invalid.traj",
            ],
            temperatures_npt=[1100, 1],
            n_workers_load_traj=1,
        )
    assert len(analyzer.trajs_npt) == 1, "Trajectory file that is valid was not loaded"  # type: ignore
    assert any("Error loading trajectory file" in str(w.message) and "invalid.traj" in str(w.message) for w in ws)


def test_invalid_temperature(analyzer):
    """Test that an error is raised when a temperature was not provided during init."""
    with pytest.raises(ValueError) as e:
        analyzer.compute_diffusion_coefficient(T=1000)
    assert "not found in any trajectories" in str(e.value)


def test_init_mismatched_lengths():
    """Test that an error is raised when the number of trajectory files and temperatures don't match."""
    with pytest.raises(ValueError) as e:
        msc.MoltenSaltAnalyzer(
            traj_files_npt=["a.traj", "b.traj"],
            temperatures_npt=[1100],
        )
    assert "Number of NPT trajectory files and temperatures_npt must match" in str(e.value)


def test_init_missing_temperatures():
    """Test that an error is raised when no temperatures were provided during init."""
    with pytest.raises(ValueError) as e:
        msc.MoltenSaltAnalyzer(traj_files_npt=["a.traj"])
    assert "Number of NPT trajectory files and temperatures_npt must match" in str(e.value)


def test_select_no_trajectory():
    """Test that an error is raised when a trajectory file is attempted to be selected but none were initialized."""
    ana = msc.MoltenSaltAnalyzer()
    with pytest.raises(ValueError) as e:
        ana._select_trajectory("npt", T=1100)
    assert "No trajectory files provided" in str(e.value)


def test_eq_density_invalid_fraction(analyzer):
    """Test that the equilibrium fraction is checked for validity."""
    with pytest.raises(ValueError) as e:
        analyzer.compute_eq_density(T=1100, eq_fraction=1.5)
    assert "eq_fraction must be between 0 and 1." in str(e.value)


def test_invalid_thm_expansion(analyzer, monkeypatch):
    """Test that an error is raised when the thermal expansion is computed with insufficient data."""
    monkeypatch.setattr(analyzer, "trajs_npt", analyzer.trajs_nvt[:1])
    with pytest.raises(ValueError) as e:
        analyzer.compute_thermal_expansion(eq_fraction=0.1)
    assert "At least two NPT trajectory files are required" in str(e.value)
    monkeypatch.setattr(analyzer, "temperatures_npt", None)
    with pytest.raises(ValueError) as e:
        analyzer.compute_thermal_expansion(eq_fraction=0.1)
    assert "No NPT temperatures provided" in str(e.value)
    monkeypatch.setattr(analyzer, "trajs_npt", None)
    with pytest.raises(ValueError) as e:
        analyzer.compute_thermal_expansion(eq_fraction=0.1)
    assert "No NPT trajectory files provided" in str(e.value)
    with pytest.raises(ValueError) as e:
        analyzer.compute_thermal_expansion(ids=["nonexistent_id"])
    assert "The ids: ['nonexistent_id'] are not available in the initialized NPT trajectories." in str(e.value)


def test_rdf_no_pairs(analyzer):
    """Test that an error is raised when the RDF is computed but no pairs are specified."""
    with pytest.raises(ValueError) as e:
        analyzer.compute_rdf(T=1100, max_num_frames=2, nbins=2, rmax=2.0, pairs=[])
    assert "No pairs specified" in str(e.value)


def test_viscosity_nonconstant_timestep():
    """Test that an error is raised when trying to compute the viscosity from a trajectory with a non-constant timestep."""
    ana = msc.MoltenSaltAnalyzer(
        traj_files_nvt=[
            BASE / "test_analyzer_trajectories" / "nvt_NaCl_1200K_nonconstant_timestep.traj",
        ],
        temperatures_nvt=[1200],
    )
    with pytest.raises(ValueError) as e:
        ana.compute_viscosity(T=1200, eq_fraction=1.0)
    assert "The timestep between the frames is not constant" in str(e.value)
