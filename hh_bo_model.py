# coding: utf-8
import numpy as np
import matplotlib.pyplot as plt
import random
import time
from skopt import gp_minimize
from skopt.space import Real, Categorical
from skopt.utils import use_named_args
from skopt.sampler import Lhs
import brian2 as b2
from brian2 import (ms, mV, umetre, ufarad, siemens, nA, Hz, second, cm, msiemens,
                    NeuronGroup, StateMonitor, TimedArray, start_scope, defaultclock,
                    exprel, run)


# =============================================================================
# 1. Parameter Settings
# =============================================================================
class Config:
    """A class to manage all experiment parameters."""
    SEED = 42
    SIMULATION_DT = 0.01 * ms
    SIMULATION_DURATION = 200 * ms
    PULSE_START_TIME = 150 * ms
    AP_THRESHOLD = -55 * mV
    INTER_PHASE_GAP = 0.1 * ms

    # Hodgkin-Huxley model parameters
    AREA = 20000 * umetre**2
    CM = 1 * ufarad * cm**-2 * AREA
    GL = 5e-5 * siemens * cm**-2 * AREA
    EL = -65 * mV
    EK = -90 * mV
    ENA = 50 * mV
    G_NA = 100 * msiemens * cm**-2 * AREA
    G_KD = 30 * msiemens * cm**-2 * AREA

    # Bayesian iteration numbers
    N_INITIAL_POINTS = 20
    N_CALLS = 30

def set_seeds(seed_value: int):
    """Fix all random seeds to ensure experiment reproducibility."""
    random.seed(seed_value)
    np.random.seed(seed_value)

# =============================================================================
# 2. Waveform Generation and Simulation
# =============================================================================
def create_waveform(phase_width, pulse_amplitude, pulse_shape, sin_frequency, dt_value):
    pos_phase_len = int(phase_width / dt_value)
    if pos_phase_len == 0:
        return np.array([]) * nA

    waveform = np.zeros(pos_phase_len) * nA
    t_arr = np.linspace(0, float(phase_width/second), pos_phase_len)

    if pulse_shape == 'square':
        waveform[:] = pulse_amplitude
    elif pulse_shape == 'gaussian_sin':
        center = phase_width / 2
        sigma = phase_width / 4
        freq_in_hz = float(sin_frequency / Hz)
        for i in range(pos_phase_len):
            t_point = i * dt_value
            gauss_comp = np.exp(-((t_point - center)**2) / (2 * sigma**2))
            sin_comp = np.sin(2 * np.pi * freq_in_hz * t_arr[i])
            waveform[i] = (pulse_amplitude / 2) * gauss_comp + (pulse_amplitude / 2) * sin_comp
    return waveform

def create_biphasic_pulse(params, config):
    dt_value = config.SIMULATION_DT
    num_steps = int(config.SIMULATION_DURATION / dt_value)
    stim = np.zeros(num_steps) * nA

    start_idx = int(config.PULSE_START_TIME / dt_value)
    phase_width = params['pulse_width'] / 2
    phase_width_steps = int(phase_width / dt_value)
    gap_steps = int(config.INTER_PHASE_GAP / dt_value)

    pos_waveform = create_waveform(phase_width, params['pulse_amplitude'], params['pulse_shape'], params['sin_frequency'], dt_value)

    p1_end = start_idx + phase_width_steps
    p2_start = p1_end + gap_steps
    p2_end = p2_start + phase_width_steps

    if p2_end > num_steps:
        return stim

    stim[start_idx : p1_end] = pos_waveform
    stim[p2_start : p2_end] = -pos_waveform

    return stim

def run_simulation(params, config):
    start_scope()
    eqs = '''
    dv/dt = (gl*(El-v) + g_na*m**3*h*(ENa-v) + g_kd*n**4*(EK-v) + I)/Cm : volt
    dm/dt = 0.1/mV * 10*mV/exprel(-(v+40*mV)/(10*mV))/ms * (1-m) - 4*exp(-(v+65*mV)/(18*mV))/ms * m : 1
    dn/dt = 0.01/mV * 10*mV/exprel(-(v+55*mV)/(10*mV))/ms * (1-n) - 0.125*exp(-(v+65*mV)/(80*mV))/ms * n : 1
    dh/dt = 0.07*exp(-(v+65*mV)/(20*mV))/ms * (1-h) - 1/(exp(-(v+35*mV)/(10*mV))+1)/ms * h : 1
    I : amp
    '''
    stim_waveform = create_biphasic_pulse(params, config)
    total_charge = np.sum(np.abs(stim_waveform)) * config.SIMULATION_DT
    I_stim = TimedArray(stim_waveform, dt=config.SIMULATION_DT)
    neuron_eqs = eqs.replace('I : amp', 'I = I_stim(t) : amp')
    neuron = NeuronGroup(1, neuron_eqs, method='exponential_euler',
                         namespace={'gl': config.GL, 'El': config.EL, 'g_na': config.G_NA,
                                    'ENa': config.ENA, 'g_kd': config.G_KD, 'EK': config.EK, 'Cm': config.CM})

    neuron.v = config.EL
    neuron.m, neuron.h, neuron.n = 0.0529, 0.5961, 0.3177
    monitor = StateMonitor(neuron, ['v', 'I'], record=0)
    run(config.SIMULATION_DURATION)
    ap_occurred = np.max(monitor.v[0]) > config.AP_THRESHOLD
    return {"ap_occurred": ap_occurred, "total_charge": total_charge, "v": monitor.v[0], "t": monitor.t, "i": monitor.I[0]}


# =============================================================================
# 3. Bayesian Optimization Execution
# =============================================================================
def objective_function(params, config):
    params_with_units = {
        'pulse_amplitude': params['pulse_amplitude'] * nA,
        'pulse_width': params['pulse_width'] * ms,
        'pulse_shape': params['pulse_shape'],
        'sin_frequency': params.get('sin_frequency', 10.0) * Hz,
    }
    result = run_simulation(params_with_units, config)
    if not result["ap_occurred"]:
        return 1000
    return float(result["total_charge"] / (nA*ms))

def optimize_waveform(config_obj, space, waveform_name):
    print(f"--- Starting Bayesian Optimization ({waveform_name}) ---")
    start_time = time.time()
    lhs_sampler = Lhs(lhs_type="classic", criterion=None)
    initial_points = lhs_sampler.generate(space, config_obj.N_INITIAL_POINTS)

    @use_named_args(space)
    def wrapped_objective(**params):
        return objective_function(params, config_obj)

    result = gp_minimize(
        func=wrapped_objective,
        dimensions=space,
        x0=initial_points,
        n_calls=config_obj.N_CALLS,
        random_state=config_obj.SEED,
        acq_func="LCB",
        kappa=10.0
    )
    end_time = time.time()
    print(f"--- Optimization Complete ({waveform_name}, {end_time - start_time:.2f} seconds) ---")
    best_params = {dim.name: value for dim, value in zip(space, result.x)}
    best_params['total_charge'] = result.fun
    return best_params

# =============================================================================
# 4. Main Process
# =============================================================================
if __name__ == "__main__":
    main_config = Config()
    set_seeds(main_config.SEED)

    space_gauss_sin = [
        Real(0.0, 20.0, name='pulse_amplitude'),
        Real(0.0, 15.0, name='pulse_width'),
        Categorical(['gaussian_sin'], name='pulse_shape'),
        Real(0.0, 1000.0, name='sin_frequency'),
    ]
    best_params_gs = optimize_waveform(main_config, space_gauss_sin, 'Additive Gaussian-Sine')

    space_square = [
        Real(0.0, 20.0, name='pulse_amplitude'),
        Real(0.0, 15.0, name='pulse_width'),
        Categorical(['square'], name='pulse_shape'),
    ]
    best_params_sq = optimize_waveform(main_config, space_square, 'Square Wave')

    print(f"\nGaussian-Sine charge: {best_params_gs['total_charge']:.4f} nA·ms")
    print(f"Square wave charge: {best_params_sq['total_charge']:.4f} nA·ms")
