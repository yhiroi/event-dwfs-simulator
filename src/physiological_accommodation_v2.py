"""Citation-grounded trajectory generator, not an online estimator.

Read et al., J Vision 22(9):4 (2022), Eq.9/10 and Appendix Eq.19:
https://doi.org/10.1167/jov.22.9.4
This is ONLY the fast linear no-change-prediction subsystem. The full paper's
slow adaptation, nonlinear proportional path and saturation are NOT reproduced.
It is a reference model, not a fit to a population or to this project's scores.

Optical microfluctuations are separate phenomenological disturbances. Their
frequency bands have literature support, but our spectra and RMS are engineering
choices. HFC is not asserted to originate exclusively in the crystalline lens.
"""
from dataclasses import dataclass

import numpy as np
from scipy.signal import cont2discrete, lfilter, ss2tf


@dataclass(frozen=True)
class ReadLinearParameters:
    """Nominal values from Read et al. Table 2; not population distributions."""
    plant_tau_s: float = .156
    fast_tau_s: float = 2.5
    fast_gain: float = 8.
    sensory_delay_s: float = .20
    motor_delay_s: float = .10
    rest_focus_D: float = 1.4

    @property
    def delay_s(self):
        return self.sensory_delay_s + self.motor_delay_s


def transfer(frequency_hz, params=ReadLinearParameters()):
    """Published reduced model H = PC exp(-s T)/(1+PC)."""
    s = 2j * np.pi * np.asarray(frequency_hz)
    return (params.fast_gain * np.exp(-s * params.delay_s) /
            ((1 + s * params.plant_tau_s) * (1 + s * params.fast_tau_s)
             + params.fast_gain))


def response(t, demand_D, params=ReadLinearParameters()):
    """Causal, exact ZOH discretization about the initial steady-state demand.

    Delayed input is sample-and-hold, never future-interpolated. Delay must be
    an integer number of samples to avoid silently changing the paper's value.
    States [controller increment, accommodation increment] have continuous
    dynamics, even when the demand is a step. Returned velocity/acceleration
    come from the differential equations, not differentiation of noisy output.
    """
    t, demand_D = np.asarray(t, float), np.asarray(demand_D, float)
    if t.ndim != 1 or len(t) < 2 or demand_D.shape != t.shape:
        raise ValueError('t and demand must be equal-length 1D arrays')
    if not np.all(np.isfinite(t)) or not np.all(np.isfinite(demand_D)):
        raise ValueError('nonfinite time or demand')
    dt = t[1] - t[0]
    if dt <= 0 or not np.allclose(np.diff(t), dt, rtol=1e-7, atol=1e-12):
        raise ValueError('uniform increasing time grid required')
    p = params
    if min(p.plant_tau_s, p.fast_tau_s, p.fast_gain) <= 0 or p.delay_s < 0:
        raise ValueError('positive time constants/gain and nonnegative delay required')
    n_delay = round(p.delay_s / dt)
    if not np.isclose(n_delay * dt, p.delay_s, atol=1e-10, rtol=0):
        raise ValueError('time grid must exactly represent sensorimotor delay')
    delayed = np.zeros_like(t)
    if n_delay == 0:
        delayed[:] = demand_D - demand_D[0]
    elif n_delay < len(t):
        delayed[n_delay:] = demand_D[:-n_delay] - demand_D[0]
    a = np.array([[-1/p.fast_tau_s, -p.fast_gain/p.fast_tau_s],
                  [1/p.plant_tau_s, -1/p.plant_tau_s]])
    b = np.array([[p.fast_gain/p.fast_tau_s], [0.]])
    ad, bd, _, _, _ = cont2discrete((a, b, np.eye(2), np.zeros((2, 1))), dt)
    num, den = ss2tf(ad, bd, np.eye(2), np.zeros((2, 1)))
    states = np.column_stack([lfilter(n, den, delayed) for n in num])
    derivative = states @ a.T + delayed[:, None] * b[:, 0]
    mean = p.rest_focus_D + p.fast_gain/(1+p.fast_gain)*(demand_D[0]-p.rest_focus_D)
    return dict(accommodation_mean_D=mean + states[:, 1],
                velocity_mean_D_s=derivative[:, 1],
                acceleration_mean_D_s2=(derivative[:, 0]-derivative[:, 1])/p.plant_tau_s,
                delayed_demand_D=demand_D[0]+delayed)


def spectral_component(t, seed, band_hz, ensemble_rms_D, count=32):
    """Smooth stationary Gaussian random Fourier mixture with analytic derivatives.

    E[x(t)^2] = rms^2; finite-record SD need not equal ensemble RMS. Independent
    random frequencies/phases replace the old two fixed tones. Uniform spectral
    weights, count, RMS and exact cutoffs are explicit modeling assumptions.
    No record-wise rescaling or fitted physiological distribution is used.
    """
    if ensemble_rms_D < 0 or count < 1 or not 0 < band_hz[0] < band_hz[1]:
        raise ValueError('invalid spectrum')
    rng = np.random.default_rng(seed)
    frequencies = rng.uniform(*band_hz, count)
    coefficients = rng.normal(0, ensemble_rms_D/np.sqrt(count), (count, 2))
    out = np.zeros((3, len(t)))
    for f, (cosine, sine) in zip(frequencies, coefficients):
        omega = 2*np.pi*f
        c, s = np.cos(omega*t), np.sin(omega*t)
        out[0] += cosine*c + sine*s
        out[1] += omega*(-cosine*s + sine*c)
        out[2] -= omega**2*(cosine*c + sine*s)
    return out


def simulate(t, demand_D, seed, lf_rms_D=.03, hf_rms_D=.02,
             baseline_M_D=0., j0_D=.1, j45_D=-.05):
    """Return distinct stimulus, controlled accommodation, optical fluctuation, M.

    M(t)=M(0)-[A_mean(t)-A_mean(0)]-[micro(t)-micro(0)]. This is an explicit
    synthetic correcting-refraction sign convention, not a hardware calibration.
    HFC/LFC are effective optical defocus, not certified ciliary-muscle states.
    There is no motion reset/freeze at a illumination/measurement boundary.
    """
    r = response(t, demand_D)
    lf = spectral_component(t, seed, (.05, .6), lf_rms_D)
    hf = spectral_component(t, seed+1, (1., 2.3), hf_rms_D)
    micro = lf + hf
    mean = r['accommodation_mean_D']
    m = baseline_M_D - (mean-mean[0]) - (micro[0]-micro[0, 0])
    r.update(t_s=np.asarray(t), stimulus_demand_D=np.asarray(demand_D),
             micro_lf_D=lf[0], micro_hf_D=hf[0], optical_micro_D=micro[0],
             effective_optical_accommodation_D=mean+micro[0],
             power_D=np.column_stack((m, np.full(len(t), j0_D), np.full(len(t), j45_D))),
             M_velocity_D_s=-r['velocity_mean_D_s']-micro[1],
             M_acceleration_D_s2=-r['acceleration_mean_D_s2']-micro[2])
    return r
