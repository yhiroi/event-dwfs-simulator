"""Teacher-independent scalar wave optics and an explicitly uncalibrated DVS model.

Coordinates are metres in an equivalent single-pass diffuser plane, y increases down.
M/J0/J45 describe W=-[M(x²+y²)+J0(x²-y²)+2J45xy]/2, in metres.
This is NOT a calibrated model of the ocular double-pass relay or SilkyEvCam.
No SEA-RAFT, real images, per-frame normalization, or circular displacement mask.
"""
from dataclasses import asdict, dataclass
import math
import numpy as np
import torch
from torch.nn import functional as F


@dataclass(frozen=True)
class OpticsConfig:
    size: int = 128
    oversample: int = 4
    padding: int = 2
    fov_m: float = 2.88e-3
    distance_m: float = 5.15e-3
    wavelength_m: float = 625e-9
    spectral_sigma_m: float = 8e-9
    source_sigma_rad: float = 0.0005
    modes: int = 4
    aperture_radius_m: float = 2.35e-3
    aperture_edge_m: float = 0.12e-3
    scatter_fwhm_deg: float = 0.5
    correlation_m: float = 40e-6
    phase_terms: int = 96

    def __post_init__(self):
        if min(self.size, self.oversample, self.padding, self.modes, self.phase_terms) < 1:
            raise ValueError("Invalid grid or mode count")
        if min(self.fov_m, self.distance_m, self.wavelength_m, self.correlation_m) <= 0:
            raise ValueError("Lengths must be positive")
        if self.aperture_radius_m + self.aperture_edge_m >= self.fov_m*self.padding/2:
            raise ValueError("Pupil must fit inside the padded simulation field")


def wavefront(x, y, power, tilt=(0.0, 0.0)):
    """Unnormalised quadratic OPD; power in inverse metres (diopters)."""
    m, j0, j45 = power
    return -0.5*(m*(x*x+y*y)+j0*(x*x-y*y)+2*j45*x*y)+tilt[0]*x+tilt[1]*y


def power_to_zernike(power, radius_m):
    """Orthonormal Z20, Z2-2, Z22 coefficients (metres); piston gauge omitted."""
    m, j0, j45 = np.asarray(power)
    return np.array([-m*radius_m**2/(4*np.sqrt(3)),
                     -j45*radius_m**2/(2*np.sqrt(6)),
                     -j0*radius_m**2/(2*np.sqrt(6))])


def propagate(field, pitch_m, distance_m, wavelength_m):
    """Angular spectrum; evanescent frequencies removed. Test padding convergence."""
    n = field.shape[-1]
    freq = torch.fft.fftfreq(n, pitch_m, device=field.device, dtype=field.real.dtype)
    fy, fx = torch.meshgrid(freq, freq, indexing="ij")
    q = (wavelength_m*fx)**2+(wavelength_m*fy)**2
    radicand = 1-q
    # Removing the spatially constant phase improves float32 numerical accuracy.
    root = torch.sqrt(radicand.clamp_min(0))
    phase = (2*math.pi*distance_m/wavelength_m)*(-q/(root+1))
    transfer = torch.exp(1j*phase)*(radicand >= 0)
    return torch.fft.ifft2(torch.fft.fft2(field)*transfer)


class WaveOptics:
    def __init__(self, config=OpticsConfig(), seed=0, device="cuda", dtype=torch.float32):
        self.config, self.seed, self.device = config, seed, device
        c = config
        self.pitch = c.fov_m/(c.size*c.oversample)
        n = c.size*c.oversample*c.padding
        coords = (torch.arange(n, device=device, dtype=dtype)-(n-1)/2)*self.pitch
        self.y, self.x = torch.meshgrid(coords, coords, indexing="ij")
        radius = torch.hypot(self.x, self.y)
        edge = ((radius-c.aperture_radius_m)/c.aperture_edge_m).clamp(0, 1)
        self.pupil = 0.5*(1+torch.cos(math.pi*edge))
        self.opd, self.gradient = self._phase_screen(seed)
        rng = np.random.default_rng(seed+800000)
        # Fixed independent source/spectral samples within each sequence, no flicker.
        self.modes = [(c.wavelength_m+c.spectral_sigma_m*rng.normal(),
                       *rng.normal(0, c.source_sigma_rad, 2)) for _ in range(c.modes)]
        self.transfers = []
        freq = torch.fft.fftfreq(n, self.pitch, device=device, dtype=dtype)
        fy, fx = torch.meshgrid(freq, freq, indexing="ij")
        for wl, _, _ in self.modes:
            q = (wl*fx)**2+(wl*fy)**2
            radicand = 1-q
            phase = 2*math.pi*c.distance_m/wl*(-q/(torch.sqrt(radicand.clamp_min(0))+1))
            self.transfers.append(torch.exp(1j*phase)*(radicand >= 0))

    def _phase_screen(self, seed):
        """Continuous Fourier ensemble; same realization at different grid spacings.

        A Gaussian frequency distribution gives a Gaussian covariance in expectation.
        FWHM constrains RMS gradient under a Gaussian-angle approximation; it does
        not identify an actual manufactured diffuser or guarantee its far-field FWHM.
        """
        c = self.config
        rng = np.random.default_rng(seed)
        k = rng.normal(0, 1/c.correlation_m, (c.phase_terms, 2))
        phases = rng.uniform(0, 2*np.pi, c.phase_terms)
        sigma = np.deg2rad(c.scatter_fwhm_deg)/np.sqrt(8*np.log(2))
        amplitude = sigma/np.sqrt(np.sum(k*k)/4) if sigma else 0.0
        opd = torch.zeros_like(self.x)
        gx, gy = torch.zeros_like(opd), torch.zeros_like(opd)
        for (kx, ky), phase in zip(k, phases):
            angle = kx*self.x+ky*self.y+phase
            opd += amplitude*torch.cos(angle)
            gx -= amplitude*kx*torch.sin(angle)
            gy -= amplitude*ky*torch.sin(angle)
        return opd, torch.stack((gx, gy))

    def render(self, power=(0., 0., 0.), tilt=(0., 0.), illumination=1., full=False):
        """Return linear relative irradiance, not display-normalized brightness."""
        c = self.config
        w = wavefront(self.x, self.y, power, tilt)
        result = torch.zeros_like(self.x)
        for (wl, tx, ty), transfer in zip(self.modes, self.transfers):
            field = self.pupil*torch.exp(2j*math.pi/wl*(self.opd+w+tx*self.x+ty*self.y))
            propagated = torch.fft.ifft2(torch.fft.fft2(field)*transfer)
            result += propagated.abs().square()/len(self.modes)
        result *= illumination
        if full:
            return result
        crop = c.size*c.oversample
        start = (result.shape[-1]-crop)//2
        result = result[start:start+crop, start:start+crop]
        return F.avg_pool2d(result[None, None], c.oversample)[0, 0]

    def metadata(self):
        return dict(config=asdict(self.config), diffuser_seed=self.seed,
                    optical_pitch_m=self.pitch, source_modes=self.modes,
                    calibration_status="assumed equivalent single-pass plane; not rig identified",
                    power_convention="W=-0.5*(M*(x*x+y*y)+J0*(x*x-y*y)+2*J45*x*y)")


@dataclass(frozen=True)
class SensorConfig:
    threshold_on: float = .08
    threshold_off: float = .08
    threshold_std: float = .008
    tau_s: float = .0005
    refractory_s: float = .0001
    log_noise_std: float = .002
    noise_tau_s: float = .001
    background_rate_hz: float = .1  # per pixel, total ON+OFF
    background_intensity: float = .02
    max_events_per_s: float = 20e6
    readout_bin_s: float = .001

    def __post_init__(self):
        if min(self.threshold_on, self.threshold_off, self.noise_tau_s,
               self.background_intensity, self.readout_bin_s) <= 0:
            raise ValueError("Positive thresholds/times/intensities required")
        if min(self.threshold_std, self.tau_s, self.refractory_s, self.log_noise_std,
               self.background_rate_hz, self.max_events_per_s) < 0:
            raise ValueError("Negative sensor parameter")


class EventSensor:
    """Residual threshold model with approximate bandwidth and explicit timestamps.

    Linear log-input lowpass update is exact per interval for fixed tau; crossings
    of the filtered output are linearly interpolated and require temporal convergence.
    OU log noise and independent Poisson background events are phenomenological.
    Refractory delays threshold crossings while updating only accepted references.
    Readout budget truncates timestamps in bins; it is not a measured bus model.
    """
    def __init__(self, first, config=SensorConfig(), seed=0, t0=0.):
        self.config = c = config
        self.rng = np.random.default_rng(seed)
        self.device, self.dtype = first.device, first.dtype
        self.previous = torch.log(first+c.background_intensity)
        self.filtered, self.reference = self.previous.clone(), self.previous.clone()
        self.noise = torch.zeros_like(first)
        self.last = torch.full_like(first, -float("inf"))
        self.time = t0
        self.shape = first.shape
        self.blocks = []
        self.on = self._tensor(np.maximum(.01, self.rng.normal(c.threshold_on, c.threshold_std, self.shape)))
        self.off = self._tensor(np.maximum(.01, self.rng.normal(c.threshold_off, c.threshold_std, self.shape)))

    def _tensor(self, array):
        return torch.as_tensor(array, device=self.device, dtype=self.dtype)

    def step(self, image, time):
        c = self.config
        dt = time-self.time
        if dt <= 0:
            raise ValueError("Sensor timestamps must increase")
        current = torch.log(image+c.background_intensity)
        old = self.filtered+self.noise
        if c.tau_s:
            tau = c.tau_s*torch.exp(-.5*current).clamp(.25, 10)
            decay = torch.exp(-dt/tau)
            slope = (current-self.previous)/dt
            self.filtered = current-slope*tau+(self.filtered-self.previous+slope*tau)*decay
        else:
            self.filtered = current
        if c.log_noise_std:
            rho = math.exp(-dt/c.noise_tau_s)
            sigma = c.log_noise_std*torch.exp(-.5*current).clamp(.25, 10)
            self.noise = rho*self.noise+math.sqrt(1-rho*rho)*sigma*self._tensor(self.rng.normal(size=self.shape))
        now = self.filtered+self.noise
        for iteration in range(256):
            diff = now-self.reference
            pol = torch.where(diff >= 0, 1., -1.)
            threshold = torch.where(diff >= 0, self.on, self.off)
            target = self.reference+pol*threshold
            slope = now-old
            safe = torch.where(slope.abs() > 1e-12, slope, torch.ones_like(slope))
            fraction = torch.where(slope.abs() > 1e-12, (target-old)/safe, 0.).clamp(0, 1)
            stamp = torch.maximum(self.time+dt*fraction, self.last+c.refractory_s)
            valid = (diff.abs() >= threshold) & (stamp <= time)
            if not bool(valid.any()):
                break
            y, x = torch.where(valid)
            self.blocks.append(torch.stack((stamp[valid], x, y, pol[valid]), 1).cpu().numpy())
            self.reference[valid] = target[valid]
            self.last[valid] = stamp[valid]
        else:
            raise RuntimeError("Too many crossings in one interval; refine time grid")
        if c.background_rate_hz:
            count = self.rng.poisson(np.prod(self.shape)*c.background_rate_hz*dt)
            if count:
                self.blocks.append(np.column_stack((self.rng.uniform(self.time, time, count),
                    self.rng.integers(self.shape[1], size=count),
                    self.rng.integers(self.shape[0], size=count),
                    self.rng.choice([-1, 1], count))))
        self.previous, self.time = current, time

    def finish(self):
        events = np.concatenate(self.blocks) if self.blocks else np.empty((0, 4))
        events = events[np.argsort(events[:, 0], kind="stable")]
        generated = len(events)
        c = self.config
        if len(events) and c.max_events_per_s:
            bins = np.floor(events[:, 0]/c.readout_bin_s).astype(np.int64)
            starts = np.r_[0, np.flatnonzero(np.diff(bins))+1]
            rank = np.arange(len(events))-np.repeat(starts, np.diff(np.r_[starts, len(events)]))
            events = events[rank < max(1, int(c.max_events_per_s*c.readout_bin_s))]
        return events, dict(generated=generated, delivered=len(events),
                            dropped=generated-len(events), sensor=asdict(c),
                            calibration_status="phenomenological, unmeasured parameters",
                            timestamp_unit="seconds", columns=["t", "x", "y", "p"])


def simulate_events(frames, times, config=SensorConfig(), seed=0):
    if len(frames) != len(times) or len(times) < 2:
        raise ValueError("Need matching frames/times")
    sensor = EventSensor(frames[0], config, seed, float(times[0]))
    for image, stamp in zip(frames[1:], times[1:]):
        sensor.step(image, float(stamp))
    return sensor.finish()
