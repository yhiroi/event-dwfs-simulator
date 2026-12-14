"""Frame-camera exposure model with shot noise, read noise, and ADC quantization."""

import numpy as np


# Pixel-area-integrated rate at relative irradiance 1.
CAMERA = {
    'photon_rate_per_pixel_s': 2e6,
    'quantum_efficiency': 0.6,
    'exposure_s': 0.002,
    'read_noise_e': 2.0,
    'dark_current_e_s': 0.2,
    'full_well_e': 40000.0,
    'gain_DN_per_e': 0.1,
    'black_DN': 64.0,
    'adc_bits': 12,
}


def expose(expected_e, maps, rng):
    """Sample and digitize an exposure, returning the frame and saturation count."""
    camera = CAMERA
    # Shot noise in electrons includes signal, background, and dark current.
    signal = rng.poisson(np.maximum(expected_e, 0)).astype(np.float32)
    saturated = signal >= camera['full_well_e']
    signal = np.minimum(signal, camera['full_well_e']) + rng.normal(
        0, camera['read_noise_e'], signal.shape
    )
    dn = camera['black_DN'] + maps['image_offset_DN'] + camera['gain_DN_per_e'] * signal
    digital = np.clip(np.rint(dn), 0, 2 ** camera['adc_bits'] - 1).astype(np.uint16)
    return digital, int(saturated.sum())
