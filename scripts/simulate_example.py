"""Small illustration of the paper's accommodation → optics → sensor chain."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from frame_sensor import CAMERA, expose
from physiological_accommodation_v2 import simulate
from wave_event_sim import EventSensor, OpticsConfig, SensorConfig, WaveOptics


def generate(size):
    meta = json.loads((ROOT / 'example/config.json').read_text(encoding='utf-8'))
    optics = OpticsConfig(size=size, **meta['optics'])
    sensor_config = SensorConfig(**meta['sensor'])
    dt, duration, ramp = .0002, .8, .1
    t = np.arange(round(duration / dt) + 1) * dt
    demand = 2 + .30 * (t >= .3)
    power = simulate(t, demand, seed=70, baseline_M_D=.5, j0_D=.1, j45_D=-.05)['power_D']
    light = np.expm1(np.log(21) * np.minimum(t / ramp, 1)) / 20

    torch.set_num_threads(1)
    renderer = WaveOptics(optics, seed=98745102, device='cpu')
    spacing = .00625
    grid = np.arange(np.floor(power[:, 0].min() / spacing) - 1,
                     np.ceil(power[:, 0].max() / spacing) + 2) * spacing
    with torch.inference_mode():
        atlas = torch.stack([renderer.render((float(m), .1, -.05)) for m in grid]).to(torch.float64)
        indices = np.searchsorted(grid, power[:, 0], side='right') - 1
        alpha = (power[:, 0] - grid[indices]) / spacing
        camera = EventSensor(torch.zeros_like(atlas[0]), sensor_config, seed=98745403)
        rng = np.random.default_rng(7)
        maps = dict(image_prnu=np.clip(rng.normal(1, .01, size=(size, size)), .9, 1.1),
                    image_offset_DN=rng.normal(0, .5, size=(size, size)))
        images = []
        exposure_sum = np.zeros((size, size))
        interval = round(.020 / dt)
        exposure = round(CAMERA['exposure_s'] / dt)
        for k in range(1, len(t)):
            index, weight = indices[k], alpha[k]
            irradiance = light[k] * torch.lerp(atlas[index], atlas[index + 1], float(weight))
            camera.step(irradiance, float(t[k]))
            # Independent camera noise on the same irradiance. A 2 ms exposure
            # ends every 20 ms, with a rectangular sum on the optical grid.
            slot = (k - 1) % interval
            if slot >= interval - exposure:
                exposure_sum += irradiance.numpy() + sensor_config.background_intensity
            if slot == interval - 1:
                scale = CAMERA['photon_rate_per_pixel_s'] * CAMERA['quantum_efficiency'] * dt
                electrons = exposure_sum * scale * maps['image_prnu']
                electrons += CAMERA['dark_current_e_s'] * CAMERA['exposure_s']
                image, _ = expose(electrons, maps, rng)
                images.append(image)
                exposure_sum.fill(0)
        events, report = camera.finish()
    result = {'t': events[:, 0], 'x': events[:, 1].astype(np.uint16),
              'y': events[:, 2].astype(np.uint16), 'p': events[:, 3].astype(np.int8),
              'optical_t_s': t, 'power_D': power, 'demand_D': demand,
              'frame_end_s': t[interval::interval], 'frames_DN': np.asarray(images)}
    report.update(scope='Illustration using the CPU sensor model at reduced spatial resolution. '
                        'The frozen benchmark uses 256 px and the CUDA sensor generator.',
                  optics=asdict(optics), synthetic=True, exposure_s=CAMERA['exposure_s'])
    return result, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--size', type=int, default=48, help='Square sensor resolution for the illustration')
    parser.add_argument('--output', type=Path, default=ROOT / 'outputs/simulation.npz')
    args = parser.parse_args()
    if args.size < 16:
        parser.error('--size must be at least 16 pixels')
    result, report = generate(args.size)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, **result)
    args.output.with_suffix('.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(f'{len(result["t"]):,} events and {len(result["frames_DN"])} synthetic frames')


if __name__ == '__main__':
    main()
