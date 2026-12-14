# Event-DWFS Simulator

Simulate the caustics and event stream of a diffuser-based wavefront sensor as the
eye changes focus. The forward model combines a reduced accommodation model,
scalar wave propagation through a thin diffuser, and independent event and
frame-camera observations of the same irradiance.

## Run the example

Use Python 3.10 from the repository root.

```sh
python -m pip install -r requirements.txt
python scripts/simulate_example.py
```

The CPU example generates a 0.8-second sequence on a 48 × 48 pixel sensor grid.
Set `--size` to change the grid and `--output` to choose the output path.
The default run writes `outputs/simulation.npz` and `outputs/simulation.json`.

| NPZ arrays | Contents |
| --- | --- |
| `t`, `x`, `y`, `p` | Chronological events with timestamps in seconds, zero-based pixel coordinates, and polarity ±1 |
| `optical_t_s`, `power_D`, `demand_D` | Optical timestamps, the simulated `[M, J0, J45]` power vector, and accommodation demand in diopters |
| `frame_end_s`, `frames_DN` | Frame exposure end times in seconds and images in digital counts, sampled every 20 ms with 2 ms exposures |

The JSON sidecar records optical and sensor parameters, event counts, and the
exposure duration. All observations are synthetic. The sensor parameters
represent a phenomenological model. The AECV benchmark used a 256 × 256 grid,
a CUDA event generator, and different exposure sampling.

## Source files

- `src/physiological_accommodation_v2.py` implements the reduced accommodation
  response and optical microfluctuations.
- `src/wave_event_sim.py` implements the diffuser, wave propagation, and
  event-camera response.
- `src/frame_sensor.py` implements frame digitization and readout noise.
- `example/config.json` supplies the example's optical and event-sensor
  settings. The CLI selects the simulation grid size.

The example and model components are adapted from Yuichi Hiroi and Yuta Itoh,
*Towards Event-Based Ocular Refraction Tracking: An Accommodation-Informed
Simulation Framework and Evaluation*, AECV 2026. See [CITATION.cff](CITATION.cff).
