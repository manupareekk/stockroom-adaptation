# Stockroom S-01: 54.25% → 100% after site adaptation

A mobile robot trained on generic scenes reached its goal in **217/400** held-out runs in a modeled stockroom. After fine-tuning one steering coefficient on stockroom demonstrations, the same policy reached its goal in **400/400** paired runs: **+45.75 percentage points** (95% paired bootstrap CI **+41.00 to +50.75 pp**). All 183 base failures were north-rack collisions; adaptation rescued all 183 without regressing a previously successful stockroom trial. The same amount of additional training on generic scenes reached 220/400. The base policy reached 400/400 on held-out generic scenes.

This is a simulation experiment in **one explicitly designed reference room**. The twin is a task-specific model of S-01, not a reconstruction from a physical survey. The success rate measures performance under the specified simulator and trial distribution.

## What changed

The robot is told when it is on a mapped floor patch. The adapted policy learned to add a rightward steering offset of about **−0.665 rad/s** while on that patch; the corresponding base coefficient was effectively zero. The heading and cross-track feedback coefficients were frozen. In the simulator, the floor adds leftward yaw, and the tight rack clearance leaves little room for the uncompensated robot to drift before making contact.

The controls below separate floor properties from geometry. The base policy succeeded in both single-factor controls. The adapted policy **hit the south rack in 94/400 trials** when we kept the narrow aisle but made floor drift neutral. The same correction that clears the worn mat can be unsafe if the surface changes. The wide controls make that overcorrection less consequential to the binary success metric.

| Held-out condition | Generic base | Twin-adapted | Generic continuation |
| --- | ---: | ---: | ---: |
| Generic scenes | 400/400 (100%) | 400/400 (100%) | 400/400 (100%) |
| Wide aisle + neutral floor | 400/400 (100%) | 400/400 (100%) | 400/400 (100%) |
| Tight aisle + neutral floor | 400/400 (100%) | 306/400 (76.50%) | 400/400 (100%) |
| Wide aisle + site drift | 400/400 (100%) | 400/400 (100%) | 400/400 (100%) |
| Tight aisle + site drift (full twin) | 217/400 (54.25%) | 400/400 (100%) | 220/400 (55.00%) |

The twin's per-policy 95% Wilson intervals are 49.35–59.07% for base and 99.05–100.00% for adapted. The paired interval resamples the 400 seed-level success differences 10,000 times. These intervals reflect trial variation conditional on the fixed scene and checkpoints; they do not quantify variation across training runs, buildings, or real robots. The three non-twin factor controls and full twin use the same patch extent and the same seed-derived start poses. Generic evaluation also varies patch placement.

![Held-out success rates and uncertainty](results/evaluation.png)

[Stockroom failure counts](results/failure-modes.png) · [Per-episode CSV](results/episodes.csv) · [Summary CSV](results/summary.csv) · [Evaluation manifest](results/manifest.json)

## Same-start demo

[Base rollout (MP4)](results/demo-base.mp4) · [Twin-adapted rollout (MP4)](results/demo-adapted.mp4)

Both videos use seed **10005**, selected as the lowest held-out seed where the base collided and the adapted policy succeeded. The clips share the starting pose, floor drift, physical time scale and camera; each freezes at its terminal outcome. This pair illustrates the failure mode. The table above includes every held-out trial.

![Paired stockroom trajectories](results/paired-trajectories.png)

## Twin and controller

- **Layout:** A 9.0 × 4.4 m receiving room with two racks forming a 0.88 m aisle, a packing bench, return bins, and a mapped floor patch from x = 2.90 to 6.65 m. The circular robot has a 0.18 m radius, leaving 0.26 m of lateral center clearance on either side of the nominal centerline. Generic scenes randomize rack dimensions and clearances, bin placement and patch bounds.
- **Dynamics and contact:** The robot drives at 0.8 m/s with a saturated yaw-rate command and first-order actuator lag. At each 0.05 s integration step, the engine checks circle–rectangle/wall overlap at the midpoint and end of the motion chord. Racks are static and any contact terminates the run; there is no bouncing or slide simulation. The patch models asymmetric traction as a per-trial yaw disturbance (+0.26 to +1.11 rad/s on the site, −0.12 to +0.12 rad/s in neutral conditions), not a measured friction coefficient. The disturbance is turned on by the robot center crossing the patch boundary, without modeling individual wheels.
- **Lighting and observations:** The asset records uniform ambient lighting as a rendering tint. No camera images, shadows, sensor noise or moving obstacles are simulated. The control policy receives exact lateral error from the provided route, sine of heading error, and a binary patch indicator from the map and pose. It has no collision sensor, episode seed, or true yaw disturbance input. This is route following, not route planning or vision-based navigation.
- **Learning:** A teacher uses the same three inputs with fixed feedback gains and per-episode privileged knowledge of the simulated yaw disturbance to generate yaw-rate demonstrations. The base fits all three weights by least squares on 128 generic demonstrations. Twin fine-tuning starts from that checkpoint and uses ridge-regularized least squares on 128 new twin demonstrations to update only the patch coefficient. The generic continuation control uses the same update and episode budget on 128 fresh generic demonstrations. Curves use nested demonstration prefixes and a separate 64-episode development set per domain. Evaluation uses the fixed final checkpoint, with no held-out tuning.
- **Success:** The robot crosses the goal plane at x ≥ 8.25 m within ±0.40 m of the route center, with no collision and within 13 s. Test seeds 10000–10399 are disjoint from both training and development; all three policies see exactly the same initial pose and drift in each scene-seed pair.

![Development imitation error and learned steering offset](results/training.png)

[Scene asset](assets/scenes.json) · [Learning-curve CSV](results/training.csv) · [Policy checkpoints](results/checkpoints.json)

## Reproduce on CPU

Run from this folder. Tested with Python 3.12.15. No GPU, simulator service, or account is needed. The FFmpeg wheel provides the video encoder on supported platforms; it is used only by the demo and verification scripts.

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest -v
python train.py
python evaluate.py
python plot_results.py
python demo.py
python verify_artifacts.py
```

- `assets/scenes.json` and `sim.py`: scene geometry, dynamics, observations and seeded trials.
- `train.py` and `evaluate.py`: controller fitting, paired rollouts, uncertainty, and source/checkpoint fingerprints.
- `plot_results.py` and `demo.py`: regenerate figures and videos from the saved run. Use `python demo.py --seed 10000` to replay a different holdout.
- `test_sim.py` and `verify_artifacts.py`: check simulation invariants, output counts, manifest hashes, README headline, and video decoding.

Before transferring the policy to a physical room, survey the geometry, measure yaw drift on the actual surface, and test the controller under localization error and changed contact conditions. This experiment shows what a calibrated local correction can do in one modeled operational regime; it does not establish physical-room performance.
