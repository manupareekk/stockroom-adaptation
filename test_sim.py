import unittest

import numpy as np

from sim import ASSET, CENTER, CONDITIONS, DEV_GENERIC, DEV_TWIN, TEST, make_trial, overlaps, rollout
from train import COUNTS, TRAIN, fit


class SimulationTests(unittest.TestCase):
    def test_seed_disjointness(self):
        splits = [set(range(start, start + COUNTS[-1])) for start, _ in TRAIN.values()]
        splits += [set(dev) for dev in (DEV_GENERIC, DEV_TWIN, TEST)]
        self.assertEqual(sum(map(len, splits)), len(set.union(*splits)))

    def test_paired_start_and_factor_controls(self):
        trials = {name: make_trial(123, name) for name in CONDITIONS}
        self.assertEqual(len({trial.start for trial in trials.values()}), 1)
        self.assertEqual(trials['twin'].boxes, trials['geometry_only'].boxes)
        self.assertEqual(trials['twin'].patch, trials['geometry_only'].patch)
        self.assertEqual(trials['twin'].bias, trials['contact_only'].bias)
        self.assertEqual(trials['twin'].patch, trials['contact_only'].patch)
        self.assertEqual(trials['generic'].boxes, trials['contact_only'].boxes)
        self.assertEqual(trials['generic'].bias, trials['geometry_only'].bias)

    def test_collision_and_nominal_clearance(self):
        trial = make_trial(123, 'twin')
        self.assertIsNone(overlaps(5, CENTER, trial.boxes))
        self.assertEqual(overlaps(5, 2.5, trial.boxes), 'north rack')
        self.assertEqual(overlaps(0.1, CENTER, trial.boxes), 'wall')

    def test_rollout_replays_exactly(self):
        trial = make_trial(123, 'twin')
        result = rollout(trial, trace=True)
        self.assertEqual(result, rollout(trial, trace=True))
        self.assertEqual(result['outcome'], 'success')
        self.assertGreaterEqual(result['final_x'], ASSET['goal_x'])
        self.assertEqual(len(result['states']), 1 + result['steps'])

    def test_continuation_freezes_feedback(self):
        x = np.eye(3).repeat(64, axis=0)
        base = np.array([-2.7, -3.1, 0.0])
        weights = fit(x, x @ [-2.7, -3.1, -0.65], base)
        np.testing.assert_array_equal(weights[:2], base[:2])
        self.assertLess(weights[2], 0)
        self.assertEqual(base[2], 0)


if __name__ == '__main__':
    unittest.main()
