"""核对采集端提供的样本协议。"""
import unittest

import numpy

from materials import manifest, read


class CaptureTest(unittest.TestCase):
    def test_capture_examples(self):
        events = manifest()
        tensors = {name: read(name) for name in events['tensors']}
        self.assertTrue(events["branches"][0][2] != events["branches"][1][2])
        self.assertTrue(tensors["tiny"].shape[-2] < tensors["depth"].shape[-2])
        self.assertTrue(events["branches"][0][-1] is not None)

    def test_roi_change_targets_existing_branches(self):
        capture = manifest()
        branches = {row[0] for row in capture["branches"]}
        for action in capture["events"]:
            if action[0] == "switch-roi":
                profile = capture["roi_profiles"][action[1]]
                self.assertTrue(profile.keys() <= branches)
                for y_start, y_end, x_start, x_end in profile.values():
                    self.assertLess(y_start, y_end)
                    self.assertLess(x_start, x_end)

    def test_runtime_statistics_capture(self):
        events = manifest()["events"]
        thaw = next(i for i, event in enumerate(events) if event[0] == "unfreeze")
        action, image, stats = events[thaw + 1]
        self.assertEqual(action, "infer")
        self.assertEqual(read(stats).shape, (read(image).shape[1], 4))
        self.assertTrue(numpy.all(read(stats)[:, 1] > 0))
