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
