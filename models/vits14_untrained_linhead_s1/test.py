"""
Test script for the untrained ViT-S/14 linear head model.
"""

import brainscore_vision


def test_has_identifier():
    model = brainscore_vision.load_model("vits14_untrained_linhead_s1")
    assert model.identifier == "vits14_untrained_linhead_s1"
