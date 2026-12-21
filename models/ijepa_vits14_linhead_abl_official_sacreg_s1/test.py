"""
Test script for the I-JEPA ViT-S/14 model with SACReg, seed 1.
"""

import brainscore_vision


def test_has_identifier():
    model = brainscore_vision.load_model("ijepa_vits14_linhead_abl_official_sacreg_s1")
    assert model.identifier == "ijepa_vits14_linhead_abl_official_sacreg_s1"
