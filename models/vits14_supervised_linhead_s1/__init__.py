"""
Add plugin to the brainscore_vision package.
"""

from brainscore_vision import model_registry
from brainscore_vision.model_helpers.brain_transformation import ModelCommitment

from .model import get_layers, get_model

model_registry["vits14_supervised_linhead_s1"] = lambda: ModelCommitment(
    identifier="vits14_supervised_linhead_s1",
    activations_model=get_model("vits14_supervised_linhead_s1"),
    layers=get_layers("vits14_supervised_linhead_s1"),
    behavioral_readout_layer="backbone.fc",
)
