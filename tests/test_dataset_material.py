import math

import pytest
import torch

from joint_training.data.material import MaterialTable
from joint_training.empm_simulator import DifferentiableMPM, EMPMSimulatorConfig

ENTRY = {"E_mpa": 0.5, "nu": 0.25, "density_kg_m3": 300.0, "yield_stress_pa": 2e4}


def inputs(**entry):
    values = MaterialTable({"default": {**ENTRY, **entry}})["anything"]
    return {"pixel_features": torch.randn(2, 5, 128)}, {"material": {key: value.expand(2) for key, value in values.items()}}


def head(**config):
    return DifferentiableMPM(EMPMSimulatorConfig(gaussian_initialization="observed_surface", **config), material_from="dataset")


def test_the_dataset_names_every_value_of_every_object() -> None:
    table = MaterialTable({"a": {**ENTRY, "yield_stress_pa": None}})
    assert table["a"]["yield_stress_pa"] == math.inf and table["a"]["E_mpa"] == 0.5
    with pytest.raises(KeyError, match="no material for b"):
        table["b"]
    with pytest.raises(ValueError, match="needs exactly"):
        MaterialTable({"a": {"E_mpa": 1.0}})
    with pytest.raises(ValueError, match="not physical"):
        MaterialTable({"a": {**ENTRY, "nu": 0.5}})


def test_each_value_is_that_of_the_dataset_or_predicted_from_it_on() -> None:
    backend, batch = inputs()
    given = head().material({}, batch)
    assert not [key for key in given if key.endswith("per_gaussian")]
    torch.testing.assert_close(given["empm_yield_stress_pa"], torch.full((2,), 2e4))
    assert not list(head().material_head.parameters())
    for flag, key, start in (("E", "empm_E_mpa", 0.5), ("nu", "empm_nu", 0.25), ("density", "empm_density_ratio", 1.0), ("yield", "empm_yield_stress_pa", 2e4)):
        mpm = head(**{f"{flag}_per_point": True})
        out = mpm.material(backend, batch)
        assert [name for name in out if name.endswith("per_gaussian")] == [f"{key}_per_gaussian"]
        torch.testing.assert_close(out[f"{key}_per_gaussian"], torch.full((2, 5), start))
        out[f"{key}_per_gaussian"].sum().backward()
        assert all(parameter.grad is not None for parameter in mpm.parameters()) and mpm.material_head.get_submodule(f"{flag}_point_head")[-1].bias.grad != 0


def test_what_cannot_be_learned_or_said_twice_is_refused() -> None:
    backend, batch = inputs(yield_stress_pa=None)
    with pytest.raises(ValueError, match="no gradient"):
        head(yield_per_point=True).material(backend, batch)
    with pytest.raises(KeyError, match="needs materials"):
        head().material(backend, {})
    with pytest.raises(ValueError, match="comes from the dataset"):
        DifferentiableMPM(fixed_nu=0.3, material_from="dataset")
    with pytest.raises(ValueError, match="start from the material of the dataset"):
        DifferentiableMPM(EMPMSimulatorConfig(density_per_point=True, gaussian_initialization="observed_surface"))
