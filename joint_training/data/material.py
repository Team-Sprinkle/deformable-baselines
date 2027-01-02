"""The material that a dataset gives for each of its objects, in SI units but for E in MPa.

One value for a whole object: nobody has measured how a material varies within it. The simulator takes these values as they
are, or starts from them where it predicts one for every point (``E_per_point`` and the like in ``EMPMSimulatorConfig``).
"""

from __future__ import annotations

from collections.abc import Mapping
import math

import torch

MATERIAL_VALUES = ("E_mpa", "nu", "density_kg_m3", "yield_stress_pa")
DEFAULT = "default"


class MaterialTable:
    """``table[sequence]`` names every one of ``MATERIAL_VALUES``, so none is assumed silently.

    ``table["default"]``, if there is one, is for the objects that are not listed. A null yield stress means that the
    material always springs back.
    """

    def __init__(self, table: Mapping[str, Mapping[str, float | None]]):
        self.values = {}
        for name, entry in table.items():
            if set(entry) != set(MATERIAL_VALUES):
                raise ValueError(f"The material of {name} needs exactly {MATERIAL_VALUES}, got {tuple(entry)}")
            value = {key: math.inf if key == "yield_stress_pa" and entry[key] is None else float(entry[key]) for key in MATERIAL_VALUES}
            if not (0 < value["E_mpa"] < math.inf and 0 < value["nu"] < 0.5 and 0 < value["density_kg_m3"] < math.inf and value["yield_stress_pa"] > 0):
                raise ValueError(f"The material of {name} is not physical: {value}")
            self.values[name] = value

    def __getitem__(self, sequence: str) -> dict[str, torch.Tensor]:
        if sequence not in self.values and DEFAULT not in self.values:
            raise KeyError(f"The dataset gives no material for {sequence} and no default")
        return {key: torch.tensor(value, dtype=torch.float32) for key, value in self.values.get(sequence, self.values.get(DEFAULT)).items()}
