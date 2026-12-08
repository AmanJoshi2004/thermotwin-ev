"""Model registry: the seven-model ladder."""

from __future__ import annotations

from .base import BaseModel
from .sequence import GRUModel, TNNModel
from .tabular import CoolantFloor, LGBMModel, LinearModel, MLPModel

LADDER = ["coolant_floor", "linear_raw", "linear_ewma", "lgbm", "mlp", "gru", "tnn"]


def make(name: str, **kw) -> BaseModel:
    if name == "coolant_floor":
        return CoolantFloor()
    if name == "linear_raw":
        return LinearModel("raw", **kw)
    if name == "linear_ewma":
        return LinearModel("ewma", **kw)
    if name == "lgbm":
        return LGBMModel(**kw)
    if name == "mlp":
        return MLPModel(**kw)
    if name == "gru":
        return GRUModel(**kw)
    if name == "tnn":
        return TNNModel(**kw)
    raise ValueError(f"unknown model {name!r}; choose from {LADDER}")


__all__ = ["BaseModel", "CoolantFloor", "LinearModel", "LGBMModel", "GRUModel", "TNNModel", "MLPModel", "LADDER", "make"]
