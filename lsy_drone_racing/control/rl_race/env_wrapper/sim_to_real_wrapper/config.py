"""Configuration of the current sim-to-real model."""

from dataclasses import dataclass, replace
from math import isfinite

from .prior import VERSION

PRESETS = ("none", "realistic_mix")


@dataclass(frozen=True)
class SimToRealConfig:
    """Current physics, nominal sampling schedule and training-only margins."""

    preset: str = "none"
    nominal_prob: float = 0.10
    inference_delay_ms: float | None = None
    boundary_margin_xy: tuple[float, float] | None = (0.10, 0.08)
    nominal_decay_steps: int = 0
    nominal_final_prob: float = 0.0
    version: str = VERSION
    gate_margin: float = 0.0

    def __post_init__(self) -> None:
        """Validate the single supported model and bounded probabilities."""
        if self.preset not in PRESETS:
            raise ValueError(f"Unknown sim-to-real preset: {self.preset}")
        if self.version in ("calibrated_v5", "calibrated_v6"):
            # Old run configs keep loading through the current plant.
            object.__setattr__(self, "version", VERSION)
        elif self.version != VERSION:
            raise ValueError("Only the current sim-to-real model is supported")
        if not isinstance(self.nominal_decay_steps, int) or self.nominal_decay_steps < 0:
            raise ValueError("nominal_decay_steps must be a nonnegative integer")
        if not 0 <= self.nominal_prob <= 1 or not 0 <= self.nominal_final_prob <= 1:
            raise ValueError("Nominal probabilities must lie in [0, 1]")
        if self.inference_delay_ms is not None and not 0 <= self.inference_delay_ms <= 26:
            raise ValueError("inference_delay_ms must lie in [0, 26]")
        if not 0 <= self.gate_margin < 0.20:
            raise ValueError("gate_margin must lie in [0, 0.20) metres")
        if self.boundary_margin_xy is not None:
            margin = tuple(self.boundary_margin_xy)
            if len(margin) != 2 or any(not isfinite(x) or x < 0 for x in margin):
                raise ValueError("boundary_margin_xy must contain two finite nonnegative metres")
            object.__setattr__(self, "boundary_margin_xy", margin)

    @classmethod
    def from_record(cls, record: dict | None) -> "SimToRealConfig":
        """Load a current record; historical implementations live in Git history."""
        return cls(**(record or {}))

    def for_evaluation(
        self, preset: str | None = None, nominal_prob: float | None = None
    ) -> "SimToRealConfig":
        """Restore official bounds and gate geometry, and disable the training schedule."""
        if self.nominal_decay_steps and nominal_prob is None:
            nominal_prob = 0.0
        if preset == "none" and self.preset == "realistic_mix":
            return replace(
                self,
                nominal_prob=1.0,
                nominal_decay_steps=0,
                nominal_final_prob=0.0,
                boundary_margin_xy=(0.0, 0.0),
                gate_margin=0.0,
            )
        return replace(
            self,
            preset=self.preset if preset is None else preset,
            nominal_prob=self.nominal_prob if nominal_prob is None else nominal_prob,
            nominal_decay_steps=0,
            nominal_final_prob=0.0,
            boundary_margin_xy=(0.0, 0.0),
            gate_margin=0.0,
        )
