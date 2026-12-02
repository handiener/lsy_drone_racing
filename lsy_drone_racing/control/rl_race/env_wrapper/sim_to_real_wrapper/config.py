"""Configuration of the final wrapper and original checkpoint-compatible presets."""

from dataclasses import dataclass, replace
from math import isfinite

PRESETS = ("none", "reference", "estimator_mix", "realistic_mix")


@dataclass(frozen=True)
class SimToRealConfig:
    """Select a stress profile and the fraction using nominal physics."""

    preset: str = "none"
    nominal_prob: float = 0.35
    inference_delay_ms: float | None = None
    hardware_prior: str = "ab_joint_v4"
    boundary_margin_xy: tuple[float, float] | None = (0.10, 0.08)

    nominal_decay_steps: int = 0  # Per-world control steps, independent of episode resets.
    nominal_final_prob: float = 0.0  # Used only when nominal_decay_steps > 0.

    def __post_init__(self) -> None:
        """Reject unknown profiles and invalid mixture probabilities."""
        if not isinstance(self.nominal_decay_steps, int) or self.nominal_decay_steps < 0:
            raise ValueError("nominal_decay_steps must be a nonnegative integer")
        if self.preset not in PRESETS:
            raise ValueError(f"Unknown sim-to-real preset: {self.preset}")
        if not 0 <= self.nominal_prob <= 1:
            raise ValueError("nominal_prob must lie in [0, 1]")
        if not 0 <= self.nominal_final_prob <= 1:
            raise ValueError("nominal_final_prob must lie in [0, 1]")
        if self.inference_delay_ms is not None and not 0 <= self.inference_delay_ms <= 26:
            raise ValueError("inference_delay_ms must lie in [0, 26]")
        if self.hardware_prior not in ("broad_v3", "ab_joint_v4"):
            raise ValueError("Unknown hardware_prior")
        if self.boundary_margin_xy is not None:
            margin = tuple(self.boundary_margin_xy)
            if len(margin) != 2 or any(not isfinite(x) or x < 0 for x in margin):
                raise ValueError("boundary_margin_xy must contain two finite nonnegative metres")
            object.__setattr__(self, "boundary_margin_xy", margin)

    @classmethod
    def from_record(cls, record: dict | None) -> "SimToRealConfig":
        """Version old saved profiles as broad_v3 instead of silently upgrading them."""
        values = dict(record or {})
        if values.get("preset") == "realistic_mix":
            values.setdefault("hardware_prior", "broad_v3")
            values.setdefault("boundary_margin_xy", None)
        return cls(**values)

    def for_evaluation(
        self, preset: str | None = None, nominal_prob: float | None = None
    ) -> "SimToRealConfig":
        """Evaluate at official bounds while retaining the realistic floor rule."""
        if self.nominal_decay_steps and nominal_prob is None:
            nominal_prob = 0.0
        boundary = (
            {"boundary_margin_xy": (0.0, 0.0)}
            if self.preset == "realistic_mix" or preset == "realistic_mix"
            else {}
        )
        if preset == "none" and self.preset == "realistic_mix":
            return replace(
                self, nominal_prob=1.0, nominal_decay_steps=0, nominal_final_prob=0.0, **boundary
            )
        return replace(
            self,
            nominal_decay_steps=0,
            nominal_final_prob=0.0,
            preset=self.preset if preset is None else preset,
            nominal_prob=self.nominal_prob if nominal_prob is None else nominal_prob,
            **boundary,
        )
