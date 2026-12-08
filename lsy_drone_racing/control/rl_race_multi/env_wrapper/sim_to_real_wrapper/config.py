"""Residual configuration; historical saved models explicitly select archived plants."""

import json
from dataclasses import dataclass, fields, replace
from math import isfinite
from pathlib import Path
from typing import Any

VERSION = "residual_v1"
PRESETS = ("none", "residual", "legacy_v4", "legacy_v7")


def environment_options(profile: Any, env: Any) -> dict:
    """Use the fitted nominal plant while retaining track and initial-state sampling."""
    randomizations = env.get("randomizations")
    disturbances = env.get("disturbances")
    if profile.preset == "residual":
        disturbances = None
        randomizations = {
            key: value
            for key, value in (randomizations or {}).items()
            if key not in ("drone_mass", "drone_inertia")
        }
    return dict(disturbances=disturbances, randomizations=randomizations)


@dataclass(frozen=True)
class SimToRealConfig:
    """Configure residual inference and explicit historical replay."""

    preset: str = "none"
    nominal_prob: float | None = None
    inference_delay_ms: float | None = None
    boundary_margin_xy: tuple[float, float] | None = (0.10, 0.08)
    nominal_decay_steps: int = 0
    nominal_final_prob: float | None = None
    version: str = VERSION
    gate_margin: float = 0.015
    weights_path: str | None = None
    observation_delay_ms: float | None = None
    rate_delay_ms: float | None = None
    rate_filter_tau_ms: float | None = None
    linear_acceleration_limit: float = 50.0
    angular_acceleration_limit: float = 1500.0
    allow_untrained: bool = False
    legacy_record_json: str | None = None
    min_height_m: float = 0.10
    max_tilt_deg: float = 80.0
    takeoff_grace_s: float = 1.0
    motor_free_fraction: float = 0.80
    motor_penalty: float = 0.05

    def __post_init__(self) -> None:
        """Reject inconsistent clocks, shapes, limits, and backend settings."""
        if self.preset not in PRESETS:
            raise ValueError(
                f"Unknown preset {self.preset!r}; use residual, none, legacy_v4 or legacy_v7"
            )
        if self.nominal_prob is None:
            object.__setattr__(self, "nominal_prob", 0.2 if self.preset == "residual" else 0.0)
        if self.nominal_final_prob is None:
            object.__setattr__(
                self, "nominal_final_prob", self.nominal_prob if self.preset == "residual" else 0.0
            )
        if self.version != VERSION and not self.preset.startswith("legacy_"):
            raise ValueError("Historical records require from_record or an explicit legacy preset")
        if not 0 <= self.nominal_prob <= 1 or not 0 <= self.nominal_final_prob <= 1:
            raise ValueError("Nominal probabilities must be in [0, 1]")
        if not isinstance(self.nominal_decay_steps, int) or self.nominal_decay_steps < 0:
            raise ValueError("nominal_decay_steps must be a nonnegative integer")
        for name in (
            "inference_delay_ms",
            "observation_delay_ms",
            "rate_delay_ms",
            "rate_filter_tau_ms",
        ):
            v = getattr(self, name)
            if v is not None and (not isfinite(v) or not 0 <= v <= 100):
                raise ValueError(f"{name} must be finite in [0, 100]")
        if self.inference_delay_ms is not None and self.inference_delay_ms > 26:
            raise ValueError("The two-command queue supports at most 26 ms")
        if not isfinite(self.gate_margin) or not 0 <= self.gate_margin < 0.20:
            raise ValueError("gate_margin must be in [0, .20)")
        if self.boundary_margin_xy is not None:
            m = tuple(self.boundary_margin_xy)
            if len(m) != 2 or any(not isfinite(v) or v < 0 for v in m):
                raise ValueError("boundary_margin_xy requires two finite nonnegative metres")
            object.__setattr__(self, "boundary_margin_xy", m)
        if any(
            not isfinite(v) or v <= 0
            for v in (self.linear_acceleration_limit, self.angular_acceleration_limit)
        ):
            raise ValueError("Residual output limits must be finite and positive")
        for name in ("min_height_m", "takeoff_grace_s", "motor_penalty"):
            value = getattr(self, name)
            if not isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
        if not isfinite(self.max_tilt_deg) or not 0 < self.max_tilt_deg <= 180:
            raise ValueError("max_tilt_deg must be finite in (0, 180]")
        if not isfinite(self.motor_free_fraction) or not 0 <= self.motor_free_fraction < 1:
            raise ValueError("motor_free_fraction must be finite in [0, 1)")

    @classmethod
    def from_record(cls, record: Any) -> Any:
        """Load versioned historical profiles without silently changing their physics."""
        values = dict(record or {})
        if values.get("preset") in ("realistic_mix", "reference", "estimator_mix"):
            version = values.get("version")
            v4 = "hardware_prior" in values or values.get("preset") != "realistic_mix"
            if version in ("calibrated_v5", "calibrated_v6"):
                raise ValueError(
                    "v5/v6 require their historical Git revision; do not silently replay as v7"
                )
            if version != "calibrated_v7" and not v4:
                raise ValueError(
                    "Ambiguous unversioned realistic_mix: select legacy_v4 or legacy_v7"
                )
            accepted = {f.name for f in fields(cls)}
            result = {k: v for k, v in values.items() if k in accepted}
            result.update(
                preset="legacy_v4" if v4 else "legacy_v7",
                version="ab_joint_v4" if v4 else "calibrated_v7",
                gate_margin=values.get("gate_margin", 0.0),
                legacy_record_json=json.dumps(values, sort_keys=True),
            )
            return cls(**result)
        return cls(**values)

    def resolved_weights(self) -> Any:
        """Resolve the configured checkpoint or this stack's local weights directory."""
        return (
            Path(self.weights_path).expanduser().resolve()
            if self.weights_path
            else Path(__file__).parent / "weights/residual.npz"
        )

    def for_evaluation(self, preset: Any = None, nominal_prob: Any = None) -> Any:
        """Restore official geometry and select the requested evaluation backend."""
        if preset == "none":
            return replace(
                self,
                preset="none",
                version=VERSION,
                nominal_prob=0.0,
                nominal_decay_steps=0,
                nominal_final_prob=0.0,
                boundary_margin_xy=(0.0, 0.0),
                gate_margin=0.0,
            )
        if preset == "realistic_mix":
            if not self.preset.startswith("legacy_"):
                raise ValueError(
                    "realistic_mix is historical; select residual for the current model"
                )
            preset = self.preset
        probability = self.nominal_final_prob if self.nominal_decay_steps else self.nominal_prob
        selected = self.preset if preset is None else preset
        return replace(
            self,
            preset=selected,
            version=self.version if selected.startswith("legacy_") else VERSION,
            legacy_record_json=self.legacy_record_json if selected == self.preset else None,
            nominal_prob=probability if nominal_prob is None else nominal_prob,
            nominal_decay_steps=0,
            nominal_final_prob=0.0,
            boundary_margin_xy=(0.0, 0.0),
            gate_margin=0.0,
        )
