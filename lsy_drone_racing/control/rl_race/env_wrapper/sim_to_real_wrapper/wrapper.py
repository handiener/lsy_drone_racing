"""Current entry point, with explicit dispatch to archived historical plants."""

import importlib
import json
from dataclasses import asdict, fields
from typing import Any

from .runtime import ResidualWrapper


def legacy_wrapper(core: Any, config: Any, *, package: Any) -> Any:
    """Instantiate a verbatim archived plant with its original configuration."""
    version = "v4" if config.preset == "legacy_v4" else "v7"
    archive = importlib.import_module(f"{package}.legacy.sim_to_real_wrapper_{version}_legacy")
    record = json.loads(config.legacy_record_json) if config.legacy_record_json else {}
    accepted = {f.name for f in fields(archive.SimToRealConfig)}
    values = {k: v for k, v in record.items() if k in accepted}
    values.update(
        preset=record.get("preset", "realistic_mix"),
        nominal_prob=config.nominal_prob,
        nominal_final_prob=config.nominal_final_prob,
        nominal_decay_steps=config.nominal_decay_steps,
        inference_delay_ms=config.inference_delay_ms,
        boundary_margin_xy=config.boundary_margin_xy,
    )
    if "gate_margin" in accepted:
        values["gate_margin"] = config.gate_margin
    return archive.SimToReal(core, archive.SimToRealConfig(**values))


class SimToReal(ResidualWrapper):
    """Expose the single-stack residual and archived backend dispatcher."""

    single = True

    def __new__(cls, core: Any, config: Any) -> Any:
        """Route explicit historical profiles to their archived implementation."""
        if ".legacy." in type(config).__module__:
            name = type(config).__module__.rsplit(".", 2)[-2]
            archive = importlib.import_module(f"{__package__.rsplit('.', 1)[0]}.legacy.{name}")
            return archive.SimToReal(core, archive.SimToRealConfig(**asdict(config)))
        if config.preset.startswith("legacy_"):
            return legacy_wrapper(core, config, package=__package__.rsplit(".", 1)[0])
        return super().__new__(cls)
