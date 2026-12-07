"""Differentiable original Crazyflow transitions for residual fitting and validation."""

from typing import Any

import jax
import jax.numpy as jnp
from crazyflow.sim import Sim
from crazyflow.sim.functional import attitude_control
from crazyflow.sim.pipeline import insert_fn_after, insert_fn_before
from crazyflow.utils import CORE_NDIM_KEY
from flax.struct import dataclass, field
from jax.scipy.spatial.transform import Rotation


@dataclass
class Correction:
    """Store body acceleration and the world wrench added for one integration substep."""

    value: object = field(metadata={CORE_NDIM_KEY: 1})
    force: object = field(metadata={CORE_NDIM_KEY: 1})
    torque: object = field(metadata={CORE_NDIM_KEY: 1})


class CrazyflowTransitions:
    """No hand-fitted plant terms and no collision labels; data are clean free-flight segments."""

    def __init__(self, batch_size: Any, device: Any = "cpu") -> None:
        """Initialize the component without starting any fitting job."""
        self.sim = Sim(
            n_worlds=batch_size,
            n_drones=1,
            dynamics="first_principles",
            drone="cf21B_500",
            control="attitude",
            freq=500,
            state_freq=50,
            attitude_freq=500,
            rng_key=22,
            device=device,
        )
        self.batch_size = batch_size

        def expand(sd: Any) -> Any:
            """Attach fixed-shape per-drone residual storage."""
            p = Correction(
                jnp.zeros((batch_size, 1, 6)),
                jnp.zeros((batch_size, 1, 3)),
                jnp.zeros((batch_size, 1, 3)),
            )
            return sd.replace(plugins=dict(sd.plugins, residual_fit=p))

        self.sim.data = expand(self.sim.data)
        self.sim.default_data = expand(self.sim.default_data)

        def add(sd: Any) -> Any:
            p = sd.plugins["residual_fit"]
            r = Rotation.from_quat(sd.states.quat)
            force = sd.params.mass * r.apply(p.value[..., :3])
            torque = r.apply(jnp.einsum("...ij,...j->...i", sd.params.J, p.value[..., 3:]))
            return sd.replace(
                states=sd.states.replace(
                    force=sd.states.force + force, torque=sd.states.torque + torque
                ),
                plugins=dict(sd.plugins, residual_fit=p.replace(force=force, torque=torque)),
            )

        def remove(sd: Any) -> Any:
            p = sd.plugins["residual_fit"]
            return sd.replace(
                states=sd.states.replace(
                    force=sd.states.force - p.force, torque=sd.states.torque - p.torque
                )
            )

        insert_fn_before(self.sim.step_pipeline, "integration", add)
        insert_fn_after(self.sim.step_pipeline, "integration", remove)
        self.substep = self.sim.build_step_fn()

    def initial(self, batch: Any) -> Any:
        """Start Crazyflow from the first measured state of each segment."""
        sd = self.sim.default_data
        return sd.replace(
            states=sd.states.replace(
                **{k: jnp.asarray(batch[k][0])[:, None] for k in ("pos", "quat", "vel", "ang_vel")}
            )
        )

    def step(self, sd: Any, command_substeps: Any, correction: Any) -> Any:
        """Advance the original physics over the recorded substep command schedule."""
        p = sd.plugins["residual_fit"].replace(value=correction[:, None])
        sd = sd.replace(plugins=dict(sd.plugins, residual_fit=p))

        def advance(data: Any, command: Any) -> Any:
            """Advance one physical or recurrent sequence step."""
            data = attitude_control(data, command[:, None])
            return self.substep(data, 1), None

        return jax.lax.scan(advance, sd, jnp.swapaxes(command_substeps, 0, 1))[0]

    def close(self) -> None:
        """Release the simulator resources owned by this component."""
        self.sim.close()
