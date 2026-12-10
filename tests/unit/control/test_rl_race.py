"""Pure functions of the Brax racing pipeline: path, observations, actions, rewards."""

import json
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pytest
from scipy.spatial.transform import Rotation as R

from lsy_drone_racing.control.rl_race.env_wrapper import aggressiveness, path, rewards
from lsy_drone_racing.control.rl_race.env_wrapper.actions import ActionConfig, to_command
from lsy_drone_racing.control.rl_race.env_wrapper.observations import ObsConfig, encode
from lsy_drone_racing.utils import load_config

# Two gates on the x axis, both passed in +x, plus one reversed entry.
GATES_POS = jnp.array([[[1.0, 0.0, 1.0], [3.0, 0.0, 1.0]]])
GATES_QUAT = jnp.array([[[0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0, 1.0]]])
SEQUENCE = jnp.array([0, 1])
DIRECTION = jnp.array([1.0, 1.0])
START = jnp.array([-1.0, 0.0, 1.0])


def test_dynamic_guide_matches_cached_nodes_and_changes_with_gate_poses():
    config = load_config(Path(__file__).resolve().parents[3] / "config/level2.toml")
    asset = json.loads(Path(path.__file__).with_name("dynamic_reference.json").read_text())
    fn = path.build_dynamic_polyline(config.env.track)
    n = len(asset["points"])
    legs = jnp.arange(n)
    pos = np.repeat(np.array(asset["gates_pos"])[None], n, axis=0)
    quat = np.repeat(np.array(asset["gates_quat"])[None], n, axis=0)
    seq = jnp.abs(jnp.array(asset["gate_order"])) - 1
    direction = jnp.sign(jnp.array(asset["gate_order"]))
    start = jnp.array(asset["start_pos"])
    points, cumulative = fn(jnp.array(pos), jnp.array(quat), seq, direction, legs, start)
    np.testing.assert_allclose(points, asset["points"], atol=1e-6)
    assert points.shape == (n, 33, 3)
    assert np.isfinite(cumulative).all() and (np.diff(cumulative, axis=1) > 0).all()
    a, _ = path.sample_polyline(points, jnp.zeros(n))
    b, _ = path.sample_polyline(points, jnp.ones(n))
    np.testing.assert_allclose(a, points[:, 0], atol=1e-6)
    np.testing.assert_allclose(b, points[:, -1], atol=1e-6)
    rotation = R.from_euler("z", 0.1)
    shift = np.array([0.03, -0.02, 0.01])
    moved_pos = rotation.apply(pos.reshape(-1, 3)).reshape(pos.shape) + shift
    moved_quat = (rotation * R.from_quat(quat.reshape(-1, 4))).as_quat().reshape(quat.shape)
    moved_start = rotation.apply(start) + shift
    moved, _ = fn(
        jnp.array(moved_pos), jnp.array(moved_quat), seq, direction, legs, jnp.array(moved_start)
    )
    expected = rotation.apply(np.array(asset["points"]).reshape(-1, 3)).reshape((n, 33, 3)) + shift
    # Legs between gates transform with their poses; takeoff has a fixed world-frame heading.
    np.testing.assert_allclose(moved[1:], expected[1:], atol=2e-6)
    np.testing.assert_allclose(moved[0, 0], moved_start, atol=1e-6)


def test_hermite_hits_control_points_and_tangents():
    p0, t0, p1, t1 = (
        jnp.array([[0.0, 0, 0]]),
        jnp.array([[1.0, 2, 0]]),
        jnp.array([[2.0, 0, 1]]),
        jnp.array([[0.0, 1, 1]]),
    )
    for s, point, tangent in ((0.0, p0, t0), (1.0, p1, t1)):
        got_point, got_tangent = path.hermite(p0, t0, p1, t1, jnp.array([s]))
        np.testing.assert_allclose(got_point, point, atol=1e-6)
        np.testing.assert_allclose(got_tangent, tangent, atol=1e-6)


def test_leg_controls_use_start_then_previous_gate():
    for leg, p0 in ((0, START), (1, GATES_POS[0, 0])):
        c = path.leg_control_points(
            GATES_POS, GATES_QUAT, SEQUENCE, DIRECTION, jnp.array([leg]), START
        )
        np.testing.assert_allclose(c[0][0], p0, atol=1e-6)
        np.testing.assert_allclose(c[2][0], GATES_POS[0, leg], atol=1e-6)
        # Straight course along +x: both tangents point along +x with the chord length.
        np.testing.assert_allclose(c[1][0], [2.0, 0, 0], atol=1e-6)
        np.testing.assert_allclose(c[3][0], [2.0, 0, 0], atol=1e-6)


def test_straight_leg_arc_length_projection_and_progress():
    controls = path.leg_control_points(
        GATES_POS, GATES_QUAT, SEQUENCE, DIRECTION, jnp.array([1]), START
    )
    points, cumulative = path.polyline(*controls)
    assert float(cumulative[0, -1]) == pytest.approx(2.0, rel=1e-4)
    arc, dist = path.project(points, cumulative, jnp.array([[2.0, 0.3, 1.0]]))
    assert float(arc[0]) == pytest.approx(1.0, abs=1e-3)
    assert float(dist[0]) == pytest.approx(0.3, abs=1e-3)
    gain = path.arc_progress(
        GATES_POS,
        GATES_QUAT,
        SEQUENCE,
        DIRECTION,
        jnp.array([1]),
        START,
        jnp.array([[1.5, 0, 1.0]]),
        jnp.array([[1.7, 0.1, 1.0]]),
    )
    assert float(gain[0]) == pytest.approx(0.2, abs=1e-3)


def test_reversed_gate_flips_the_passing_normal():
    quats = jnp.repeat(GATES_QUAT, 2, axis=0)  # two worlds
    normal = path.passing_normals(quats, jnp.array([0, 1]), jnp.array([1.0, -1.0]))
    np.testing.assert_allclose(normal, [[1, 0, 0], [-1, 0, 0]], atol=1e-6)


def _raw(pos: list[float], yaw: float = 0.0, passed: int = 0) -> dict[str, jnp.ndarray]:
    quat = R.from_euler("z", yaw).as_quat()
    return {
        "pos": jnp.array([pos]),
        "quat": jnp.array([quat]),
        "vel": jnp.array([[1.0, 0, 0]]),
        "ang_vel": jnp.zeros((1, 3)),
        "n_gates_passed": jnp.array([passed]),
        "gate_sequence": SEQUENCE[None],
        "gate_sequence_direction": DIRECTION[None],
        "gates_pos": GATES_POS,
        "gates_quat": GATES_QUAT,
        "obstacles_pos": jnp.array([[[0.0, 3.0, 1.5], [0.5, 0.2, 1.5]]]),
    }


def test_observation_layout_body_frame_and_padding():
    cfg = ObsConfig(n_gates=2, n_obstacles=2)
    prev, a = jnp.zeros((1, 4)), jnp.zeros(1)
    level = np.asarray(encode(_raw([0.0, 0, 1.0]), prev, a, cfg))[0]
    assert level.shape == (cfg.size,) and cfg.knob_size == 7
    np.testing.assert_allclose(level[23:26], [1.0, 0, 0], atol=1e-6)  # gate 0 center, relative
    np.testing.assert_allclose(level[26:29], [1.0, 0, 0], atol=1e-6)  # gate 0 normal
    assert level[29] == 1.0  # valid
    np.testing.assert_allclose(level[37:40], [0.5, 0.2, 0.5], atol=1e-6)  # nearest obstacle first
    # Yawed by +90 degrees, world +x appears as body -y.
    yawed = np.asarray(encode(_raw([0.0, 0, 1.0], yaw=np.pi / 2), prev, a, cfg))[0]
    np.testing.assert_allclose(yawed[23:26], [0, -1.0, 0], atol=1e-6)
    # After the last gate of the sequence, the second slot is zero padding.
    last = np.asarray(encode(_raw([2.0, 0, 1.0], passed=1), prev, a, cfg))[0]
    assert last[29] == 1.0 and np.all(last[30:37] == 0)
    # The knob comes last as [a, sin(2^k pi a), cos(2^k pi a)], k = 0, 1, 2.
    knob = np.asarray(encode(_raw([0.0, 0, 1.0]), prev, jnp.array([0.25]), cfg))[0, -7:]
    phase = np.pi * 0.25 * np.array([1, 2, 4])
    np.testing.assert_allclose(knob, [0.25, *np.sin(phase), *np.cos(phase)], atol=1e-6)
    assert ObsConfig(knob_frequencies=0).knob_size == 1


def test_aggressiveness_sampling_and_linear_knobs():
    import jax

    cfg = aggressiveness.AggressivenessConfig()
    a = np.asarray(aggressiveness.sample(cfg, jax.random.PRNGKey(0), 30000))
    assert abs((a == 0).mean() - 1 / 3) < 0.02 and abs((a == 1).mean() - 1 / 3) < 0.02
    assert ((a > 0) & (a < 1)).mean() > 0.3
    knob = aggressiveness.knobs(cfg, jnp.array([0.0, 0.5, 1.0]))
    np.testing.assert_allclose(np.rad2deg(np.arccos(knob["cos_tilt"])), [70, 80, 90], atol=1e-3)
    np.testing.assert_allclose(knob["motor_penalty"], [0.1, 0.05, 0.0], atol=1e-7)
    np.testing.assert_allclose(knob["time_scale"], [0.0, 0.5, 1.0], atol=1e-7)
    np.testing.assert_allclose(knob["progress_speed"], [3.0, 5.65, 8.3], atol=1e-5)
    fixed = aggressiveness.AggressivenessConfig(eval_levels=(0.0, 1.0))
    np.testing.assert_array_equal(aggressiveness.sample(fixed, None, 5), [0, 1, 0, 1, 0])
    with pytest.raises(ValueError):
        aggressiveness.AggressivenessConfig(tilt_deg=(70.0, 190.0))


def test_flight_rules_use_the_tilt_limit_of_each_world():
    import jax
    from crazyflow.sim import Sim
    from jax.scipy.spatial.transform import Rotation as JaxRotation

    from lsy_drone_racing.control.rl_race.env_wrapper import rules

    sim = Sim(n_worlds=3, n_drones=1, control="attitude", freq=500, device="cpu", rng_key=2)
    try:
        cfg = aggressiveness.AggressivenessConfig()
        rules.install(sim, cfg)
        sd = sim.data.replace(
            states=sim.data.states.replace(pos=sim.data.states.pos.at[..., 2].set(1))
        )
        cos_tilt = aggressiveness.knobs(cfg, jnp.array([[0.0], [1.0], [1.0]]))["cos_tilt"]
        sd = rules.reset(sd, jnp.ones((3, 1), bool), cfg, cos_tilt)
        post = jax.jit(sim.step_pipeline["check_actual_pose"])
        # 80 deg roll: fails the 70 deg limit (a = 0), not 90 deg (a = 1); yaw is free.
        angles = jnp.array([[[80.0, 0, 0]], [[80.0, 0, 0]], [[0, 0, 175.0]]])
        quat = JaxRotation.from_euler("xyz", angles, degrees=True).as_quat()
        sd = post(sd.replace(states=sd.states.replace(quat=quat)))
        np.testing.assert_array_equal(rules.failed(sd), [[True], [False], [False]])
        # Failures are latched until the world is reset.
        sd = post(sd.replace(states=sd.states.replace(quat=sim.data.states.quat)))
        np.testing.assert_array_equal(rules.failed(sd), [[True], [False], [False]])
        sd = rules.reset(sd, jnp.array([[True], [False], [False]]), cfg, cos_tilt)
        assert not np.asarray(rules.failed(sd)).any()
        excess = rules.motor_cost(jnp.array([[80.0, 90.0, 100.0, 0.0]]), 100.0, 0.8)
        np.testing.assert_allclose(excess, [(0.25 + 1.0) / 4], atol=1e-6)
    finally:
        sim.close()


def test_action_mapping_limits_and_yaw():
    cfg = ActionConfig(roll_limit_deg=70.0, thrust_min=0.1, thrust_max=0.8)
    cmd = np.asarray(to_command(jnp.array([[1.0, -1.0, 0.5, -1.0], [0.0, 0.5, -1.0, 1.0]]), cfg))
    np.testing.assert_allclose(
        cmd[0], [np.deg2rad(70), -np.deg2rad(70), np.deg2rad(35), 0.1], atol=1e-6
    )
    np.testing.assert_allclose(cmd[1], [0.0, np.deg2rad(35), -np.deg2rad(70), 0.8], atol=1e-6)
    with pytest.raises(ValueError):
        ActionConfig(yaw_limit_deg=95)


def test_reward_events_and_components():
    prev = jnp.array([0, 1, 4, 2])
    passed = jnp.array([1, 1, 5, 3])
    terminated = jnp.array([False, True, False, True])
    ev = rewards.events(prev, passed, terminated, n_seq=5)
    np.testing.assert_array_equal(ev["gates"], [1, 0, 1, 0])  # crash step pays no gate
    np.testing.assert_array_equal(ev["finished"], [False, False, True, False])
    np.testing.assert_array_equal(ev["crashed"], [False, True, False, True])
    cfg = rewards.preset("dense_path")
    knob = dict(time_scale=jnp.ones(4), progress_cap=jnp.full(4, 1.0), motor_penalty=jnp.zeros(4))
    total, comp = rewards.compute(
        cfg, ev, jnp.array([[0, 0, 2.0]] * 4), jnp.array([0.1] * 4), **knob
    )
    np.testing.assert_allclose(comp["progress"], [1.5, 0.0, 1.5, 0.0], atol=1e-6)
    np.testing.assert_allclose(comp["ang_vel"], [-0.01] * 4, atol=1e-7)
    np.testing.assert_allclose(total[2], 10 + 50 - 0.05 - 0.01 + 1.5, atol=1e-5)
    np.testing.assert_allclose(total[1], -20 - 0.05 - 0.01, atol=1e-5)
    assert rewards.preset("race").progress == 0.0
    np.testing.assert_allclose(comp["lap_bonus"], 0.0)  # default: no lap bonus
    # Knob terms: per-world time scale, progress above the cap pays nothing, motor cost.
    _, comp = rewards.compute(
        cfg,
        ev,
        jnp.zeros((4, 3)),
        jnp.array([0.1, 0.1, -0.1, 0.1]),
        time_scale=jnp.array([0.0, 0.5, 1.0, 1.0]),
        progress_cap=jnp.array([0.04, 1.0, 0.04, 1.0]),
        motor_penalty=jnp.array([0.2, 0.0, 0.0, 0.0]),
    )
    np.testing.assert_allclose(comp["time"], [0.0, -0.025, -0.05, -0.05], atol=1e-7)
    np.testing.assert_allclose(comp["progress"], [0.6, 0.0, -1.5, 0.0], atol=1e-6)
    np.testing.assert_allclose(comp["motor_speed"], [-0.2, 0, 0, 0], atol=1e-7)


def test_lap_bonus_pays_only_on_the_finishing_step():
    ev = rewards.events(jnp.array([4, 4, 2]), jnp.array([5, 5, 3]), jnp.zeros(3, bool), n_seq=5)
    cfg = rewards.preset("race", lap_bonus=20.0, lap_ref=4.0)
    seconds = jnp.array([3.5, 4.2, 1.0])
    knob = dict(time_scale=jnp.ones(3), progress_cap=jnp.ones(3), motor_penalty=jnp.zeros(3))
    _, comp = rewards.compute(cfg, ev, jnp.zeros((3, 3)), jnp.zeros(3), seconds, **knob)
    np.testing.assert_allclose(comp["lap_bonus"], [10.0, -4.0, 0.0], atol=1e-5)


def test_path_potential_penalizes_passing_beside_the_gate():
    args = (GATES_POS, GATES_QUAT, SEQUENCE, DIRECTION, jnp.array([1]), START)
    before = jnp.array([[2.5, 0.0, 1.0]])  # on the path, 0.5 m before gate 1 (x = 3)
    through = jnp.array([[3.2, 0.0, 1.0]])  # beyond the plane, through the opening
    beside = jnp.array([[3.2, 1.4, 1.0]])  # beyond the plane, 1.4 m beside the opening
    plain = [float(path.arc_progress(*args, before, p)[0]) for p in (through, beside)]
    assert plain[0] == pytest.approx(plain[1], abs=1e-3)  # arc alone cannot tell them apart
    shaped = [
        float(path.arc_progress(*args, before, p, lateral_weight=1.0)[0]) for p in (through, beside)
    ]
    assert shaped[0] - shaped[1] == pytest.approx(np.hypot(0.2, 1.4) - 0.2, abs=1e-2)
    # A constant offset parallel to the path costs nothing.
    side_a, side_b = jnp.array([[1.8, 0.3, 1.0]]), jnp.array([[2.2, 0.3, 1.0]])
    gain = float(path.arc_progress(*args, side_a, side_b, lateral_weight=1.0)[0])
    assert gain == pytest.approx(0.4, abs=1e-2)


def test_noise_scale_scales_only_the_sampling_std():
    from lsy_drone_racing.control.rl_race.network import NetworkConfig

    params = jnp.concatenate([jnp.zeros(3), jnp.full(3, 0.5)])[None]
    stds = [
        NetworkConfig(noise_scale=s)
        .factory(knob_size=1)(4, 3, preprocess_observations_fn=lambda x, _: x)
        .parametric_action_distribution.create_dist(params)
        .scale
        for s in (1.0, 0.5)
    ]
    np.testing.assert_allclose(stds[1], 0.5 * stds[0], rtol=1e-6)


def test_lr_schedule_freeze_warmup_decay():
    from lsy_drone_racing.control.rl_race.optim import lr_schedule

    s = lr_schedule(1.0, freeze_steps=10, warmup_steps=10, decay_steps=100, final_lr_factor=0.1)
    np.testing.assert_allclose(
        [float(s(t)) for t in (0, 9, 15, 20, 70, 120, 500)],
        [0.0, 0.0, 0.5, 1.0, 0.55, 0.1, 0.1],
        atol=1e-6,
    )
    constant = lr_schedule(2.0)
    assert float(constant(0)) == float(constant(10**6)) == 2.0


def test_separate_lr_applies_the_schedule_to_updates():
    """With a constant gradient, Adam's update size equals the scheduled learning rate."""
    from brax.training.agents.ppo.losses import PPONetworkParams

    from lsy_drone_racing.control.rl_race.optim import separate_lr

    params = PPONetworkParams(policy={"w": jnp.zeros(2)}, value={"w": jnp.zeros(2)})
    grads = PPONetworkParams(policy={"w": jnp.ones(2)}, value={"w": jnp.ones(2)})
    opt = separate_lr(
        1e-4, 3e-4, max_grad_norm=None, warmup_steps=10, decay_steps=100, final_lr_factor=0.1
    )
    state = opt.init(params)
    sizes = []
    for _ in range(130):
        upd, state = opt.update(grads, state, params)
        sizes.append((float(-upd.policy["w"][0]), float(-upd.value["w"][0])))
    for step, (pol, val) in {
        5: (0.5e-4, 1.5e-4),
        10: (1e-4, 3e-4),
        60: (0.55e-4, 1.65e-4),
        129: (1e-5, 3e-5),
    }.items():
        np.testing.assert_allclose(sizes[step], (pol, val), rtol=1e-3)


def test_four_action_independent_limits_and_history():
    cfg = ActionConfig(
        roll_limit_deg=20, pitch_limit_deg=40, yaw_limit_deg=70, thrust_min=0.1, thrust_max=0.9
    )
    command = to_command(jnp.array([[2.0, -2.0, 0.5, 0.0]]), cfg)
    np.testing.assert_allclose(
        command, [[np.deg2rad(20), -np.deg2rad(40), np.deg2rad(35), 0.5]], atol=1e-6
    )
    previous = jnp.array([[0.1, 0.2, -0.3, 0.4]])
    features = encode(_raw([0.0, 0.0, 1.0]), previous, jnp.ones(1), ObsConfig())
    assert features.shape == (1, 56)
    np.testing.assert_allclose(features[0, 18:22], previous[0])
    with pytest.raises(ValueError, match="four actions"):
        to_command(jnp.zeros((1, 3)), cfg)


def test_thrust_fraction_config_and_physical_bounds():
    from lsy_drone_racing.control.rl_race.train import env_config

    cfg = env_config("race", 70, 60, 50, 0.5, 750, thrust_min_fraction=0.2, thrust_max_fraction=0.8)
    assert cfg.action.thrust_min_fraction == 0.2
    assert cfg.action.thrust_max_fraction == 0.8
    for low, high in [(-0.1, 1), (0, 1.1), (0.8, 0.2), (0.5, 0.5)]:
        with pytest.raises(ValueError, match="Thrust fractions"):
            ActionConfig(thrust_min_fraction=low, thrust_max_fraction=high)


def test_network_config_factory_preserves_brax_networks():
    import jax
    from brax.training.agents.ppo import networks as ppo_networks

    from lsy_drone_racing.control.rl_race.network import NetworkConfig

    identity = lambda x, _: x  # noqa: E731
    key, x = jax.random.PRNGKey(17), jax.random.normal(jax.random.PRNGKey(3), (5, 56))
    plain = NetworkConfig((32, 32), (32,), "swish", film=False).factory(7)(56, 4, identity)
    brax = ppo_networks.make_ppo_networks(
        56,
        4,
        identity,
        policy_hidden_layer_sizes=(32, 32),
        value_hidden_layer_sizes=(32,),
        activation=jax.nn.swish,
    )
    for net in ("policy_network", "value_network"):
        ours, theirs = getattr(plain, net).init(key), getattr(brax, net).init(key)
        for a, b in zip(jax.tree.leaves(ours), jax.tree.leaves(theirs), strict=True):
            np.testing.assert_array_equal(a, b)
    # FiLM layers start at zero: the initial policy equals the plain MLP, and only the knob
    # features (last 7 inputs) drive the FiLM scale and shift.
    film = NetworkConfig((32, 32), (32,), "swish", film=True).factory(7)(56, 4, identity)
    params = film.policy_network.init(key)
    assert sorted(params["params"]) == ["film_0", "film_1", "hidden_0", "hidden_1", "hidden_2"]
    assert params["params"]["film_0"]["kernel"].shape == (7, 64)
    np.testing.assert_allclose(
        film.policy_network.apply(None, params, x),
        plain.policy_network.apply(None, plain.policy_network.init(key), x),
        atol=1e-6,
    )
    with pytest.raises(ValueError, match="positive"):
        NetworkConfig((0,), (32,))
    with pytest.raises(ValueError, match="noise_scale"):
        NetworkConfig(noise_scale=0)
