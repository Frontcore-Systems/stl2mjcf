"""Checks after writing: load the model in MuJoCo, drop it, swing the servos and hover.

Also the console output helpers, log and warn.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from mjcf import fmt


def log(msg: str) -> None:
    print(msg, flush=True)


def warn(msg: str) -> None:
    print(f"  WARNING: {msg}", flush=True)


def check_vehicle(v: dict) -> None:
    n = len(v["rotors"])
    d = v["diameter"]
    for i, a in enumerate(v["rotors"]):
        for b in v["rotors"][i + 1:]:
            gap = float(np.linalg.norm(a.hub - b.hub))
            if d and gap < d:
                warn(f"the discs of rotors {a.index} and {b.index} overlap: hubs {gap * 1000:.1f} mm apart, "
                     f"prop diameter {d * 1000:.1f} mm")
    if v["type"] == "quadcopter" and n != 4:
        warn(f"inference-suite's RotorModel drives exactly 4 rotors; this quadcopter has {n}")
    if v["type"] == "fixedwing":
        if n != 1:
            warn(f"inference-suite's PropModel drives one prop (rotor 1); this fixed wing has {n}")
        if not v["surfaces"]:
            warn("a fixed wing without [[surface]] entries has nothing to steer with")
        warn("the strip aero tables (aero_*) are not generated: use PlaneActuators(model, aero=False) "
             "or MuJoCo's fluid model until they are added")
    if v["type"] == "quadcopter" and v["surfaces"]:
        warn("a quadcopter with control surfaces: the quad viewer ignores their servos")


def check(model_path: Path, scene_path: Path | None, bodies, v: dict, args) -> None:
    import mujoco

    model = mujoco.MjModel.from_xml_path(str(model_path))
    log(f"Check: {model_path.name} loads ({model.nbody - 1} bodies, {model.ngeom} geoms, {model.nmesh} meshes, "
        f"{model.nu} actuators)")
    for b in bodies:
        bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, b["name"])
        eig = np.sort(np.linalg.eigvalsh(b["inertia"]))
        log(f"  {b['name']}: mass {model.body_subtreemass[bid]:.6g} kg with children, "
            f"principal inertia {fmt(model.body_inertia[bid])} kg m^2")
        if eig[0] + eig[1] < eig[2] * (1 - 1e-6):
            warn(f"{b['name']}: inertia breaks the triangle inequality; MuJoCo may reject or rebalance it")
    if scene_path is None or args.joint != "free":
        return
    scene = mujoco.MjModel.from_xml_path(str(scene_path))
    data = mujoco.MjData(scene)
    for _ in range(int(2.0 / scene.opt.timestep)):
        mujoco.mj_step(scene, data)
    if not np.all(np.isfinite(data.qpos)):
        warn("drop test diverged (NaN state); try --collision box or a larger mass")
        return
    speed = float(np.abs(data.qvel[:6]).max())
    state = "settled" if speed < 0.05 else f"still moving (max |qvel| {speed:.3g})"
    log(f"Check: drop test in scene.xml for 2 s: {state}, height {data.qpos[2]:.4g} m")
    if v["surfaces"]:
        check_servos(scene, data, v)
    if v["rotors"] and all(r.axis[2] > 0.95 for r in v["rotors"]):
        check_hover(scene, data, v)


def check_servos(model, data, v) -> None:
    import mujoco

    throw = float(v["servo"]["throw"])
    worst = 0.0
    for s_ in v["surfaces"]:
        data.actuator(f"servo_{s_.name}").ctrl = throw
    for _ in range(int(0.5 / model.opt.timestep)):
        mujoco.mj_step(model, data)
    for s_ in v["surfaces"]:
        worst = max(worst, abs(data.joint(s_.name).qpos[0] - throw))
        data.actuator(f"servo_{s_.name}").ctrl = 0
    ok = "ok" if worst < 0.05 * throw else "OFF"
    log(f"Check: servos at full throw {throw:.3g} rad after 0.5 s: worst error {worst:.3g} rad ({ok})")


def check_hover(model, data, v) -> None:
    """Hold 1.3x the weight for 1 s with thrusts that cancel the moments about the centre of
    mass, as a flight controller would, and check that the vehicle climbs without tipping.
    This tests the rotor positions, the spin directions and the signs of the reaction torques."""
    import mujoco

    rm = v["rotor_model"]
    k_t, k_q = float(rm["k_thrust"]), float(rm["k_torque"])
    root = model.body(v["root"]).id
    mujoco.mj_forward(model, data)
    rot = data.xmat[root].reshape(3, 3)
    com = rot.T @ (data.subtree_com[root] - data.xpos[root])
    weight = float(model.body_subtreemass[root] * -model.opt.gravity[2])
    # Columns: force along z and moment about the com of each rotor per newton of thrust.
    cols = []
    for r in v["rotors"]:
        moment = np.cross(r.hub - com, r.axis) - r.spin * (k_q / k_t) * r.axis
        cols.append([r.axis[2], *moment])
    alloc = np.array(cols).T
    target = np.array([1.3 * weight, 0.0, 0.0, 0.0])
    thrust, *_ = np.linalg.lstsq(alloc, target, rcond=None)
    residual = float(np.abs(alloc @ thrust - target).max())
    if residual > 1e-6 * weight or thrust.min() < 0:
        warn(f"hover test: no thrust split holds the vehicle level (thrusts {fmt(thrust)} N, residual "
             f"{residual:.3g}): is the centre of mass outside the rotors, or are the spins unbalanced?")
        return
    omega = np.sqrt(thrust / k_t)
    if omega.max() > float(rm["omega_max"]):
        warn(f"hover test: the rotors cannot lift {weight / 9.81:.3g} kg (need {omega.max():.0f} rad/s, "
             f"omega_max {float(rm['omega_max']):.0f})")
        return
    motors = [model.actuator(f"motor_{r.index}").id for r in v["rotors"]]
    thrusts = [model.actuator(f"thrust_{r.index}").id for r in v["rotors"]]
    dofs = [model.jnt_dofadr[model.joint(f"propeller_{r.index}_spin").id] for r in v["rotors"]]
    z0 = data.qpos[2]
    for _ in range(int(1.0 / model.opt.timestep)):
        data.ctrl[motors] = omega
        data.ctrl[thrusts] = k_t * data.qvel[dofs] ** 2
        mujoco.mj_step(model, data)
    up = np.zeros(9)
    mujoco.mju_quat2Mat(up, data.qpos[3:7])
    tilt = float(np.degrees(np.arccos(np.clip(up[8], -1, 1))))
    climbed = data.qpos[2] - z0
    ok = "ok" if climbed > 0.1 and tilt < 15 else "CHECK THE ROTOR LAYOUT AND SPINS"
    log(f"Check: hover test, thrusts {fmt(np.round(thrust, 3))} N for 1.3x weight, 1 s: climbed {climbed:.3g} m, "
        f"tilt {tilt:.3g} deg, yaw rate {data.qvel[5]:.3g} rad/s ({ok})")
