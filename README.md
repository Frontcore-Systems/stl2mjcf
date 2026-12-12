# stl2mjcf

Convert STL parts into an MJCF model that loads directly in MuJoCo.

```bash
python stl_to_mjcf.py part.stl --mass 0.065 -o out/          # one part
python stl_to_mjcf.py meshes/frame/ --mass 0.5 -o out/       # a folder: one assembled body
python stl_to_mjcf.py a.stl b.stl --mode separate -o out/    # one body per part
```

Output:

```
out/
├── <name>.xml        model: meshes, materials, body with freejoint and explicit inertial
├── scene.xml         the same model on a floor with a light, ready for `python -m mujoco.viewer`
└── meshes/           cleaned binary STLs in metres, z up, plus CoACD pieces if asked
```

Requires `numpy` and `mujoco` (the `drone` conda env has both). `--collision coacd` also needs `pip install coacd`.

## What it does

1. **Reads** binary and ASCII STL.
2. **Units**: `--units mm|cm|m|in`. With `auto`, a part larger than 5 units is taken as mm, so check the printed guess.
3. **Up axis**: `--up y` rotates a y-up CAD export onto MuJoCo's z up.
4. **Cleans** the mesh: welds duplicate vertices, drops collapsed and duplicate faces, makes the winding consistent, and turns inside-out shells outwards. Open meshes are reported.
5. **Mass and inertia** are computed from the mesh and written as `<inertial fullinertia=...>`. They match MuJoCo's `inertia="exact"` to float precision.
   - `--mass KG`: the total, split between parts by volume. `--part-mass motor=0.065` pins one part (repeatable).
   - `--density` (default 1240 kg/m³, PLA) when no mass is given.
   - Open meshes are treated as a shell of `--shell-thickness` (default 1 mm).
6. **Origin** (`--origin`): `com` (default), `cad`, `bottom` (bbox bottom centre), `center`.
7. **Joint** (`--joint`): `free` (default) for drones and loose objects; `none` fixes the body to the world for obstacles and props of a scene.
8. **Collision** (`--collision`), on group 3, with the visual mesh on group 2:
   - `hull` (default): MuJoCo's convex hull of each part. Concave parts collide as their hull.
   - `coacd`: convex decomposition. Contacts follow the real shape but compilation is slower.
   - `box`: one tight box per part, the cheapest and most stable contact.
   - `none`: visual only.
9. **Check**: loads the model, prints mass and principal inertia, and for a free body drops it 5 cm in `scene.xml` for 2 s to catch exploding contacts.

## Vehicles: rotors, control surfaces, sensors

An STL has no idea where the motors are or which part is an aileron. A vehicle spec
(TOML) says it, and the script adds the parts that make the model fly:

```bash
python stl_to_mjcf.py --init-spec quadcopter -o my_quad.toml     # commented template
python stl_to_mjcf.py parts/ --spec my_quad.toml -o out/
```

Positions in the spec are in the units and frame of the STL files, so you can read them
off the CAD. A rotor `pos` can also be a part name: the top of that part along the rotor axis.

| Spec section | Adds |
|---|---|
| `[vehicle]` | `type = "quadcopter"` or `"fixedwing"` names the root body as inference-suite expects; any CLI option (units, mass, origin, ...) as a default |
| `[parts]` | fixed masses by part name |
| `[[point_mass]]` | masses without an STL (motors, battery, electronics), as boxes |
| `[rotor_model]` | thrust and torque constants, motor lag, speed limits, prop size |
| `[[rotor]]` | `propeller_N` body with `propeller_N_spin`, site `rotor_N`, actuators `motor_N` (speed) and `thrust_N` (force + reaction torque) |
| `[servo]`, `[[surface]]` | hinged body per surface with a `servo_<name>` position actuator tuned from its hinge inertia |
| `[imu]` | site `imu` with gyro and accelerometer sensors (default at the centre of mass) |
| `[[camera]]` | cameras from a look direction, up direction and uptilt |

The rotor and servo constants go into `<custom>` with the names inference-suite reads, so
`viewer/rotor_model.py` (`RotorModel`), `viewer/prop_model.py` and
`viewer/plane_actuators.py` (`PlaneActuators`) drive the generated models as they are.
MuJoCo cannot make a force from omega², so the thrust law runs outside the model, as in
those files: `thrust_N.ctrl = k_thrust * omega_N^2` before every step.

Extra checks with a spec:

- **Servos**: every surface is driven to full throw and must get there within 0.5 s.
- **Hover** (rotors pointing up): thrusts that cancel the moments about the centre of mass
  are solved, held at 1.3x the weight for 1 s, and the vehicle must climb without tipping.
  Wrong spin directions or a centre of mass outside the rotors fail here.
- **Prop overlap**: a warning when two prop discs overlap.

Examples, built from the inference-suite meshes:

```bash
python stl_to_mjcf.py ../inference-suite/assets/meshes/frame --spec examples/frame_quad.toml -o out/frame_quad
python stl_to_mjcf.py ../inference-suite/assets/meshes/xtail --spec examples/xtail.toml -o out/xtail_fw
```

Not generated yet: the strip aerodynamics tables of the fixed wing (`aero_*` in
`mjcf/xtail/fixedwing.xml`). Use `PlaneActuators(model, aero=False)` or MuJoCo's fluid model.

## Assembly vs separate

- `assembly` (default): every STL becomes a geom of one body, at its CAD position. Use it for a vehicle exported as several parts, like `inference-suite/assets/meshes/xtail`.
- `separate`: every STL becomes its own body, placed where it sits in the CAD frame. Use it for loose objects, or as a start for an articulated model where you add the joints yourself.

## Using the result in another model

Include the generated body in your own scene with MuJoCo's `<attach>` or `mjSpec.attach`, or copy the `<body>` block and the `<asset>` entries. Mesh paths are relative to the model file through `meshdir="meshes"`.

## Code layout

| File | What it does |
|---|---|
| `stl_to_mjcf.py` | Command line, and `convert()`, which runs the steps below in order, one function each |
| `mesh.py` | STL reading and writing, mesh repair, volume, centre of mass and inertia. Knows nothing about vehicles |
| `spec.py` | Vehicle spec: allowed sections and keys, loading and checking, merging with the command line |
| `mjcf.py` | Writes the XML: bodies, geoms, actuators, sensors, `<custom>` constants |
| `checks.py` | After writing: load, drop, servo and hover checks; `log` and `warn` |
| `templates/` | Spec templates that `--init-spec` copies |

Steps in `convert()`:

| Step | Function | File |
|---|---|---|
| 0 Options | `load_spec`, `resolve`, `model_names` | `spec.py`, `stl_to_mjcf.py` |
| 1–2 Read and repair | `load_parts` → `read_stl`, `clean` | `stl_to_mjcf.py` → `mesh.py` |
| 3 Rotors, surfaces, point masses | `apply_spec`, `anchor_point` | `stl_to_mjcf.py` |
| 4 Masses | `assign_masses` → `mass_props` | `stl_to_mjcf.py` → `mesh.py` |
| 5 Origin | `place_origin` | `stl_to_mjcf.py` |
| 6 Inertia of each body | `moving_bodies`, `build_bodies`, `imu_and_cameras` → `combine`, `shift_inertia` | `stl_to_mjcf.py` → `mesh.py` |
| 7–10 Write | `write_outputs` → `build_xml`, `body_lines`, `actuator_lines`, ... | `stl_to_mjcf.py` → `mjcf.py` |
| 11 Check | `check`, `check_servos`, `check_hover` | `checks.py` |

## Tests

```bash
python -m pytest -q tests
```
