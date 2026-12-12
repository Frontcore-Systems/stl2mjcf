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

## Assembly vs separate

- `assembly` (default): every STL becomes a geom of one body, at its CAD position. Use it for a vehicle exported as several parts, like `inference-suite/assets/meshes/xtail`.
- `separate`: every STL becomes its own body, placed where it sits in the CAD frame. Use it for loose objects, or as a start for an articulated model where you add the joints yourself.

## Using the result in another model

Include the generated body in your own scene with MuJoCo's `<attach>` or `mjSpec.attach`, or copy the `<body>` block and the `<asset>` entries. Mesh paths are relative to the model file through `meshdir="meshes"`.

## Tests

```bash
python -m pytest -q tests
```
