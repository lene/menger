# Menger — Usage & Rendering

**Version**: 0.9.1
**Last Updated**: October 2026

← [Quick Start](quickstart.md) | [User Guide Index](../USER_GUIDE.md)

---

## Basic Usage

### Running the Application

Menger has a single renderer: NVIDIA OptiX GPU ray tracing. Every run needs **something to
render** — either `--objects` (one or more objects described on the command line) or `--scene`
(a scene written in the Scala DSL). A run with neither exits with
`Error: SceneConfig must provide objectSpecs`.

```bash
# From a source checkout (quote the whole argument list after "run")
sbt "run --objects type=sphere"

# From a packaged release
./menger-app-0.9.1/bin/menger-app --objects type=sphere

# Examples
sbt "run --objects type=sponge:level=2"                  # Level 2 Menger sponge
sbt "run --objects type=sphere --width 1920 --height 1080"      # HD window
sbt "run --scene glass-sphere"                                  # Built-in DSL scene
sbt "run --objects type=sphere:material=glass --headless --save-name sphere.png"  # Render to file, no window
```

**Important**: With `sbt`, always quote the entire argument list after `run`.

> **Upgrading from 0.8.x or earlier?** The `--optix` flag is gone (OptiX is now the only
> renderer, and passing `--optix` fails with `Unknown option 'optix'`). The old real-time
> LibGDX rasterizer and the single-object flags `--object`, `--radius`, `--scale`, `--center`
> and `--ior` were removed too — use `--objects type=...:size=...:pos=...:ior=...` instead.

### Command-Line Options

`menger-app --help` prints the authoritative, grouped list. The most-used options:

#### General Options

```bash
--timeout <seconds>          # Auto-exit after N seconds (short form: -t). 0 = stay open
--width <pixels>             # Window/image width (default: 800)
--height <pixels>            # Window/image height (default: 600)
--save-name <file>           # Save the rendered image; use a % pattern for frame sequences
--headless                   # Render without showing a window (requires --save-name)
--stats                      # Print ray tracing statistics
--stats-json <file>          # Write last-frame statistics as JSON (implies --stats)
--log-level <level>          # ERROR, WARN, INFO, DEBUG or TRACE
--display <:N>               # Render on a specific X11 display (re-execs with DISPLAY set)
--cross                      # Show an XYZ coordinate cross (--cross-length/-thickness/-material)
```

> **`-t` vs `--t`:** the short option `-t` is `--timeout`. The long option `--t` is the
> animation freeze-frame value (see [Advanced Features](advanced.md)). They are unrelated.

#### Objects and Scenes

```bash
--objects <spec>             # Repeatable: type=TYPE[:key=value...]  (see "Object Types" below)
--scene <name|class|file>    # DSL scene: short name, class name, or path to a .scala file
                             # --scene and --objects are mutually exclusive
```

Common `--objects` keys: `pos=x,y,z`, `size=S`, `color=#RRGGBB`, `material=PRESET`,
`ior=I` (1.0 = opaque, 1.5 = glass, 2.42 = diamond), `texture=FILE`, `emission=E`,
`film-thickness=NM`, `level=L` (sponges). Examples:

```bash
--objects type=sphere:ior=1.5:size=1.5
--objects type=sponge:level=3:material=gold --objects type=sphere:pos=2,0,0
```

#### 4D Objects

4D objects (`tesseract`, `tesseract-sponge`, the regular
4-polytopes, …) are projected into 3D. Rotation and projection are set **per object** in the
`--objects` spec:

```bash
--objects type=tesseract:rot-xw=30:rot-yw=45     # Rotation in the XW / YW / ZW planes (degrees)
--objects type=tesseract:eye-w=4:screen-w=2      # 4D projection eye / screen distance, in units of size
--objects type=tesseract:scale=1,1,1,0.5         # Per-axis scale after size: w at half depth
```

`scale=a,b,c,d` is four factors >= 0 (default `1,1,1,1`); `scale=1,1,1,0` flattens a tesseract
to a cube, and animating the last factor from 0 to 1 grows the tesseract out of it. It replaces
the old `w-scale=` key, which is rejected.

The global flags `--rot-x-w`, `--rot-y-w`, `--rot-z-w` (or the shorthand `--rotation-4d XW,YW,ZW`)
and `--rot-x`, `--rot-y`, `--rot-z` add a rotation to **every** object on top of its own.

The command line stays 4D. Rotating a 4D object in 5D to 8D (`ProjectionSpec`) is DSL only:
see [the DSL reference](dsl-reference.md) and the `TesseractToPenteract` example. The window's
Shift+drag rotation and the Shift+scroll eye change do not apply to such an object.

The cube of 4 to 8 dimensions (tesseract, penteract, hexeract, ...) is DSL only too:
`Hypercube(dimension = N)`, with film faces and one tube per edge like the tesseract, seen
through a `ProjectionSpec` of at least N dimensions. See [the DSL reference](dsl-reference.md)
and the `HexeractTurning` example. Its `scale` extrudes it along the newest axis: the
`PenteractFold` example unfolds a penteract out of a tesseract.

The Menger sponge of 4 to 8 dimensions is DSL only as well: `HypercubeSponge(dimension = N,
level, maxCentreCoordinates = k)`, with fractional levels like the 4D sponges. The highest level falls with the dimension, as the number of faces
grows steeply. See [the DSL reference](dsl-reference.md) and the `PenteractSpongeBreath` example.

#### Removed flags

`--sponge-type`, `--level` (outside `--animate`), `--lines`, `--color`, `--face-color`,
`--line-color`, `--projection-screen-w` and `--projection-eye-w` were removed -- they parsed
but never affected the rendered image. Use the per-object `--objects` keys instead
(`level=`, `color=`, `eye-w=`, `screen-w=`). `--antialias-samples` was kept: it sets the MSAA
sample count for the interactive window's back buffer (headless renders always use
`--antialiasing` instead).

#### Camera, Lighting, Quality, Scene

```bash
# Camera
--camera-pos <x,y,z>         # Camera position (default: 0,0.5,3)
--camera-lookat <x,y,z>      # Camera look-at target (default: 0,0,0)
--camera-up <x,y,z>          # Camera up vector (default: 0,1,0)

# Lighting
--light <spec>               # Add light (repeatable, max 8)
                             # Types: directional:x,y,z[:i[:c]], point:x,y,z[:i[:c]],
                             #        area:px,py,pz:nx,ny,nz:radius[:samples[:i[:c[:shape]]]]
                             # directional x,y,z = direction the light travels

# Quality
--antialiasing               # Enable recursive adaptive antialiasing
--aa-max-depth <int>         # AA recursion depth (1-4, default: 2)
--aa-threshold <float>       # AA edge threshold (0.0-1.0, default: 0.1)
--max-ray-depth <int>        # Bounce / refraction recursion depth (1..5, default: 5)
--allow-uniform-render       # Disable the failed-render diagnostic (see "Render health checks")
--denoise                    # Apply OptiX AI denoiser to the accumulated frame (it sees tone-mapped values)
--no-denoise                 # Force denoising off, even if a DSL scene enables it
--accumulation-frames <int>  # Temporal accumulation count (default: 1, >=1). >1 averages N frames
--ambient <spec>             # Ambient fill: constant | occlusion[:samples[:radius]] (see "Ambient light")

# Scene
--plane <spec>               # Ground plane, e.g. y:-2 (no plane unless given)
--plane-color <spec>         # Plane color (solid: RRGGBB, checkered: RRGGBB:RRGGBB)
--plane-material <name>      # Plane material preset (chrome, gold, glass, …)
--transparent-shadows        # Colored shadow tinting through transparent objects (--caustics
                             # turns it on; DSL scenes default to Auto, see Transparent Shadows)
--env-map <file.hdr>         # HDR equirectangular environment map (image-based lighting)
--fog density=D:color=r,g,b  # Depth-cue fog
--texture-dir <dir>          # Base directory for texture= files
--max-instances <n>          # Instance budget (1-65536; default 64, raised automatically when the
                             # scene needs more, in the window and in frame/video export)
```

### Interactive Controls

Without `--headless`, Menger opens a window and keeps refining the image. Controls:

**Mouse Controls:**
- **Left Click + Drag**: Rotate camera view around the scene
- **Right Click + Drag**: Pan camera
- **Scroll Wheel**: Zoom in/out

**Keyboard Shortcuts:**
- **ESC**: Reset 4D view to initial state (rotation and projection)
- **Ctrl + Q**: Exit application
- **C**: Toggle coordinate cross visibility

**4D Rotation (Tesseract/4D objects):**

*Keyboard Controls:*
- **Shift + LEFT/RIGHT arrows**: Rotate tesseract in XW plane
- **Shift + UP/DOWN arrows**: Rotate tesseract in YW plane
- **Shift + PAGE_UP/PAGE_DOWN**: Rotate tesseract in ZW plane

*Mouse Controls:*
- **Shift + Left Drag (horizontal)**: Rotate tesseract in XW plane
- **Shift + Left Drag (vertical)**: Rotate tesseract in YW plane
- **Shift + Right Drag (vertical)**: Rotate tesseract in ZW plane

**4D Projection Adjustment:**
- **Shift + Scroll Wheel**: Adjust the 4D eye distance (`eyeW`). Scroll up = move the 4D viewpoint further away (flatter projection); scroll down = move closer (more perspective distortion).

**Note**: 4D rotation and projection changes trigger a scene rebuild and re-render. The tesseract will visibly change shape as it rotates through 4D space.

**One interactive window at a time:** only one interactive render session may run at once
(guarded by a lock file, see `--render-lock-path`). A second interactive start is refused,
not queued. Headless renders are not affected.

---

## Rendering Modes

All rendering goes through NVIDIA OptiX ray tracing (physically based refraction, shadows,
reflections, caustics, PBR materials). What changes between runs is only *where the result
goes*:

| Mode | How to select | Use for |
|------|---------------|---------|
| Interactive window | default | Exploring a scene with the mouse/keyboard controls above; the image keeps refining while the view is still |
| Headless still | `--headless --save-name out.png` | Scripts, CI, remote machines (combine with `xvfb-run` on machines without a display) |
| Frame sequence / video | `--frames N --save-name f%03d.png [--video out.mp4]` or `--animate ...` | Animations (see [Advanced Features](advanced.md)) |
| Animation preview | `--scene <animated scene> --preview` | Scrubbing the `t` parameter interactively before rendering frames |

**Requirements and limits:** an NVIDIA GPU with a working OptiX-capable driver on Linux.
Render time ranges from interactive (simple scenes) to minutes per frame (high sponge levels,
caustics, many AA/accumulation passes).

**Examples:**
```bash
# Glass sphere with refraction
sbt "run --objects 'type=sphere:ior=1.5:size=1.5'"

# High-quality Menger sponge with shadows and antialiasing on a checkered floor
sbt "run --objects 'type=sponge:level=2' \
    --antialiasing --plane y:-2 --plane-color ffffff:808080"

# Same, rendered straight to a file on a machine without a display
__GL_THREADED_OPTIMIZATIONS=0 xvfb-run -a ./menger-app-0.9.1/bin/menger-app \
    --objects 'type=sponge:level=2' --antialiasing --plane y:-2 \
    --headless --save-name sponge.png
```

#### Caustics — Progressive Photon Mapping (Sprint 33)

Caustics — the bright patterns where light focuses through glass — are rendered with
physically-correct Progressive Photon Mapping, validated against pbrt-v4. Enable with
`--caustics`; budget flags trade quality for speed:

```bash
# Glass sphere casting a caustic on the floor
menger-app --objects 'type=sphere:ior=1.5' --caustics --plane y:-2 \
       --light point:0,10,0:500

# Higher photon budget for a sharp, visible caustic (slower)
menger-app --objects 'type=sphere:ior=1.5' --caustics \
       --caustics-photons 500000 --caustics-iterations 20 --plane y:-2
```

| Flag | Default | Effect |
|------|---------|--------|
| `--caustics` | off | Enable PPM caustics |
| `--caustics-photons N` | 100000 | Photons per PPM iteration |
| `--caustics-iterations N` | 10 | PPM iterations (quality up, time up) |
| `--caustics-radius F` | auto | Initial gather radius (auto-derived from scene geometry) |
| `--caustics-alpha F` | 0.7 | Radius reduction factor per iteration |
| `--caustics-intensity F` | 1.0 | Caustic radiance factor before tone mapping, in (0, 100]; more photons do not brighten, this strengthens (the display clamps) |

The defaults are tuned for fast iteration, not visibility — at the default budget the caustic
is present in the data but visually faint. For any image meant to *show* a caustic to a human,
raise the budget (e.g. `--caustics-photons 500000 --caustics-iterations 20`). Frosted/rough
glass (`roughness=VALUE`) spreads the caustic; dispersive glass (`material=glass-dispersive`,
`dispersion=N`) splits it into a spectrum. See [Caustics Implementation](../caustics/CAUSTICS.md).

#### Recursion Depth (`--max-ray-depth`, Sprint 18.5)

`--max-ray-depth N` controls how many bounce / refraction recursions a single
camera ray may take inside the OptiX pipeline. Default is 5; the supported
range is 1..8. Increase the value when rendering deep glass stacks or chains
of internal reflections that would otherwise terminate as black:

```bash
# Five stacked glass spheres — needs depth ≥ 6 to see through all of them
menger --objects 'type=sphere:ior=1.5:x=-1' \
       --objects 'type=sphere:ior=1.5:x=-0.5' \
       --objects 'type=sphere:ior=1.5:x=0' \
       --objects 'type=sphere:ior=1.5:x=0.5' \
       --objects 'type=sphere:ior=1.5:x=1' \
       --max-ray-depth 8
```

Lower values render faster but truncate refractive light paths sooner.
Existing reference images are unchanged at the default; the flag only opts in
to a deeper traversal.

#### Render Health Checks (Sprint 18.6)

When a frame is saved, Menger inspects the pixel buffer and refuses to write
a PNG that consists entirely of one colour (≥ 99 % of pixels within ε of a
single RGB value). This catches the "all-red error fill / all-black no-trace
/ all-blue clear-colour" failure modes that otherwise produce silently broken
reference images. The CLI exits with status 2 and logs:

```
Failed render: all pixels are approximately (R,G,B); CLI args: …
```

Pass `--allow-uniform-render` if a uniform output is intentional (e.g. a
clear-colour smoke test). For the broader debugging method, use the
`debugging-rendering-bugs` skill.

---

## Geometry Types

### 3D Objects

#### Basic Primitives

**Sphere** (`--objects 'type=sphere'`)
- Analytical sphere (IS program — no triangle mesh, arbitrary precision)
- Supports all material properties
- Example: `sbt "run --objects 'type=sphere:size=1.5'"`

**Cone** (`--objects 'type=cone'`) — *Sprint 19.3*
- Analytical cone (IS program — no triangle mesh)
- Apex at origin, opens along +Y axis by default
- Supports all material properties and 3D rotation
- Example: `sbt "run --objects 'type=cone:size=1.0:material=chrome'"`

**Cylinder** (`--objects 'type=cylinder'`) — *Sprint 38*
- Analytical capped cylinder (IS program — no triangle mesh)
- Centred on `pos`, `size` high along +Y, radius `size / 2` by default; `p0=x,y,z` and
  `p1=x,y,z` together (centres of the end caps) and `radius=R` place it explicitly
- Opaque materials only: a transparent material renders opaque, one with an IOR above 1.05
  (e.g. glass, plastic) receives no caustic; no image textures or texture maps. Procedural
  textures work; the object-local one follows `pos`/`size`, not `p0`/`p1`
- Example: `sbt "run --objects 'type=cylinder:p0=0,-0.1,0:p1=0,0,0:radius=1.5:material=matte'"`

**Cube** (`--objects 'type=cube'`)
- Triangle mesh cube
- Supports textures and all materials
- Example: `sbt "run --objects 'type=cube:size=0.5'"`

#### Platonic Solids — *Sprint 19.1*

All four remaining Platonic solids are available as triangle mesh primitives.
Each is unit-sphere normalized (vertices on sphere of radius `size`).

**Tetrahedron** (`--objects 'type=tetrahedron'`)
- 4 triangular faces, 4 vertices, 6 edges
- Example: `sbt "run --objects 'type=tetrahedron:size=1.2:material=gold'"`

**Octahedron** (`--objects 'type=octahedron'`)
- 8 triangular faces, 6 vertices, 12 edges
- Example: `sbt "run --objects 'type=octahedron:size=1.0:material=chrome'"`

**Dodecahedron** (`--objects 'type=dodecahedron'`)
- 12 pentagonal faces, 20 vertices, 30 edges
- Example: `sbt "run --objects 'type=dodecahedron:size=1.0:material=glass'"`

**Icosahedron** (`--objects 'type=icosahedron'`)
- 20 triangular faces, 12 vertices, 30 edges
- Example: `sbt "run --objects 'type=icosahedron:size=1.0:material=copper'"`

**Per-object 3D rotation** (all types, Sprint 19.7): use `rot-x`, `rot-y`, `rot-z`
in degrees within the `--objects` spec:
```bash
sbt "run --objects 'type=tetrahedron:rot-x=45:rot-y=30'"
sbt "run --objects 'type=dodecahedron:rot-y=60:material=gold'"
```

#### Menger Sponges

The surface-subdivision sponge `sponge-surface` (and its alias `sponge-2`) was removed in 0.10.0:
it lacked part of the sponge's surface (AD-38). Using it fails with a message naming
`sponge`. The type `sponge-volume` was renamed to `sponge` in the same release (it is not an
alias: using the old name fails with a message naming `sponge`).

**Mesh sponge** (`--objects 'type=sponge:level=L'`; `type=cube-sponge`, built from instanced cubes, was removed in 0.10.0, menger#210: it is refused with a message naming `sponge`)
- Builds one triangle mesh of the 20^n sub-cubes on the CPU, without the faces between touching cubes
- Computational complexity: O(20^n); levels up to 5 (level 5: 13.1M triangles, built in under a second, about 1 GB of heap)
- For higher levels use `sponge-recursive-ias` (1 to 13)
- Example: `sbt "run --objects 'type=sponge:level=3'"`

**Recursive IAS** (`--objects 'type=sponge-recursive-ias'`, OptiX only)
- Unit-cube GASes reused at every level via N nested instance acceleration
  structures driven by the 20 Menger sub-cube transforms; each level is built as
  variants keyed by which sides of a cube touch a neighbour (at most 42 per level),
  and a cube's variant lacks the faces on those sides
- Draws exactly the faces of the mesh sponge, with no wall where two cubes touch
  (before 0.10.0 it drew them; in glass they showed as pale lines)
- Memory cost is O(level × 20 × 42) instead of O(20^level), so deep sponges that
  would otherwise exceed VRAM remain practical
- Levels 1..13, fractional levels included (level 13.5 is 14 nested layers, the most OptiX's
  MAX_TRAVERSABLE_GRAPH_DEPTH=16 allows here)
- Example: `sbt "run --objects 'type=sponge-recursive-ias:level=6'"`

**Which to use?**
- **Mesh sponge**: The mesh sponge, up to level 5
- **Recursive IAS**: Use for very deep levels (6+) where the explicit mesh
  no longer fits in VRAM; renders the same shape with constant per-level memory

### 4D Objects

#### Tesseract (4D Hypercube)

**Tesseract** (`--objects 'type=tesseract'`)
- 4D analog of a cube
- 8 cubic "cells" (faces)
- Projected to 3D using 4D→3D perspective projection
- Example: `sbt "run --objects 'type=tesseract:rot-xw=30:rot-yw=45'"`

**Tesseract Sponge** (`--objects 'type=tesseract-sponge:level=L'`, level required)
- 4D Menger sponge (48 tesseracts per iteration)
- Hausdorff dimension ≈ 3.524
- Example: `sbt "run --objects 'type=tesseract-sponge:level=2'"`

- Draws each square of the boundary once, where the boundary of the sponge bends; levels up to 3
  fit the scene's triangle budget (level 3: 835,584 faces)

The surface variant `tesseract-sponge-surface` (and its alias `tesseract-sponge-2`) was removed
in 0.10.0 (AD-38); using it fails with a message naming `tesseract-sponge`. The type was named
`tesseract-sponge-volume` before; that name is no alias, it fails with a message naming
`tesseract-sponge`.

#### Regular 4-Polychora — *Sprint 19.2*

All six convex regular 4-dimensional polytopes are available, projected to 3D using the
same 4D perspective projection as the tesseract. Use `--objects type=<name>` in OptiX mode.

| Type string | Name | Schläfli | V | E | F | Cells |
|-------------|------|----------|---|---|---|-------|
| `pentachoron` | Pentachoron (5-cell) | {3,3,3} | 5 | 10 | 10 | 5 tetrahedra |
| `16-cell` | Hexadecachoron | {3,3,4} | 8 | 24 | 32 | 16 tetrahedra |
| `24-cell` | Icositetrachoron | {3,4,3} | 24 | 96 | 96 | 24 octahedra |
| `120-cell` | Hecatonicosachoron | {5,3,3} | 600 | 1200 | 720 | 120 dodecahedra |
| `600-cell` | Hexacosichoron | {3,3,5} | 120 | 720 | 1200 | 600 tetrahedra |
| `tesseract` | Tesseract | {4,3,3} | 16 | 32 | 24 | 8 cubes |

`size` is the circumradius of each of them (all vertices at distance `size` from the centre), so
the six look equally large at the same `size`. The 4D perspective is in units of `size` too:
`eye-w` and `screen-w` are multiples of `size`, and the on-screen size is proportional to `size`
(before this change `size` was applied before the perspective, which made a large object look
disproportionally larger and the polytopes differ in size).

All accept the same 4D projection and rotation keys (`eye-w`, `screen-w`, `rot-xw`, `rot-yw`,
`rot-zw` — note: no hyphen between the two axis letters inside `--objects`):
```bash
# Pentachoron with custom 4D rotation
sbt "run --objects 'type=pentachoron:size=1.0:eye-w=3.0:rot-xw=30'"

# 600-cell (most complex: 1200 triangular faces)
sbt "run --objects 'type=600-cell:size=1.0:screen-w=1.5:rot-yw=20'"

# 24-cell with glass material
sbt "run --objects 'type=24-cell:size=1.0:material=glass:rot-xw=15:rot-zw=10'"
```

4D rotation and projection always run on the GPU, so even large polytopes (120-cell, 600-cell) project quickly.

#### 4D IFS Fractal Analogs — *Sprint 21*

Three 4D fractal analogs rendered via iterative IFS intersection shaders (O(1) VRAM):

| Type string | Description |
|-------------|-------------|
| `menger4d` | 4D Menger sponge analog — 48-fold self-similar structure |
| `sierpinski4d` | 4D Sierpinski tetrahedron analog |
| `hexadecachoron4d` | Hexadecachoron (16-cell) based IFS fractal |

All three share the same parameters as `menger4d`:

```bash
# Menger 4D sponge, level 3, rotated in XW plane
--objects type=menger4d:level=3:rot-xw=45

# Sierpinski 4D tetrahedron
--objects type=sierpinski4d:level=4:rot-xw=30:rot-yw=20

# Hexadecachoron 4D fractal with fractional level
--objects type=hexadecachoron4d:level=2.5:size=0.8
```

**Fractional levels** produce a smooth cross-fade between adjacent integer levels (same
mechanism as `sponge-recursive-ias`). Practical level ceiling: ~7 before render time
exceeds 400 ms/frame.

**CLI animation example** — sweep rotXW over 60 frames:
```bash
menger-app --headless --objects type=menger4d:level=3 \
  --animate "frames=60:rot-x-w=0-360" \
  --save-name frame_%04d.png
```

**DSL example** — see `examples.dsl.SpongeLevelAnimation` (recursive IAS level sweep).

#### 4D Projection Controls

Control the 4D→3D projection. Projection distances are set per object; rotations can be set
per object or globally (global values are added to every object's own rotation):

```bash
# Projection parameters (per object)
--objects type=tesseract:screen-w=1.0:eye-w=3.0   # Screen / eye distance in W, in units of size

# Rotate in 4D space per object
--objects type=tesseract:rot-xw=45:rot-yw=30:rot-zw=15

# Rotate every object in 4D space (global flags)
--rot-x-w 45                 # Rotate around XW plane (degrees)
--rot-y-w 30                 # Rotate around YW plane
--rot-z-w 15                 # Rotate around ZW plane

# Compact shorthand for all three 4D rotation angles at once
--rotation-4d 45,30,15       # XW,YW,ZW in degrees (mutually exclusive with --rot-x-w/y-w/z-w)
```

#### GPU 4D Projection

4D rotation + perspective projection always runs on the GPU at scene-build
time (and per-frame for animated 4D viewpoints, via an in-place projection
kernel + GAS refit). This keeps even large 4D meshes (`tesseract-sponge`
at level ≥ 2, 120-cell, 600-cell) and animated viewpoints fast. The earlier
opt-in `--gpu-project-4d` flag and the legacy CPU projection path were removed
in Sprint 26 — there is no longer a CPU rendering mode to select.

What this means in practice:

- **Setup time** — `tesseract-sponge level=2` builds in ≈130ms (the removed CPU
  path took ≈4s); larger levels scale better.
- **Animation** — when an animation only changes 4D rotation
  (`--animate` with `rot-x-w`/`rot-y-w`/`rot-z-w`), the engine refits the
  existing GPU mesh in place instead of rebuilding the scene. A 10-frame XW-rotation
  animation on a level-2 tesseract sponge is ≈300× faster than a rebuild (5.5ms vs
  1500ms). Animations that change other parameters (size, material, position,
  level…) fall back to the rebuild path automatically.

For developers adding new 4D meshes that are not quad-based: decompose each polygon into
a fan of degenerate quads `(a, b, c, c)` — the projection kernel handles the
degenerate-normal case.

### Fractional Levels

All sponge types support fractional recursion levels (e.g., `level=1.5`), which creates a smooth transition between integer levels using alpha blending.

**How it works:**
- The floor level (e.g., 1) is rendered with increasing transparency
- The ceiling level (e.g., 2) is rendered increasingly opaque
- Alpha varies linearly from 0.0 (floor level) to 1.0 (ceiling level)

**Examples:**
```bash
# Halfway between level 1 and level 2
sbt "run --objects 'type=sponge:level=1.5'"

# Quarter of the way from level 2 to level 3
sbt "run --objects 'type=sponge:level=2.25'"

# Almost fully level 3
sbt "run --objects 'type=sponge:level=2.95'"
```

**Use cases:**
- Creating smooth level transitions in animations
- Visualizing the generation process
- Artistic effects with partial transparency

### Coordinate Cross — *Sprint 19.5*

Display XYZ axis cylinders from the origin to help orient the scene:

```bash
# Default cross (chrome, half-length 2.0, radius 0.03)
sbt "run --cross --objects 'type=tesseract'"

# Custom appearance
sbt "run --cross --cross-length 3.0 --cross-thickness 0.05 --cross-material gold \
     --objects 'type=sphere:size=0.5'"
```

| Flag | Default | Description |
|------|---------|-------------|
| `--cross` | off | Enable coordinate cross |
| `--cross-length` | 2.0 | Half-length of each axis arm |
| `--cross-thickness` | 0.03 | Cylinder radius |
| `--cross-material` | chrome | Material preset |

**Interactive toggle:** press **C** in the interactive window to show/hide the cross without restarting.

#### Curves — *Sprint 29*

Renders smooth swept tubes using OptiX's built-in round cubic B-spline primitive
(no triangle tessellation). Supports all material properties including textures,
refraction, and metallic.

```bash
# Simple arc segment: 4 control points as one flat x,y,z,x,y,z,... list (multiple of 3 values)
sbt "run --objects 'type=curve:control-points=0,0,0,1,1,0,2,1,0,3,0,0:radius=0.05'"

# Trefoil knot demo scene
sbt "run --scene examples.dsl.TrefoilKnot"
```

Or from DSL scenes:

```scala
Scene(
  objects = List(
    Curve(
      points = Seq(
        (0f, 0f, 0f), (1f, 1f, 0f), (2f, 1f, 0f), (3f, 0f, 0f)
      ),
      radius = 0.05f,
      material = Material.Glass
    )
  ),
  ...
)
```

| Parameter | Description |
|-----------|-------------|
| `control-points` | Comma-separated x,y,z world-space control points (≥ 4 required) |
| `radius` | Constant radius for all control points (supports per-point radii in DSL) |

Curve shading uses the same PBR material pipeline as all other geometry types — the
built-in intersector provides normals from `optixGetCurveParameter`. Shader
reference: `optix-jni/src/main/native/shaders/hit_curve.cu`.

### Render Statistics — *Sprint 19.8*

`--stats` now reports timing alongside ray counts:

```bash
sbt "run --objects 'type=sphere' --stats"
```

Output includes:
- **ms/frame** — total render time per frame
- **ms/Mray** — time per million rays (useful for comparing scene complexity)
- Ray counts (primary, shadow, etc.)

---

## Materials and Lighting

### Material Presets

Menger includes several physically-based material presets for OptiX mode:

```bash
# Glass materials
material=glass               # Standard glass (IOR 1.5)
material=water               # Clear water (IOR 1.33)
material=diamond             # Crystal clear diamond (IOR 2.42)

# Metallic materials
material=chrome              # Shiny metallic chrome
material=gold                # Metallic gold with yellow tint
material=copper              # Metallic copper with orange tint
material=metal               # Generic brushed metal

# Matte materials
material=plastic             # Matte plastic
material=matte               # Non-reflective matte surface

# Translucent / interference materials
material=film                # Thin-film interference (500 nm default; iridescent rainbow colors)
material=parchment           # Translucent paper-like surface
```

**Thin-Film Interference (`film-thickness=NM`):**

The `film` preset and any material can have a `film-thickness` parameter (nanometers) that enables
physically-based thin-film interference — the same optical effect as soap bubbles and oil slicks.
The color shifts with both thickness and viewing angle (angle of incidence).

```bash
# Film preset with default thickness (500 nm → green constructive interference)
--objects 'type=sphere:material=film'

# Explicit thickness values (different dominant colors)
--objects 'type=sphere:material=film:film-thickness=300'   # ~violet/blue
--objects 'type=sphere:material=film:film-thickness=500'   # ~green
--objects 'type=sphere:material=film:film-thickness=700'   # ~red/orange

# Oil-slick coating over another material
--objects 'type=sphere:material=chrome:film-thickness=400'
```

| Thickness (nm) | Dominant color at normal incidence |
|---------------|------------------------------------|
| 200–300       | Violet / blue                      |
| 400–500       | Green                              |
| 550–650       | Yellow / orange                    |
| 650–750       | Red                                |

**Spectral Dispersion (`dispersion=N`):**

Transparent materials with `dispersion > 0` enable wavelength-dependent refraction using the
Cauchy IOR model `n(λ) = A + B/λ²`. The Abbe number `V_d` (lower = more dispersion) controls
the amount of spectral splitting — white light through a prism or diamond produces rainbow
colors ("fire").

Hero-wavelength sampling draws one wavelength λ ∈ [380, 730] nm per pixel per frame. With
`dispersion > 0`, a single frame is visibly color-noisy. **Recommend `accumulation ≥ 16`**
for clean stills. The OptiX denoiser handles spectral noise well but may slightly blend
adjacent hues — use `accumulation ≥ 32` for reference-quality output.

```bash
# Dispersive glass (V_d = 59) — subtle rainbow
--objects 'type=sphere:material=glass-dispersive'

# Dispersive diamond (V_d = 33) — strong fire, needs accumulation
--objects 'type=sphere:material=diamond-dispersive:accumulation-frames=32'

# Explicit dispersion value via CLI
--objects 'type=sphere:material=diamond:dispersion=33'

# Via DSL
Scene(
  objects = Seq(
    Sphere(Vec3(0,0,0), 1.5f, Material.DiamondDispersive)
  ),
  render = Some(RenderSettings(accumulation = 32))
)
```

Preset Abbe numbers:

| Preset | V_d | IOR | Dispersion | Typical use |
|--------|------|------|-------------|-------------|
| `glass-dispersive` | 59 | 1.5 | Low | Subtle prism effects |
| `diamond-dispersive` | 33 | 2.42 | High | Colored "fire" |
| `material=glass:dispersion=N` | Any | 1.5 | Variable | Custom crown/flint glass |

`dispersion = 0` (default) renders bit-identical to current output — all existing reference
images unchanged. Spectral refractions are tracked by the `--stats` counter `spectralRays`.

**Usage with `--objects` flag:**
```bash
sbt "run \
    --objects 'type=sphere:material=glass:pos=0,0,0' \
    --objects 'type=cube:material=gold:pos=2,0,0'"
```

### Custom Materials

Create custom materials by specifying individual parameters:

```bash
# Index of refraction (IOR) via --objects
--objects type=sphere:ior=1.5      # Glass
--objects type=sphere:ior=1.33     # Water
--objects type=sphere:ior=2.42     # Diamond
--objects type=sphere:ior=1.0      # Opaque (no refraction)

roughness=0.1                # Surface roughness (0.0-1.0)
metallic=0.8                 # Metallic property (0.0-1.0)
specular=0.5                 # Specular reflection intensity (0.0-1.0)
```

**Material Properties:**

| Property | Range | Effect |
|----------|-------|--------|
| `ior` | 1.0-3.0 | Index of refraction (1.0=opaque, higher=more refraction) |
| `roughness` | 0.0-1.0 | Surface roughness (0.0=mirror, 1.0=matte) |
| `metallic` | 0.0-1.0 | Metallic vs dielectric (0.0=plastic, 1.0=metal) |
| `specular` | 0.0-1.0 | Specular reflection intensity |
| `color` | #RRGGBB[AA] | Base color with optional alpha |

**Examples:**
```bash
# Custom glass with higher roughness (frosted glass)
sbt "run --objects 'type=sphere:ior=1.5:roughness=0.3'"

# Brushed metal sphere
sbt "run --objects 'type=sphere:metallic=1.0:roughness=0.5'"

# Semi-transparent colored sphere
sbt "run --objects 'type=sphere:color=#FF000080:ior=1.3'"
```

### Textures — *Sprint 20*

#### Image Textures

Assign an image texture (PNG, JPG, HDR, EXR) to any object via the `texture` parameter:

```bash
--objects 'type=sphere:texture=path/to/texture.png'
--objects 'type=cube:texture=path/to/texture.jpg'
--objects 'type=sponge:texture=path/to/texture.hdr'
```

Textures are loaded relative to the working directory unless an absolute path is given.
The `--texture-dir` flag sets a base directory for all relative texture paths.

```bash
sbt "run --texture-dir assets/textures \
    --objects 'type=sphere:texture=marble.png'"
```

#### Video Textures -- *Sprint 27*

Rectangular video textures are available in the Scala DSL through `VideoTexture`.
They are intended for object surfaces that already support image textures, such as
spheres, cubes, sponges, cones, planes, and parametric surfaces.

```scala
Cube(
  pos = Vec3(0, 0, 0),
  size = 1.4f,
  videoTexture = Some(VideoTexture(
    "video/two-frame-rgba.mov",
    VideoPlayback(
      timeMapping = VideoTimeMapping.TProgress,
      repeat = VideoRepeat.Loop,
      fpsOverride = Some(24.0)
    )
  ))
)
```

Video paths use the same `--texture-dir` base path as image textures. `texture` and
`videoTexture` are mutually exclusive on the same object.

Supported input is whatever the system FFmpeg/libav runtime can decode, with decoded
frames uploaded as SDR RGBA8 textures. Prefer short SDR clips in common containers
such as MOV or MP4. HDR video and color-managed video playback are not supported.

Playback controls:

| Field | Meaning |
|-------|---------|
| `timeMapping = AnimationRange` | Default. Maps `--start-t` to the first source frame and `--end-t` to the source duration. If the range is invalid, falls back to progress mapping. |
| `timeMapping = TSeconds` | Treats render `t` as seconds in the source clip. |
| `timeMapping = TProgress` | Treats render `t` as normalized progress, so `0.5` samples halfway through the source duration. |
| `startOffset` | Adds a source-time offset before repeat handling. |
| `repeat = Loop` | Wraps source time at the clip duration. |
| `repeat = Freeze` | Clamps before the first frame and after the final frame. |
| `repeat = PingPong` | Alternates forward and backward across the source duration. |
| `fpsOverride` | Quantizes source sampling to the requested FPS. Leave unset to use source timestamps. |

Performance recommendations:

- Keep texture videos small; each active source has one decoder, an 8-frame CPU cache,
  and one stable GPU texture slot.
- Reuse the same path and playback settings when multiple objects need the same video.
  Identical `VideoTexture` values share the decoder/cache/slot state.
- Set `fpsOverride` when the render frame rate is higher than the source cadence. This
  avoids redundant frame seeks and uploads.
- Avoid using video playback as a workaround for large image sequences; the renderer
  updates one texture slot in place, but decoding is still CPU-side libav work.

Example scene:

```bash
menger-app --scene examples.dsl.VideoTextureCube \
  --texture-dir menger-geometry/src/test/resources/ \
  --frames 8 --start-t 0 --end-t 1 --save-name video_cube_%04d.png
```

#### PBR Map Textures

Normal maps and roughness maps can be applied to spheres and mesh geometry:

```bash
--objects 'type=sphere:normal-map=surface_normal.png:roughness-map=surface_rough.png'
```

| Parameter | Effect |
|-----------|--------|
| `normal-map=FILE` | Per-texel surface normals — simulates fine geometric detail |
| `roughness-map=FILE` | Per-texel roughness — varies surface reflectivity across the surface |

Both maps use the same `--texture-dir` base path as image textures.

#### Procedural Textures

11 GPU-computed procedural textures require no image files:

```bash
--objects 'type=sphere:procedural-type=2:procedural-scale=1.5'
```

| `procedural-type` | Name | Description |
|-------------------|------|-------------|
| 0 | None | No procedural texture |
| 1 | ValueNoise | Smooth value noise |
| 2 | FBM | Fractional Brownian Motion layered noise |
| 3 | Worley | Cellular / Voronoi noise |
| 4 | Gradient | Linear gradient |
| 5 | Wood | Concentric ring pattern |
| 6 | Marble | Veined marble pattern |
| 7 | LayeredNoise | Multi-octave layered noise |
| 8 | XYZToRGB | Position → RGB (useful for sponges) |
| 9 | HeatMap | Intensity → color ramp (blue→red) |
| 10 | Triplanar | Triplanar blend of value noise (no seams on polytopes) |

`procedural-scale` controls the feature size (default 1.0; larger = coarser pattern).

#### Environment Maps — IBL

Set an HDR/EXR equirectangular environment map for image-based lighting:

```bash
sbt "run --objects 'type=sphere:material=chrome' --env-map path/to/environment.hdr"
```

The environment map contributes to both scene lighting (IBL) and the background skybox.

#### DSL Texture Syntax

All texture parameters are available in the Scala DSL:

```scala
Sphere(
  pos = Vec3(0, 0, 0),
  material = Material(roughness = 0.1f),
  texture = Some("marble.png"),
  normalMap = Some("marble_normal.png"),
  roughnessMap = Some("marble_rough.png")
)

// Procedural texture
Cube(
  pos = Vec3(2, 0, 0),
  proceduralType = ProceduralType.FBM,
  proceduralScale = 2.0f
)

// Environment map
scene.envMap = "studio.hdr"
```

---

### Lighting Setup

#### Adding Lights

OptiX mode supports up to 8 light sources. Use the `--light` flag (repeatable):

```bash
--light <type>:<x,y,z>[:intensity[:color]]
```

**Light Types:**

**Directional Light** (`directional`)
- Parallel rays (like sunlight)
- Direction vector is the direction the light TRAVELS (the same in the CLI and the DSL)
  - `directional:0,-1,0` shines straight down
  - Example: `directional:1,-1,1` comes from above and shines toward +x/+z
  - Menger 0.9.0 and earlier read it the other way round ("toward the light"); negate the
    light vectors of older command lines
- Normalized automatically
- No falloff with distance
- Example: `--light directional:1,-1,1`

**Point Light** (`point`)
- Radiates from a position in all directions
- Intensity falls off with distance (inverse square law)
- Example: `--light point:0,5,0:2.0`

**Area Light** (`area`)
- Disk emitter — produces soft shadows with visible penumbra
- Configurable shadow sample count per light (1–16, default 4)
- Format: `area:px,py,pz:nx,ny,nz:radius[:samples[:intensity[:color]]]`
  - `px,py,pz` — center position of the disk
  - `nx,ny,nz` — normal direction (toward the scene), auto-normalized
  - `radius` — disk radius in world units
  - `samples` — shadow rays per light (default 4; more = softer but slower)
- Example: `--light area:0,4,0:0,-1,0:1.5:8`  (disk above, facing down, 8 samples)

**Sun** (DSL `Sun`, menger#158)
- A distant disk-shaped key light given by the direction it travels and its apparent diameter
  (the real sun: 0.53 degrees); an area light underneath, so shadows get a penumbra and, as the
  scene's first light, the sun emits the caustic photons (only the first light does)
- DSL only: `Sun(direction, diameterDegrees, distance, color, intensity)`; `intensity` means the
  same as for a directional light, at the origin; `distance` (default 1000) sets how uniform it is across the scene (details: DSL
  reference, Lights)
- Example: `--scene examples.dsl.SunKeyLight`

**Light Parameters:**

```bash
# Basic directional light from upper-left
--light directional:1,-1,1

# Bright point light above the scene
--light point:0,5,0:2.0

# Red directional light
--light directional:0,-1,0::ff0000

# Colored point light with intensity
--light point:2,3,2:1.5:ffd700    # Gold-colored light

# Area light: disk above the scene, 4 shadow samples (default)
--light area:0,4,0:0,-1,0:1.5

# Area light with 8 shadow samples for softer penumbra
--light area:0,4,0:0,-1,0:1.5:8

# Shadows are always on, so the area light gives soft shadows
--light area:0,4,0:0,-1,0:2.0:8
```

#### Multi-Light Setup

```bash
# Three-point lighting setup
sbt "run --objects 'type=sphere' \
    --light directional:1,-1,1:1.5 \           # Key light
    --light directional:-1,-0.5,1:0.5:8080ff \ # Fill light (blue)
    --light point:0,3,2:0.8:ffffff"             # Rim light
```

#### Shadows

Shadows are always on: there is no option to enable or disable them. A light casts a shadow
onto a surface it falls on, so add a floor to see one:

```bash
sbt "run --objects 'type=sphere' --plane y:-2 \
    --light directional:1,-1,1"
```

**Note:** Shadows increase render time but add significant realism.

#### Transparent Shadows

With transparent shadows, glass objects cast color-tinted shadows — a red glass sphere casts a
red-tinted shadow, a blue glass sphere a blue-tinted shadow. Without them, a transparent object
casts an opaque gray shadow proportional to its alpha.

- **DSL scenes** (`--scene`): `RenderSettings(transparentShadows = ...)` is `Auto` unless set to
  `true` or `false`, with or without a `render = Some(RenderSettings(...))` block: on when a
  transparent object is tinted or procedurally coloured, off for clear glass. Set it to `true` for
  light through clear glass, `false` for the opaque shadow.
- **`--objects` scenes:** off unless `--transparent-shadows` is given:

```bash
sbt "run \
    --objects 'type=sphere:color=#FF000066:ior=1.5' \
    --transparent-shadows \
    --light directional:1,-1,1"
```

Caustics (`--caustics`, or `Caustics` in a DSL scene) turn transparent shadows on in any case,
but the first light's shadow under a refractive object (IOR above 1.05) is opaque: the caustic
photons carry the light that passes through it.

**How it works:** The shadow ray attenuates each RGB channel of the light by the object's
Beer-Lambert absorption, as camera rays do, and by the Fresnel reflection at its surfaces. A red
glass passes most of the red channel and absorbs green and blue, creating a red-tinted shadow.
For a triangle mesh (sponges, tesseracts, platonic solids) the absorption is over the length the
ray actually crosses inside it, with the exact Fresnel loss at the ray's angle to each face;
spheres, cones, cylinders and curves are charged their mean chord.

**Several objects:** Shadow rays accumulate the tinting of every transparent object they cross.
Two overlapping glass spheres — one red, one blue — cast a combined purple shadow. An opaque
object casts a fully dark shadow, whatever its colour.

#### Default Lighting

If no lights are specified, a default setup is used:
- One directional light from upper-left
- Ambient light for basic visibility

---

### Plane Materials

The ground plane (enabled with `--plane`) supports a material preset in addition to the basic
color/checkerboard options:

```bash
# Solid color plane
sbt "run --objects type=sphere --plane y:-2 --plane-color 808080"

# Checkerboard plane
sbt "run --objects type=sphere --plane y:-2 --plane-color ffffff:404040"

# Material preset plane
sbt "run --objects type=sphere --plane y:-2 --plane-material chrome"   # Mirror-finish chrome floor
sbt "run --objects type=sphere --plane y:-2 --plane-material gold"     # Gold-tinted floor
```

**Available plane material presets:** `glass`, `water`, `diamond`, `chrome`, `gold`, `copper`,
`metal`, `plastic`, `matte`, `film`, `parchment`, `glass-dispersive`, `diamond-dispersive`

**Note:** `--plane-material` and `--plane-color` are mutually exclusive — use one or the other.

---

### Material Reference

Reference values for physically plausible materials. The DSL's `Material.validate()` method
returns advisory warnings for combinations that deviate from these ranges.

| Material | IOR | Roughness | Metallic | Notes |
|----------|-----|-----------|----------|-------|
| Glass | 1.45–1.90 | 0.0–0.1 | 0.0 | Never metallic |
| Water | 1.33 | 0.0–0.05 | 0.0 | Very smooth |
| Diamond | 2.42 | 0.0 | 0.0 | High IOR |
| GlassDispersive | 1.5 | 0.0 | 0.0 | Glass with dispersion (Abbe number 59) |
| DiamondDispersive | 2.42 | 0.0 | 0.0 | Diamond with dispersion (Abbe number 33) |
| Ruby | 1.77 | 0.0 | 0.0 | Deep red, absorbing gem, dispersive (Abbe number 43) |
| Chrome | 1.0 | 0.0–0.2 | 1.0 | Always metallic |
| Steel | 1.0 | 0.25 | 1.0 | Satin grey metal, less mirror-like than Chrome |
| Gold | 1.0 | 0.0–0.3 | 1.0 | Always metallic |
| Copper | 1.0 | 0.0–0.3 | 1.0 | Always metallic |
| Plastic | 1.4–1.6 | 0.3–0.7 | 0.0 | Never metallic |
| Matte | 1.0 | 0.8–1.0 | 0.0 | Diffuse only |

#### Mixed Metallic Values

While most real-world materials are either fully metallic or fully dielectric, partial metallic
values (0 < metallic < 1) are valid in PBR and produce interesting hybrid appearances:

| `metallic` | Visual character |
|------------|-----------------|
| 0.0 | Pure dielectric (plastic-like) |
| 0.25 | Slightly metallic sheen |
| 0.5 | Equal mix — painted metal, patina |
| 0.75 | Mostly metallic, softened |
| 1.0 | Pure metal |

```bash
# Gradient metallic showcase (DSL)
val objects = (0 to 4).map { i =>
  val m = i * 0.25f
  Sphere(pos = Vec3(i * 2.5f - 5f, 0f, 0f), material = Material(metallic = m, roughness = 0.3f))
}
```

See the `MixedMetallicShowcase` example scene for a ready-to-run demonstration.

#### Validation Warnings (DSL)

`Material.validate()` returns advisory strings for suspicious combinations:

```scala
val mat = Material(ior = 1.5f, metallic = 1.0f)
mat.validate().foreach(println)
// "Metallic materials typically use IOR=1.0 in PBR, got IOR=1.5"
```

Warnings are advisory — they do not prevent rendering. Use them to catch accidental
misconfigurations in scene scripts.

---

### Fog / Depth Cue — *Sprint 21.7*

Exponential distance-based attenuation blends the shaded color toward a fog color:
`color_out = lerp(fog_color, shaded_color, exp(-density × distance))`.

Works on all geometry types (spheres, mesh, 4D IFS fractals, planes, cones, cylinders).

```bash
# CLI: fog with gray-blue haze (density 0.05, default color)
menger-app --headless --objects type=menger4d:level=4 \
  --fog density=0.05:color=0.8,0.8,0.9 \
  --save-name fog_fractal.png --timeout 10000

# Heavier fog (density 0.3 ≈ 50% attenuation at distance 2.3)
menger-app --headless --objects type=sphere \
  --fog density=0.3:color=0.9,0.9,0.95 \
  --save-name fog_heavy.png --timeout 5000
```

DSL:
```scala
Scene(
  objects = List(Menger4D(level = 4f, rotXW = 30f)),
  fog = Some(Fog(density = 0.05f, color = Color(0.8f, 0.8f, 0.9f))),
  lights = List(Directional(direction = (1f, -1f, -1f), intensity = 1.5f))
)
```

`Fog.color` defaults to `Color(0.8f, 0.8f, 0.9f)` (light blue-gray haze).
No performance overhead when fog is disabled (`density = 0`).

---

### Image Textures and PBR Maps for Cone and Plane — *Sprint 21.6*

Cone and plane geometry now support the same `texture`, `normal-map`, and `roughness-map`
parameters as spheres and mesh objects.

**UV mapping:**
- **Cone** — cylindrical UV: `u` = angle around axis (0–1), `v` = position along axis (0 = base, 1 = apex).
- **Plane** — axis-aligned planar UV: coordinates taken from the two non-dominant world axes,
  repeating per world unit.

```bash
# CLI: cone with image texture
menger-app --headless \
  --texture-dir /path/to/textures \
  --objects "type=cone:apex=0,1,0:base=0,-1,0:radius=0.5:texture=wood.png:normal-map=wood_n.png" \
  --save-name cone_textured.png --timeout 5000

# CLI: plane with image texture and roughness map
menger-app --headless \
  --texture-dir /path/to/textures \
  --objects "type=plane:pos=0,-1,0:texture=stone.png:roughness-map=stone_r.png:material=matte" \
  --save-name plane_textured.png --timeout 5000
```

DSL — texture fields on `Cone` and `Plane` work the same as on `Sphere`:
```scala
Scene(
  objects = List(
    Cone(apex = (0f, 1f, 0f), base = (0f, -1f, 0f), radius = 0.5f,
         texture = Some("wood.png"), normalMap = Some("wood_n.png")),
    Plane(position = (0f, -1f, 0f), normal = (0f, 1f, 0f),
          texture = Some("stone.png"))
  ),
  lights = List(Directional(direction = (1f, -1f, -1f), intensity = 1.5f))
)
```

The `texture-dir` base path (CLI) or DSL texture path applies the same way as for spheres.

---

### HDR Environment Maps — *Sprint 22*

An equirectangular `.hdr` file can be used as the scene background. The HDR texture is
sampled by the miss shader when a ray escapes the scene, replacing the solid background color.

**Supported format:** `.hdr` (Radiance RGBE, 32-bit float per channel). EXR is not supported.

DSL:
```scala
Scene(
  objects = List(TesseractSponge(level = 2f, material = Some(Material.Glass))),
  envMap  = Some("cliffside_2k.hdr"),         // resolved relative to --texture-dir
  toneMapping = ToneMapping.Reinhard(exposure = 1.2f),
  lights  = List(Directional(direction = (1f, -1f, -1f), intensity = 1.5f))
)
```

Pass the directory containing the `.hdr` file via `--texture-dir`:
```bash
menger-app --scene examples.dsl.FractalWithHDR \
  --texture-dir /path/to/hdri/ \
  --save-name fractal.png --timeout 5000
```

For animated scenes the env map is loaded once from the first frame's `Scene` and held for
the full animation — it does not change frame to frame.

**Kiara 2 Sunrise (the Sprint 38 scene's HDRI):** Poly Haven's
[Kiara 2 Sunrise](https://polyhaven.com/a/kiara_2_sunrise) (CC0, Greg Zaal) is too big to
commit (1K 1.5 MB, 4K 26 MB, 8K 102 MB), so it is fetched on demand into the gitignored
`assets/hdri/` of the menger checkout. Run both commands from the menger repository's root (the
`--texture-dir` path is relative to the working directory; `<scene>` is any scene, e.g.
`examples.dsl.EnvMapDemo`):
```bash
scripts/fetch-kiara-hdri.sh 4k      # or 1k, 8k; default 4k
menger-app --scene <scene> --texture-dir assets/hdri --env-map kiara_2_sunrise_4k.hdr
```
The script verifies the download against a pinned SHA-256, exits non-zero on any mismatch or
failed download and then leaves no file behind (a corrupt copy is removed too); with a verified
file already there it downloads nothing. Source, licence and hashes: `PROVENANCE.yaml`.

**Kiara 4 Mid-Morning (the dimension ladder's HDRI):** Poly Haven's
[Kiara 4 Mid-Morning](https://polyhaven.com/a/kiara_4_mid-morning) (CC0, Greg Zaal, 8K 102 MB;
4K is 26 MB) is fetched the same way, by naming the map as the second argument:
`scripts/fetch-kiara-hdri.sh 8k kiara_4_mid-morning`.

#### Finding the sun in an HDRI

The scene's caustics come only from scene lights: the environment map emits no photons. To get
a shadow and a caustic that agree with the sun in the sky, a `Sun` light has to stand where the
HDRI shows its sun, with its colour and size. `menger.tools.HdriSun` reads that off an
equirectangular Radiance `.hdr` and needs no GPU:
```bash
sbt "mengerApp/runMain menger.tools.HdriSun assets/hdri/kiara_2_sunrise_4k.hdr"
```
It prints the sun's direction (towards the sun, in the background's convention), its position
in the map, elevation, angular diameter, colour, its share of the sky's light, and a ready
`Sun(...)` line to paste into a scene (first in `lights` for caustics). For Kiara 2 Sunrise 4K:
```
direction to the sun (background convention): (0.742, 0.072, 0.666)
elevation: 4.1 degrees
diameter: 0.53 degrees (29 pixels at 10 % of the peak luminance or more)
colour: (1.000, 0.864, 0.402)
share of the sky's light: 63 % (a hand-written Sun under IBL counts it twice, once as sky and once as the light; `Sun.fromEnvMap` avoids that)
Sun(Vec3(-0.7423f, -0.0722f, -0.6662f), diameterDegrees = 0.53f, color = Color(1.00f, 0.86f, 0.40f))
```
Use the 4K or larger file: at 1K the sun spans too few pixels (about 0.8 degrees). A file that
is not a Radiance `-Y h +X w` RGBE image, is truncated or has no sun exits non-zero with a
message naming the file and the problem.

How it finds the sun, so that you can judge a result:
- Directions use the background's mapping: u = 0.5 + atan2(z, x) / 2pi, v = 0.5 - asin(y) / pi,
  +Y up, top row first, because that is what the camera sees. The printed `Sun.direction` is the
  opposite, the direction the light travels, as for `Directional`.
- The sun is the region of pixels at 10 % of the peak luminance or more that is connected to the
  peak (also across the left/right seam of the map). A region wider than 10 degrees is not a sun
  (overcast sky, flat image): the tool reports "no sun found".
- Its direction is the mean of the pixels' directions weighted by luminance times solid angle
  (the rows near the poles are smaller), its diameter that of a disk with the region's solid
  angle, its colour the solid-angle weighted mean RGB scaled so that the largest channel is 1.
- The share of the sky's light is the region's luminance times solid angle over the whole
  sphere's. With `ibl` on, a `Sun` made from these values counts the sun twice, as sky and as
  `Sun`: use `Sun.fromEnvMap`, which also leaves the map's sun out of the IBL (see
  *Image-Based Lighting*). It measures the sun differently from this tool (the luminance
  centroid of the brightest 0.01 % of the texels and the irradiance of the cone around it,
  rather than a region at 10 % of the peak), so the two can differ a little; on Kiara 4
  Mid-Morning 4K they agree on direction and colour to about 0.01.
- IBL lights from the azimuth the background shows (optix-jni 0.5.3, optix-jni#112), so the
  `Sun` and the sky agree.

---

### The dimension ladder -- *Sprint 38*

`examples.dsl.ladder.DimensionLadder` (menger#160) is a looping animation of a metal cube on a plinth,
lit by the Kiara 4 Mid-Morning sky and its sun (`Sun.fromEnvMap`: physical lighting, ACES tone
mapping, a plinth of albedo 0.28). The cube breathes into a Menger sponge and back, folds
out into 4D, breathes again as a 4D sponge, folds into 5D, and so on up to the top dimension; it
then descends to the cube along another path, so that the last frame equals the first
(`scene(0) == scene(T)`). During a breath the material goes from metal to glass and back. Above
3D the breath is a sponge (`HypercubeSponge`) at the deepest level the triangle budget
allows (an interim choice: 3 in 4D, 2 in 5D and 6D). The scene renders with accumulation 16 and without adaptive antialiasing, which is far
too slow on glass sponges; accumulation averages sampling noise but does not smooth edges.

The object rests on the plinth: its height follows the object shown, at its bounding radius (the
farthest any turned point of it can be from its centre) plus a small clearance, so it grows and
shrinks upwards with each fold and collapse instead of floating at the height of the biggest
object. Because that radius holds for every turn, a turned object can still hover a little above
the plinth. The camera fits itself: it looks from the far side of the sun, 8 degrees above the
horizon, aims between the object and the plinth's top, and backs off as far as the object's top,
the plinth's front edge and the plinth's width need.

**The canonical render is 1920x1080, and the scene is framed for 16:9.** The scene's field of
view is 45 degrees horizontally (the `Camera.fov` default), so a 16:9 frame is the least tall; a
4:3 render has more vertical room, and a render taller than 16:9 shows more sky and ground around
the same picture.

It needs the Kiara 4 Mid-Morning HDRI in 8K (see *HDR Environment Maps* above):
`scripts/fetch-kiara-hdri.sh 8k kiara_4_mid-morning`.

The ladder lives in the package `examples.dsl.ladder` and is loaded by name only (`--scene
examples.dsl.ladder.DimensionLadder`, not by file path); it is not part of the scene agent's
corpus. Its timeline is `Choreography`, its plinth and camera are `Stage`, and everything an
experiment may vary (materials, edge radius, film ramp, lights, env map, IBL, caustics, render
settings, breath depths) is a `Look`. The scene is not configurable from the command line. A
variant is an object in `examples.dsl.ladder.variants` that calls `DimensionLadder.sceneAt` with
a changed look, and is loaded by its own name after `sbt mengerApp/stage`:

```scala
package examples.dsl.ladder.variants

import examples.dsl.ladder.{DimensionLadder, Look}
import menger.dsl.Material

object ChromeLadder:
  def scene(t: Float) = DimensionLadder.sceneAt(t, look = Look.default.copy(metal = Material.Chrome))
```

| Parameter | Default | Meaning |
|-----------|---------|---------|
| `cycleSeconds` | 180 | length of the loop, derived: the ascent at 36/19 s per weight unit (hold 2, fold 6, solidify 2, unsolidify 2, breath 4 per level; 76 units for top 6 at the default depths) plus a 36 s descent. A render may use another length; the timeline scales to it |
| `topDimension` | 6 | the highest dimension reached, 4 to 8 |
| `tint` | pale blue-grey | the metal's colour |
| `breathDepth(n)` | 5 in 3D, then 4, 3, 2 in 4D, 5D, 6D, 1 above | the deepest sponge level of the breath in dimension n, 3 to 8; these defaults are capped by `ResourceLimits.ndSpongeLevel`, so a smaller triangle budget lowers them |

One frame at a moment of the loop:
```bash
menger-app --scene examples.dsl.ladder.DimensionLadder --t 72 --width 1920 --height 1080 \
  --save-name ladder.png
```
Run it from the menger repository's root: the scene names the HDRI as `assets/hdri/...`.

The whole cycle: `scripts/render-cycle.sh` renders it in chunks of 60 frames and encodes the
video. Frame `g` is at `t = g / fps`, so the last frame is one frame short of the cycle (the
cycle's end is the first frame again). Run it from the menger repository's root:
```bash
scripts/render-cycle.sh menger-app/target/universal/stage/bin/menger-app \
  examples.dsl.ladder.DimensionLadder --seconds 180 --out out/ladder --video ladder.mp4
```
`--seconds` is the scene's `cycleSeconds` (180 here; `DimensionLadder.cycleSeconds`). It resumes: a rerun skips every chunk whose frames exist, so an interrupted run (Ctrl-C) or a
stopped one continues where it left off. It stops with exit status 1 on the first bad chunk (the
app failed, logged an `ERROR`, or wrote too few frames), names the frame range and the log, and
keeps the partial output in `out/ladder/work/` for inspection; it never deletes a rendered frame.
The frames are `out/ladder/frames/f_%05d.png`, the logs `out/ladder/logs/`. `--fps` (default 30)
and `--chunk` (default 60) change the frame rate and the chunk size; without `--video` it prints
the ffmpeg command. The built-in video export (`--video` of the app) writes 24 frames per second
for now (menger#181), which is why the frames are encoded with ffmpeg.

`--frames FROM:TO` renders only those global frames (TO excluded; the chunks stay on the global
grid), and `--assemble` renders nothing but checks that all frames exist in `--out` and makes
the video: together they let several machines render parts of one cycle. `scripts/render-cycle-spot.sh`
does that on spot instances (see the cloud guide).

---

### 360 Video Backgrounds -- *Sprint 27*

Use `EnvMapVideo` for animated equirectangular environment backgrounds. This is not an
object texture: the video is sampled by the miss shader when a ray leaves the scene,
so the clip must be a 2:1 equirectangular 360-degree video.

```scala
Scene(
  objects = List(
    TesseractSponge(
      level = 2f,
      material = Some(Material.Glass)
    )
  ),
  envMapVideo = Some(EnvMapVideo(
    "video/two-frame-equirect-rgba.mov",
    VideoPlayback(
      timeMapping = VideoTimeMapping.TProgress,
      repeat = VideoRepeat.Loop,
      fpsOverride = Some(2.0)
    )
  )),
  ibl = Some(IBL(strength = 0.7f, samples = 1)),
  toneMapping = ToneMapping.Reinhard(exposure = 1.0f)
)
```

`envMap` and `envMapVideo` are mutually exclusive. Use static `envMap` for HDR stills;
use `envMapVideo` when the background must advance with animation `t`.

IBL behavior:

- Without `ibl`, `EnvMapVideo` is visible as the background only.
- With `ibl`, the same sampled video frame also updates the environment light source.
  Objects are lit from the current video frame rather than from a stale first frame.
- `RenderSettings(accumulation = N)` averages multiple renders of the current animation
  frame. It reduces IBL noise but does not advance video time inside the accumulation.

Example scene:

```bash
menger-app --scene examples.dsl.EnvMapVideoSponge \
  --texture-dir menger-geometry/src/test/resources/ \
  --frames 24 --start-t 0 --end-t 1 --save-name env_video_%04d.png
```

The fixture above is intentionally tiny for tests. For production renders, use a
higher-resolution SDR equirectangular clip and keep the frame rate no higher than needed.

---

### Image-Based Lighting (IBL) — *Sprint 23*

IBL uses the HDR environment map as an area light source, illuminating objects with
realistic sky/environment light via importance sampling. It works in addition to any
DSL lights you define. A static `envMap` or animated `envMapVideo` must also be set.

```scala
Scene(
  objects = List(Cube(material = Material.Glass)),
  envMap      = Some("rogland_sunset_2k.hdr"),
  ibl         = Some(IBL(strength = 1.0f, samples = 2)),
  toneMapping = ToneMapping.Reinhard(exposure = 1.5f),
)
```

`IBL` parameters:

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `strength` | `Float` | `1.0` | Scales env map contribution. `0.0` = off, `1.0` = physical. |
| `samples` | `Int` | `1` | IBL samples per shading point. Range 1–8. More samples = less noise. |

Without `ibl`, the env map is background only (Sprint 22 behaviour, backward-compatible).

**Lighting under IBL is physical** (optix-jni 0.5.3): a matte surface of albedo `a` returns
`a * E / pi`, `E` being the map's irradiance, so under a uniform sky of radiance `L` it is as
bright as the background it faces. There is no constant ambient fill and no 0.7 blend factor on
lights, IBL and highlights: a surface neither the environment nor a light reaches is black, and
**the ambient setting has no effect** (neither the 0.3 fill nor `RenderSettings.ambient` /
`--ambient` from menger#175). A directional light keeps its convention, `intensity * cos`, and
agrees with the map's own sun when `intensity = E_sun / pi`. With `ibl` off, or without a loaded
map, lighting is the 0.3 ambient fill plus 0.7 times the direct light, as before.

An env map with a sun lights the scene twice if the scene also has a light for that sun. Take the
sun from the map instead: `Sun.fromEnvMap("<map>.hdr")` makes the `Sun` of that map and, when the
map is the scene's `envMap`, the renderer leaves the sun out of the map's lighting, so it counts
once. `examples.dsl.envmap.SunFromEnvMap` is a scene that does so.

#### Ambient light

Without image-based lighting, every surface gets an ambient fill (with `ibl` on there is none, see
above). By default it is weighted by ambient occlusion (the share of
the hemisphere above the surface that is open sky), so the holes of a sponge and the contact line
under an object are darker than an open face. `--ambient` chooses the model:

```
--ambient constant                    # the same everywhere: holes as bright as faces, no noise
--ambient occlusion                   # occlusion, 16 samples, unlimited radius (the default)
--ambient occlusion:64                # 64 samples per surface point (1-64)
--ambient occlusion:16:0.5            # only occluders within 0.5 world units darken
--ambient occlusion:16:inf            # radius inf = unlimited
```

In a DSL scene: `RenderSettings(ambient = Some(Ambient.Occlusion(samples = 16, radius = 0.5f)))` or
`Some(Ambient.Constant)`. An explicit `--ambient` overrides the scene's choice. Values out of range
(samples outside 1-64, radius below 0.01) are rejected with a message naming the value and the range.

Occlusion is estimated with random rays, so a single frame (no `--antialiasing`, no
`--accumulation-frames`) shows grain next to objects. An unlimited radius is the grainiest setting,
because an infinite floor covers half the sky of every vertical face; a finite radius darkens only
nearby occluders and is smoother. More samples or accumulated frames also smooth it, at a cost
per ray. The radius is in world units, so choose it relative to the objects: for objects of size 1,
0.25 to 0.5 keeps the dark holes and the contact line under an object and drops the far, noisy
shadow of the floor.

#### Noise Reduction via Accumulation

IBL with `samples=1` produces stochastic noise. Average multiple renders for a cleaner result:

```scala
Scene(
  ...,
  ibl    = Some(IBL(samples = 2)),
  render = Some(RenderSettings(accumulation = 8)),
)
```

Total light samples per pixel = `ibl.samples × accumulation`. Example: `samples=2, accumulation=8`
→ 16 samples/pixel, much smoother result at ~8× render time.

Accumulation renders N independent frames with different random seeds, then averages them.
It only applies in headless/render mode; the interactive preview uses a single frame.

#### Denoising

Final-frame denoising is off by default. Enable it from the CLI with `--denoise`, or
from DSL scenes with `RenderSettings(denoise = DenoiseMode.Final)`.

```scala
Scene(
  ...,
  ibl    = Some(IBL(samples = 1)),
  render = Some(RenderSettings(accumulation = 2, denoise = DenoiseMode.Final)),
)
```

The renderer accumulates linear HDR color first, denoises the final accumulated frame,
then tone maps to PNG output. Denoising allocates extra OptiX/CUDA buffers, typically
about 100-400 MB depending on resolution, and adds a small final-frame latency cost.
Use it for noisy IBL, area-light, and future depth-of-field renders; leave it off when
you need byte-stable reference images or want to inspect raw sampling noise.

---

### Tone Mapping — *Sprint 22*

HDR environment maps contain values > 1.0 for bright areas (sun, sky). Without tone mapping
these clip to white. Three operators are available via `Scene.toneMapping`:

| DSL value | Operator | Notes |
|-----------|----------|-------|
| `ToneMapping.None` | Clamp to [0,1] | Default. Fine for non-HDR scenes. |
| `ToneMapping.Reinhard(exposure)` | `c·e / (1 + c·e)` | Smooth roll-off. Recommended for HDR. |
| `ToneMapping.ACES(exposure)` | Narkowicz 2015 filmic | Higher contrast S-curve. |

`exposure` is a pre-tone-map multiplier (default 1.0). Increase to brighten, decrease to darken.

```scala
// No tone mapping (default)
toneMapping = ToneMapping.None

// Reinhard with 1.2× exposure (recommended starting point for HDR backgrounds)
toneMapping = ToneMapping.Reinhard(exposure = 1.2f)

// ACES filmic — stronger contrast
toneMapping = ToneMapping.ACES(exposure = 0.9f)
```

Tone mapping covers the whole image: a lit surface, the env map background and a caustic are
each mapped once, where their radiance becomes a display value (optix-jni 0.5.3; before it only
the background and caustics were). A reflection or refraction carries the mapped colour of what
it saw. The frame is therefore mapped before it is accumulated and denoised: the denoiser sees
tone-mapped values, and the final pass only converts them to bytes. With `ToneMapping.None` the
radiance is clamped to [0,1] and renders are as they were. Non-HDR scene colors (already in
[0,1]) are minimally affected by Reinhard at exposure 1.0.

---

← [Quick Start](quickstart.md) | [User Guide Index](../USER_GUIDE.md) | → [Advanced Features](advanced.md)
