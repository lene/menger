# Menger — Scala DSL Reference

**Version**: 0.9.0
**Last Updated**: September 2026

← [Advanced Features](advanced.md) | [User Guide Index](../USER_GUIDE.md)

---

## Scala DSL for Scene Description

**Introduced in v0.5.0**

The Scala DSL provides a type-safe, IDE-friendly way to define scenes. Instead of specifying scenes via command-line arguments, you write Scala code that describes your scene structure. Scenes can live inside the project (compiled with Menger) or in a standalone `.scala` file that Menger compiles at startup — no rebuild needed.

### Why Use the DSL?

**Advantages over CLI:**
- **Type safety**: Catch errors at compile time, not runtime
- **IDE support**: Auto-completion, type hints, and refactoring
- **Reusability**: Import and share materials, lighting setups, and scene components
- **Version control**: Track scene changes in git alongside code
- **Composition**: Build complex scenes from reusable parts
- **Readability**: Cleaner syntax for complex scenes

**When to use CLI vs DSL:**
- CLI: Quick experiments, one-off renders, shell scripts
- DSL: Production scenes, complex setups, reusable components, team projects

### Basic DSL Structure

Create a Scala file in `menger-app/src/main/scala/examples/dsl/`:

```scala
package examples.dsl

import scala.language.implicitConversions
import menger.dsl.*

object MyScene:
  val scene = Scene(
    camera = Camera(
      position = (0f, 2f, 5f),
      lookAt = (0f, 0f, 0f)
    ),
    objects = List(
      Sphere(
        pos = (0f, 0f, 0f),
        material = Material.Chrome,
        size = 1.0f
      )
    ),
    lights = List(
      Directional(
        direction = (1f, -1f, -1f),
        intensity = 1.5f
      )
    )
  )

  // Optional: Register a short name
  SceneRegistry.register("my-scene", scene)
```

**Load and render:**
```bash
# By fully-qualified class name
sbt "run --scene examples.dsl.MyScene"

# By registry short name (if registered)
sbt "run --scene my-scene"

# From a standalone file, compiled at startup (works with the packaged release too)
./menger-app-0.9.0/bin/menger-app --scene my_scene.scala
```

**Standalone scene files** must contain a top-level `object` (optionally inside a `package`)
with either `val scene: Scene` or `def scene(t: Float): Scene`, within the first 60 lines.
They are compiled against a *restricted* classpath (since 0.9.0): the Scala library,
`menger-common`, `scala-logging`, and menger's `menger.dsl`, `menger.objects` and `menger.video`
packages. Imports of LibGDX, `io.github.lene.optix`, `upickle`, or menger's `engines`, `tools`,
`cli` or `input` packages no longer compile. This is deliberate: a scene file is treated as
untrusted input and the compile step is the boundary (architecture decision SA-AD-4). `SceneRegistry.register` is not needed for file
scenes. A compile error is reported with the compiler's diagnostics and the run exits.

**Animation length:** an animated scene (`def scene(t: Float)`) can also declare
`val durationSeconds = <seconds>f`. `t` is then time in seconds, and `--scene` without
`--frames`/`--t`/`--save-name`/`--headless` opens a window that plays it in real time,
looping. Scenes without it behave as before. The older name `val duration` is still read,
with a deprecation warning.

**Live reload:** `--scene my_scene.scala` in an interactive window watches the file and
reloads it on every save — geometry, lights, planes, background and render settings update,
the camera and any 4D rotation stay where they are. A save that fails to compile is logged and
the window keeps its current scene. Only static scenes reload live; turning the file into an
animated scene needs a restart.

### Core DSL Types

**Vec3 - 3D Vectors:**
```scala
// Explicit construction
val pos = Vec3(1f, 2f, 3f)

// Tuple syntax (implicit conversion)
val pos = (1f, 2f, 3f)  // Converts to Vec3

// Also works with Int and Double
val pos = (1, 2, 3)      // Converts to Vec3(1f, 2f, 3f)
val pos = (1.0, 2.0, 3.0)  // Converts to Vec3(1f, 2f, 3f)
```

**Color - RGBA Colors:**
```scala
// Hex strings
val red = Color("#FF0000")
val transparentBlue = Color("#0000FF80")  // With alpha

// RGB/RGBA components (0.0-1.0)
val green = Color(0f, 1f, 0f)
val semiTransparent = Color(1f, 1f, 1f, 0.5f)

// Presets
Color.White, Color.Black, Color.Red, Color.Green, Color.Blue

// Implicit conversion from strings
val color: Color = "#FF0000"
```

An object's `color` together with a `material` tints only the material's RGB; transparency
stays the material's own (a `color` on `Material.Glass` keeps it transparent). Without a
`material`, the colour's alpha sets the object's opacity.

**Material - PBR Materials:**
```scala
// Presets
Material.Glass      // Transparent glass (IOR 1.5)
Material.Water      // Clear water (IOR 1.33)
Material.Diamond    // Crystal (IOR 2.42)
Material.Ruby       // Deep red, absorbing, dispersive gem (IOR 1.77)
Material.Chrome     // Shiny metal
Material.Steel      // Satin grey metal, less mirror-like than Chrome
Material.Gold       // Metallic gold
Material.Copper     // Metallic copper

// Customize presets with .copy()
val brushedGold = Material.Gold.copy(roughness = 0.4f)
val tintedGlass = Material.Glass.copy(
  color = Color(0.9f, 0.95f, 1.0f, 0.02f)
)

// Factory methods
Material.matte(Color.Red)            // Matte red
Material.plastic(Color("#00FF00"))   // Green plastic
Material.metal(Color.White)          // Generic metal
Material.glass(Color.Blue)           // Blue glass

// Fully custom
Material(
  color = Color("#FF0000"),
  ior = 1.5f,
  roughness = 0.3f,
  metallic = 0.8f,
  specular = 0.9f
)
```

### Scene Objects

All scene objects share a common `rotation: Vec3` field for 3D rotation in degrees
(Sprint 19.7). Default is `Vec3.Zero` (no rotation):

```scala
// Rotate a sphere 45° around X and 30° around Y
Sphere(
  pos = (0f, 0f, 0f),
  material = Material.Chrome,
  size = 1.0f,
  rotation = Vec3(45f, 30f, 0f)
)

// Rotate a cube
Cube(
  material = Material.Gold,
  rotation = Vec3(0f, 60f, 0f)
)
```

The `rotation` field is available on every scene object.

**4D polytopes:** `Pentachoron` (5-cell), `Hexadecachoron` (16-cell), `Icositetrachoron`
(24-cell), `Hecatonicosachoron` (120-cell) and `Hexacosichoron` (600-cell) take the same
fields as `Tesseract` (`pos`, `size`, `material`, `color`, `projection`, `edgeRadius`,
`edgeMaterial`, `rotation`, ...). See the `PolytopeGallery` example.

**The size of a 4D object (menger#66).** For every regular 4D polytope
(`Tesseract` included) `size` is the circumradius: all vertices are at distance `size` from the
centre, so polytopes of one `size` project to comparable sizes (the edge lengths differ:
`Pentachoron` 1.58 x size, `Tesseract` and `Icositetrachoron` 1 x, `Hexadecachoron` 1.41 x,
`Hexacosichoron` 0.62 x, `Hecatonicosachoron` 0.27 x). The on-screen size is proportional to
`size` for every 4D object, the GPU fractals included, because the `Projection4DSpec`'s `eyeW` and
`screenW` are in units of `size`: an object of any size seen with `eyeW = 3`, `screenW = 1.5` looks
the same, only scaled. To enlarge a 4D object, change `size` alone; scaling `eyeW` and `screenW`
with it is no longer needed. `LSystem` (dimension 4) is the exception: its extent is normalised to
1 whatever its `size`, which now no longer changes its perspective strength either.

**One rule for every view:** the `eye`, `screen` and stage values of a `ProjectionSpec` (the 5D to
8D view, below) are in units of the object's `size` as well. An object of any size seen through the
same `ProjectionSpec` looks the same, scaled, and `ProjectionSpec(4, ...)` equals the 4D shorthand
view at the same numbers. This holds for `Tesseract`, the polytopes, `TesseractSponge`,
`Hypercube` and the n-sponges.

**Platonic solids:** `Tetrahedron`, `Octahedron`, `Dodecahedron` and `Icosahedron` take the
same fields as `Cube`, edge tubes included (`edgeRadius`, `edgeMaterial`).

**Cone:** the fields of `Sphere`, plus optional `apex`, `base` (world coordinates) and
`radius`. Without them the cone is centred on `pos`, `size` high along y, with a base radius
of `size / 2`:

```scala
Cone(material = Some(Material.Copper), size = 1.5f)
Cone(apex = Some(Vec3(0f, 2f, 0f)), base = Some(Vec3(0f, 0f, 0f)), radius = Some(0.5f))
```

**Cylinder:** a capped cylinder with the fields of `Cone`, but optional `p0`, `p1` (the centres
of its end caps, world coordinates; both or neither) and `radius` instead of `apex` and `base`.
Without them the cylinder is centred on `pos`, `size` high along y (turned by `rotation`), with
a radius of `size / 2`. A radius that is not positive and finite, a `size` of 0 or less, only
one of `p0`/`p1`, non-finite end points and `p0 == p1` are rejected. It is shaded opaque,
diffuse or metallic: a transparent material (Glass, Film, any colour alpha below 1) renders
opaque, and one with an IOR above 1.05 (the refractive ones, and Plastic) receives no caustic;
the scene validator reports both (`opaque-only`). It has no UV coordinates, so image textures
and texture maps have no effect on it. Procedural colouring works, but the object-local one
(`proceduralType` 11, xyz_rgb_local) spans the box `pos` ± `size / 2`, not `p0`/`p1`: with
`p0`/`p1`, set `pos` and `size` so that box covers the cylinder. See the `Plinth` example:

```scala
Cylinder(material = Some(Material.Matte))               // centred on pos, 1 high, radius 0.5
Cylinder(p0 = Some(Vec3(0f, -0.65f, 0f)), p1 = Some(Vec3(0f, -0.45f, 0f)),
  radius = Some(1.8f), material = Some(Material.matte(Color(0.85f, 0.82f, 0.76f))))
```

**4D IFS fractals:** `Menger4D` (the `TesseractSponge`'s shape), `PentachoronGasket` and
`HexadecachoronGasket` (Sierpinski gaskets of the 5-cell and the 16-cell) take a `level` and
the fields of `Tesseract`, except `scale`: they have none (see the per-axis scale below). They
are traced on the GPU without a stored mesh.
`PentachoronGasket` was called `Sierpinski4D`; the old name still compiles, deprecated.

Every command-line object type has a DSL class.

**Sphere:**
```scala
// Material only (at origin, default size)
Sphere(Material.Glass)

// Position and material
Sphere(
  pos = (-2f, 0f, 0f),
  material = Material.Chrome
)

// All parameters including rotation (Sprint 19.7)
Sphere(
  pos = (1f, 0f, 0f),
  material = Material.Gold,
  size = 1.5f,
  rotation = Vec3(0f, 45f, 0f)
)

// Color instead of material
Sphere(
  pos = (0f, 1f, 0f),
  color = Some(Color("#FF0000")),
  size = 0.8f
)
```

**Cube:**
```scala
// Same parameter patterns as Sphere
Cube(Material.Chrome)
Cube(pos = (2f, 0f, 0f), material = Material.Gold, size = 1.2f)
```

**Sponge:**
```scala
// Two sponge types (SurfaceUnfolding, the surface-subdivision sponge, was removed in 0.10.0:
// it lacked part of the sponge's surface, AD-38; VolumeFilling was renamed to Mesh then, too;
// CubeSponge, one instance per cube, was removed in 0.10.0, menger#210: use Mesh or RecursiveIAS)
Mesh               // Standard Menger sponge (20 cubes per iteration)
RecursiveIAS       // Recursive IAS sponge — supports fractional levels (1–13)

// Basic sponge
Sponge(
  spongeType = Mesh,
  level = 2f,
  material = Material.Glass
)

// With position and size
Sponge(
  pos = (-3f, 0f, 0f),
  spongeType = Mesh,
  level = 2.5f,
  material = Material.Chrome,
  size = 2.0f
)
```

**Tesseract (4D Hypercube):**
```scala
// Basic tesseract with default 4D projection
Tesseract(Material.Glass)

// With position and size
Tesseract(
  pos = (0f, 0f, 0f),
  material = Material.Chrome,
  size = 0.8f
)

// Custom 4D rotation (rotations in XW, YW, ZW planes)
Tesseract(Material.Glass).copy(
  projection = Some(Projection4DSpec(
    eyeW = 3.0f,      // 4D camera distance, in units of the object's size
    screenW = 1.5f,   // 4D projection plane, in units of the object's size
    rotXW = 30f,      // Rotation in XW plane (degrees)
    rotYW = 20f,      // Rotation in YW plane (degrees)
    rotZW = 10f       // Rotation in ZW plane (degrees)
  ))
)

// Per-axis geometry scale (four factors >= 0, after size): the w factor 0 flattens the
// tesseract to a cube, animating it 0 -> 1 grows the tesseract out of it
Tesseract(Material.Glass).copy(scale = Some(Scale[4](1f, 1f, 1f, 0.5f)))

// With edge rendering (wireframe overlay)
Tesseract(Material.Glass).copy(
  edgeRadius = Some(0.025f),
  edgeMaterial = Some(Material.Chrome)
)

// Color instead of material
Tesseract(
  pos = (1f, 0f, 0f),
  color = Some(Color("#4488FF")),
  size = 1.0f
)
```

**Per-axis scale (`Scale`):**

Every 4D object (`Tesseract`, `TesseractSponge`, the regular polytopes) takes
`scale: Option[Scale[4]]` and `Hypercube` takes `Scale[N]` for its own dimension: one factor
>= 0 per axis, applied to the object's coordinates after `size` and before rotation and
projection. The default is all 1, and a scene without `scale` renders as before. A wrong number
of factors (`Hypercube(6, scale = Some(Scale[5](...)))`) is rejected at scene load, naming both
numbers; a negative, NaN or infinite factor is rejected by `Scale` itself. The GPU IFS types
(`Menger4D`, `PentachoronGasket`, `HexadecachoronGasket`) and the 3D objects have no `scale`.

```scala
Tesseract(scale = Some(Scale[4](1f, 1f, 1f, 0.5f)))               // half as deep in w
Hypercube(5, scale = Some(Scale.identity[5].withLast(0.3f)))      // v extent 0.3 x size
```

- A factor of 0 collapses the axis. The last factor of an object is its **extrusion along the
  newest axis**: animating it 0 -> 1 grows a `Tesseract` out of a cube, or a `Hypercube(5)` out
  of a tesseract. This replaces `Projection4DSpec.wScale`; `scale` is geometry, not view, so a
  change of it rebuilds the object, where a change of `projection` re-projects it.
- **Hand-over rule.** A `Hypercube(n)` whose last factor is 0 is the `Hypercube(n - 1)`, seen
  in the same n-dimensional view. In the lower object's own (n - 1)-dimensional view it is
  bigger than the flat higher one, which is shown at `(eye - screen) / eye` of its size (0.5
  by default): swap at exactly 0 and give the higher object the size `s * eye / (eye -
  screen)` of its first projection stage for a lower object of size `s`. A 3D `Cube` to
  `Hypercube(4)` (or `Tesseract`) is the same rule. Every plane that involves the collapsing
  axis must be at a multiple of 180 degrees when it collapses. Near 0 the two copies of each
  face nearly coincide, so expect z-fighting for a few frames; edge tubes of zero length are
  not drawn.
- Examples: `CubeToTesseract` (3D to 4D) and `PenteractFold`, a penteract that unfolds out of
  the tesseract along `v` and folds back, in a loop of 12 s.
- On the command line the four factors are `scale=1,1,1,0.5` (the old `w-scale=0.5` is
  rejected, naming `scale=`); it takes the 4D polytopes and sponges.

**A 4D object in 5D to 8D (`ProjectionSpec`):**

`projection` takes a `ProjectionSpec` instead of the 4D shorthand `Projection4DSpec`. The
object (a `Tesseract`, `TesseractSponge` or a regular polytope) keeps its x y z w coordinates
and gets zeros in the further axes, is turned in the planes you list, and is projected down to
3D one dimension at a time. The axes are `x y z w v u t s` (5D adds `v`, 6D `u`, 7D `t`, 8D
`s`). The `eye`, `screen` and stage values are in units of the object's `size` (before menger#66
they were absolute): an object of any size seen through the same view looks the same, scaled.

```scala
import menger.spec.{PlaneRotation, ProjectionSpec, ProjectionStage}

Tesseract(
  material = Some(Material.Film),
  size = 1.8f,
  projection = Some(ProjectionSpec(
    dimension = 5,                    // 4 to 8
    planes = List(
      PlaneRotation("xv", 30f),       // turns first (degrees)
      PlaneRotation("wv", 20f)        // then this one
    ),
    eye = 6f, screen = 1.2f           // in units of size (effective eye 10.8); for every stage ...
    // stages = List(ProjectionStage(6f, 1.2f), ProjectionStage(4f, 1f))  // ... or one per stage
  ))
)
```

- `planes` are applied in the order written: the first turns first, and the result depends on
  the order. A plane names two distinct axes that exist in `dimension`; for a positive angle
  the second axis turns towards the first (v towards x in `xv`, as w does for a positive
  `rotXW`). A plane of axes beyond `w` turns nothing until an
  earlier plane has moved the object into them.
- The projection has `dimension - 3` stages, the first dropping the highest axis. A stage scales
  a point by `(eye - screen) / (eye - c)`, `c` being the coordinate it drops, so the stages
  compound: with the default `eye` 3 and `screen` 1.5 a flat object is at 0.5 per stage. Give
  `stages` (one `ProjectionStage(eye, screen)` per stage) to set each pair; left empty, every
  stage uses `eye` and `screen`.
- It renders on the CPU through the projection chain, without the 4D fast paths: an animation
  rebuilds the object every frame, a sponge needs a whole `level`, and the IFS types
  (`Menger4D`, `PentachoronGasket`, `HexadecachoronGasket`) take a `Projection4DSpec` only.
  Shift+drag and Shift+scroll (eye) in the render window leave it alone (the log says so
  once), and the command line has no nD projection: `--objects` keeps the 4D keys.
- The object's `scale` applies before the lift, so a scaled 4D object can be lifted into 5D or
  more.
- `ProjectionSpec(4, planes = List(PlaneRotation("zw", c), PlaneRotation("yw", b),
  PlaneRotation("xw", a)))` is `Projection4DSpec(rotXW = a, rotYW = b, rotZW = c)`.
- Example: `TesseractToPenteract`, a tesseract with a strong 5D perspective
  (`stages`), turned in `xv`, then `yv`, then `zv`.

**Vertex colouring (`colouring`):**

`Tesseract`, `Pentachoron`, `Hexadecachoron`, `Icositetrachoron`, `Hexacosichoron`,
`Hecatonicosachoron`, `TesseractSponge`, `Hypercube` and `HypercubeSponge` take
`colouring = Some(Colouring...)`, a colour for every vertex that multiplies the material's colour
and alpha and is interpolated across each face (alpha 0 is transparent, 1 opaque; every component
of the `Color` is in [0, 1], so a colouring darkens or fades the material, never brightens it:
use a light material). The IFS fractals (`Menger4D`, the gaskets) and the 3D objects have no
`colouring` parameter. There are three constructors, all functions of the vertex's way through
the projection, in units of the object's `size` (as the view's eye and screen are):

```scala
// colours painted on the object, turning with it: p is the vertex in the object's own frame,
// p(0) x, p(1) y, p(2) z, p(3) w, p(4) v, ... (a tesseract's w runs from about -1 to 1,
// whatever its size)
Tesseract(size = 1.8f, material = Some(Material.Matte),
  colouring = Some(Colouring.objectCoordinates(p => Color(0.5f + p(0), 0.5f + p(1), 0.5f + p(3)))))

// colours fixed in space, the object turning through them: p is what the first projection
// stage receives, after the view's rotations
Tesseract(size = 1.8f, material = Some(Material.Matte),
  colouring = Some(Colouring.viewCoordinates(p => Color(0.5f - p(3) / 2f, 0.3f, 0.5f + p(3) / 2f))))

// from the eye distance at each down-projection: d(0) at the first projection applied (from the
// highest dimension), d.last at the 4D to 3D projection
HypercubeSponge(5, 1f, material = Some(Material.Matte),
  colouring = Some(Colouring.eyeDistances(d => Color(1f - d(0) / 6f, 1f - d(1) / 6f, 0.6f))))
```

- **Object coordinates (`Colouring.objectCoordinates`):** `p` is the vertex in the object's own
  frame: after the object's per-axis `scale`, before the view's rotations and any lift into a
  higher dimension. It has the object's own dimension many entries (4 for a `Tesseract`, even in
  a `ProjectionSpec(5)`, N for a `Hypercube(N)`), so `p(4)` of a tesseract is an error. The
  colours stay on the object: they turn with it.
- **View coordinates (`Colouring.viewCoordinates`):** `p` is what the first projection stage
  receives, after the view's rotations (the colours change as the view turns) and the object's
  `scale`, before any projection. It has one entry per dimension of the view: 4 for the default
  view of a 4D object, N for a `ProjectionSpec(N)`, which also holds the zero coordinates a 4D
  object has beyond w.
- **Eye distances (`Colouring.eyeDistances`):** the eye distance at a projection stage is that
  stage's eye minus the coordinate the stage drops (`eye - w` for 4D to 3D, the `eyeW - depth`
  denominator of the perspective factor), in units of `size` like the eye itself. `d` has one
  entry per stage, `d(0)` the first stage applied, which drops the highest axis; a stage after
  the first sees coordinates already scaled by the stages before. A vertex at or behind a
  stage's eye is not drawn, so every `d` is positive; the nearer the eye, the smaller `d` and
  the more the stage magnifies the vertex.
- **The function** must be pure. It runs once per face corner on the 4D polytopes,
  `TesseractSponge` and `Hypercube` (the faces do not share their corners there), once per vertex
  on `HypercubeSponge`. It is not given a vertex index; memoise per vertex yourself if it is
  expensive.
- **Errors:** a `Color` outside [0, 1] or not a number, or an index past the end of `p`, fails
  the build of the mesh with the object, the constructor and the argument in the message, for
  example `colouring of tesseract (objectCoordinates): ... at p=(0.5, 0.5, -0.5, 0.5) (4
  values)`. The scene validator builds a coloured object at the sampled times and reports the
  same message as a `colouring` finding (each distinct object is built once for all sampled times, a sponge at level 1 at most and lower where its faces would pass 100000: what that does not reach is caught when the render builds the mesh). Clamp what the function
  computes.
- **Cost:** a colouring needs the CPU projection. An object with one is rebuilt, never moved in
  place, whenever its view changes, so a rotating object is recoloured every frame, as a
  `Hypercube` or `HypercubeSponge` already is, and one coloured object takes every 4D object of
  the scene off the GPU fast path (a rotation rebuilds the scene). Its vertices take 16 bytes
  more of GPU memory each. With `edgeRadius`, only the faces are coloured: the edge tubes use
  the edge material.
- **Animations:** a frame in which nothing about the object changed (a camera flight) is not
  rebuilt only if its colouring is the same instance as in the previous frame, because a
  function is compared by reference. Define it once, outside the scene function:

  ```scala
  val colouring = Colouring.eyeDistances(d => Color(1f - d(0) / 6f, 0.4f, 0.6f))
  def scene(t: Float): Scene = Scene(..., objects = List(Tesseract(colouring = Some(colouring))))
  ```

  A lambda written inside `scene(t)` is a new function every frame: that rebuilds the object
  every frame.
- The scene validator accepts a scene with a colouring; its snapshot records `colouring` as
  `"objectCoordinates"`, `"viewCoordinates"` or `"eyeDistances"`, not the function.
- Examples: `ColouredTesseract` (a tesseract coloured by view coordinates beside one coloured by
  object coordinates) and `ColouredPenteractSponge` (the eye distances of the two stages).

**Hypercube (the cube of 4 to 8 dimensions):**

`Hypercube(dimension = N)` is the cube of N dimensions: 4 is the tesseract, 5 the penteract, 6
the hexeract, up to 8. It has 2^N vertices, N * 2^(N-1) edges and C(N,2) * 2^(N-2) square faces
(5: 32, 80, 80; 8: 256, 1024, 1792). `size` is the edge length, `pos` the centre. It has the
fields of `Tesseract`, with `scale: Option[Scale[?]]` (see above) in place of its 4D one.

```scala
import menger.spec.{PlaneRotation, ProjectionSpec}

Hypercube(
  dimension = 6,
  material = Some(Material.Film),             // the faces
  size = 1.6f,
  edgeRadius = Some(0.012f),                  // one tube per edge: 192 for a 6-cube
  edgeMaterial = Some(Material.Gold),
  projection = Some(ProjectionSpec(
    dimension = 6,                            // N or more (a cube of N < D is lifted with zeros)
    planes = List(PlaneRotation("xu", 30f))   // a plane using the sixth axis u
  ))
)
```

- `projection` is a `ProjectionSpec` (see above) whose `dimension` is at least the cube's;
  left out, it is `ProjectionSpec(N)` with its defaults and no turn. A 6-cube with a
  `ProjectionSpec(5)` is rejected, the message naming both dimensions, as is a `dimension`
  outside 4 to 8.
- A cube of fewer dimensions than its view is lifted into it with zero coordinates, so a
  5-cube in `ProjectionSpec(7)` can be turned in planes using `u` and `t`: the plane `vt` moves
  it into `t`. A plane of axes the cube has not reached yet (`ts` for a 5-cube) turns nothing.
- A face or an edge tube with a vertex at or behind a stage's eye is left out, the rest is
  drawn. This holds for `Hypercube(4)` too, while the faces of a `Tesseract` are not clipped
  at an eye (lene/menger#176): the two differ there, edge tubes aside.
- It renders on the CPU through the chain, like any `ProjectionSpec` object: an animation
  rebuilds it every frame, and the window's Shift+drag leaves it alone. An 8-cube with edge
  tubes needs 1025 instances; the renderer's limit is raised for it unless you set
  `--max-instances` yourself.
- The command line has no `Hypercube`: `--objects` keeps the 4D `type=tesseract`.
- Example: `HexeractTurning`, a 6-cube with film faces and gold edges turning in `xu`.

**HypercubeSponge (the Menger sponge of 4 to 8 dimensions):**

`HypercubeSponge(dimension = N, level, maxCentreCoordinates = k)` is the Menger
sponge built from the N-cube: every axis is split in thirds, `level` times over. It has the
fields of `Hypercube` without the edge ones, and `scale: Option[Scale[?]]` (see above). It had
a `spongeType` parameter (`VolumeRemoving` or `SurfaceSubdividing`) until 0.10.0; the surface
sponge was removed (AD-38) and the parameter with it: leave it out.

```scala
HypercubeSponge(
  dimension = 5,
  level = 1.5f,                              // 0 is the penteract itself; fractional is fine
  maxCentreCoordinates = 1,                  // k, default 1
  material = Some(Material.Glass),
  size = 1.6f,
  projection = Some(ProjectionSpec(5, planes = List(PlaneRotation("xv", 30f))))
)
```

- The sponge keeps the sub-cubes of each 3-split that have at most `k` coordinates in
  the middle third. `k = 1` (default) is rule A, the generalisation of `TesseractSponge`;
  `k = N - 2` is rule B, which removes only the middle cell and its axis neighbours; `k` is
  1 to N - 1, anything else is rejected, the message naming the range.
- It draws the squares where its boundary bends, each once: a square inside the solid, or
  inside a flat 3D piece of its boundary (an internal wall of the projection), is not drawn.
- Level 0 is the n-cube, with the same faces, view and size as `Hypercube(N)`; at N = 4 the
  faces are those of `TesseractSponge`.
- The `level` the constructor accepts is limited per dimension, from the scene's triangle
  budget (`ResourceLimits`, 16M triangles today): 3, 2, 2, 1, 1 for N = 4 to 8 at k = 1,
  falling with the dimension. A level over it is rejected, the message
  naming the maximum for that dimension. This is an upper limit, taken from a cheap bound of
  the faces, not a promise that a level fits: when the scene loads, its cost is checked against
  the budget, counting the faces exactly (without building the sponge), and a scene over it is
  refused with the level that fits. A whole level costs two
  triangles per face (a 5D sponge of level 2 has 320,000 faces). A larger `k` changes the faces of every level, so a
  level that fits at `k = 1` may not at `k = 3`.
- It is drawn on the CPU through `projection` (a `ProjectionSpec` of at least N dimensions,
  default `ProjectionSpec(N)`). The sponge is built once per whole level and kept; a frame
  that only turns, scales or re-views it projects it again. There are no edge tubes.
- A fractional level fades the holes of the next level in: with an opaque material the caps of
  the lower level's holes fade out over the upper level; with a refractive one (IOR above
  1.05) the two whole levels are rendered and mixed, as for `TesseractSponge`. Both work with
  a `ProjectionSpec`. Glass refracts through the many dense internal walls of levels 2 and up
  and shows a mosaic of overlapping faces: prefer an opaque material there.
- The command line has no `HypercubeSponge` (`type=n-sponge` is refused, pointing to
  the DSL): `--objects` keeps the 4D `tesseract-sponge`.
- Example: `PenteractSpongeBreath`, a 5D sponge breathing between level 0 and 2, from
  chrome to a grey plastic.

**TesseractSponge (4D Menger Sponge):**

The 4D Menger sponge (48 sub-tesseracts per level). It had a `spongeType` parameter
(`VolumeRemoving` or `SurfaceSubdividing`) until 0.10.0; the surface sponge was removed (AD-38)
and the parameter with it: leave it out.
```scala
// Basic tesseract sponge
TesseractSponge(
  level = 1f,
  material = Material.Glass
)

// With 4D rotation and projection
TesseractSponge(
  level = 1f,
  material = Material.Chrome
).copy(
  projection = Some(Projection4DSpec(
    eyeW = 4.0f,
    screenW = 2.0f,
    rotXW = 45f,
    rotYW = 30f
  ))
)

// Fractional level (smooth interpolation)
TesseractSponge(
  level = 1.5f,
  material = Material.Glass,
  size = 0.8f
)

// With edge rendering
TesseractSponge(
  pos = (0f, 0f, 0f),
  level = 1f,
  material = Material.Glass
).copy(
  edgeRadius = Some(0.015f),
  edgeMaterial = Some(Material.Film)
)
```

### Lights

**Directional Lights:** `direction` is the direction the light travels: `(0f, -1f, 0f)`
shines straight down, `(1f, -1f, -1f)` comes from above.
```scala
// Direction only (default intensity 1.0, white)
Directional(direction = (1f, -1f, -1f))

// With intensity
Directional(
  direction = (1f, -1f, -1f),
  intensity = 1.5f
)

// With color
Directional(
  direction = (0f, -1f, 0f),
  intensity = 2.0f,
  color = "#FFCC88"  // Warm white
)
```

**Point Lights:**
```scala
// Position only
Point(position = (0f, 5f, 0f))

// With intensity and color
Point(
  position = (3f, 4f, 3f),
  intensity = 2.0f,
  color = "#FF0000"  // Red
)
```

**Area Lights:**
```scala
// Disk light above the scene, facing down
AreaLight(
  position = (0f, 4f, 0f),
  normal = (0f, -1f, 0f),
  radius = 1.5f
)

// Brighter light with more shadow samples for softer penumbra
AreaLight(
  position = (2f, 5f, 1f),
  normal = (0f, -1f, 0f),
  radius = 2.0f,
  intensity = 1.5f,
  shadowSamples = 8
)
```

**Sun:** a distant disk-shaped key light given by the direction it travels and its apparent
diameter (menger#158). It becomes an `AreaLight` of that angular size, so its shadows have a
penumbra and it can emit caustic photons.
```scala
// The sun at its real size (0.53 degrees), 1000 units away
Sun(direction = (-0.742f, -0.072f, -0.666f))

// Every parameter: Sun(direction, diameterDegrees, distance, color, intensity)
Sun(
  direction = (1f, -1f, -1f),
  diameterDegrees = 2f,        // above 0, at most 10; the sun is 0.53
  distance = 20f,              // how uniform the light is, see below; default 1000
  color = Color(1f, 0.86f, 0.4f),
  intensity = 1.5f
)
```
- `direction` is the direction the light travels, as for `Directional`; it need not be
  normalized but must not be zero.
- `intensity` means what it means for `Directional`: `Sun(intensity = k)` lights the origin like
  `Directional(intensity = k)`, at the origin. Internally the area light's intensity is
  scaled by `1 + distance^2`, because area lights fall off as `1 / (1 + r^2)` from the disk.
  That is exact at the origin only: a point `s` units toward the light is about
  `1 + 2s / distance` times brighter, so `distance` sets how uniform the light is across the
  scene (default 1000: under 1 % over +-4 units; 50 would give 18 % at 4 units). The disk's radius
  is `distance * tan(diameterDegrees / 2)`, so the disk keeps its angular size and the penumbra
  does not depend on `distance`.
- Rejected at scene load, naming the field: a zero direction, `diameterDegrees` of 0 or less or
  above 10, `distance` of 0 or less, a negative `intensity`.
- Only the first light of a scene emits caustic photons: put the `Sun` first in `lights` when the
  scene has caustics.
- The environment map emits no photons, so for caustics under an HDRI sky a `Sun` has to stand
  where the HDRI's sun is. `Sun.fromEnvMap(path)` does that: it measures the
  sun of the `.hdr` (see below), and `menger.tools.HdriSun` prints the same kind of values for a
  hand-written `Sun` (see [Finding the sun in an HDRI](user-guide.md#finding-the-sun-in-an-hdri)).
  With `ibl` on, a hand-written `Sun` counts the sun twice, once as sky and once as the `Sun`.
- `Sun.fromEnvMap(path)` (`path` relative to `--texture-dir`, as for `envMap`)
  is the sun of that environment map: it travels opposite to the direction the map's sun is in,
  its `color` and `intensity` are measured so that a matte surface facing it is lit as the map's
  sun lights it (`intensity` is the irradiance of the sun's cone over pi), and its diameter is
  the physical 0.53 degrees. The measurement reads the file with no GPU, takes under a second
  for a 4K map and is made once per file. When the scene's `envMap` is that same file and `ibl`
  is on, the renderer leaves the map's sun out of the image-based lighting, so the sun counts
  once, as the `Sun` (`Sun.measuredFromEnvMap` records which map; do not set it by hand). Put
  it first in `lights` for caustics. A render stops with a message when the file is not under
  `--texture-dir`; the scene validator, which mounts no texture directory, uses a white stand-in
  sun of intensity 1 instead.
- Example: `examples.dsl.SunKeyLight`.

### Parametric Surfaces

Define arbitrary 3D surfaces using a Scala function `f(u, v) => Vec3`. The surface is
CPU-tessellated into a triangle mesh and rendered through the full OptiX pipeline.

```scala
// Parametric sphere (closed in U, open in V — seam-welded at poles)
ParametricSurface(
  f = (u, v) => Vec3(
    math.cos(u).toFloat * math.sin(v).toFloat,
    math.cos(v).toFloat,
    math.sin(u).toFloat * math.sin(v).toFloat
  ),
  uRange = (0f, 2f * math.Pi.toFloat),
  vRange = (0f, math.Pi.toFloat),
  closedU = true,
  material = Some(Material.Glass)
)

// Torus (closed in both U and V)
val R = 1.0f; val r = 0.35f
ParametricSurface(
  f = (u, v) => Vec3(
    (R + r * math.cos(v).toFloat) * math.cos(u).toFloat,
    r * math.sin(v).toFloat,
    (R + r * math.cos(v).toFloat) * math.sin(u).toFloat
  ),
  uRange = (0f, 2f * math.Pi.toFloat),
  vRange = (0f, 2f * math.Pi.toFloat),
  closedU = true, closedV = true,
  material = Some(Material.Glass)
)

// Wavy sheet (open surface, higher resolution)
ParametricSurface(
  f = (u, v) => Vec3(u, 0.3f * math.sin(u * 2).toFloat * math.cos(v * 2).toFloat, v),
  uRange = (-2f, 2f),
  vRange = (-2f, 2f),
  uSteps = 64, vSteps = 64,
  ior = 1.5f
)
```

**Parameters:**

| Parameter | Default | Description |
|-----------|---------|-------------|
| `f` | required | Surface function `(u, v) => Vec3` |
| `uRange` | `(0, 2π)` | Range of u parameter |
| `vRange` | `(0, π)` | Range of v parameter |
| `uSteps` | `64` | Tessellation resolution along u |
| `vSteps` | `32` | Tessellation resolution along v |
| `closedU` | `false` | Weld the seam at u boundaries (e.g. cylinder, torus) |
| `closedV` | `false` | Weld the seam at v boundaries |
| `material` | `None` | Material preset (Glass, Chrome, etc.) |
| `color` | `None` | RGBA color |
| `ior` | `1.0` | Index of refraction |
| `size` | `1.0` | Uniform scale |
| `pos` | `(0,0,0)` | Position offset |

**Built-in example scenes** (load with `--scene <name>`): `parametric-sphere`,
`parametric-torus`, `parametric-wavy-sheet`, `parametric-moebius`, `parametric-klein-bottle`,
plus the caustics variants `parametric-sphere-caustics`, `parametric-torus-caustics` and the
thin-film `parametric-klein-bottle-film`. See [All built-in scenes](#all-built-in-scenes).

### Camera and Plane

**Camera:**
```scala
// Default camera
Camera.Default  // Position (0, 0, 3), looking at origin

// Custom position and lookAt
Camera(
  position = (4f, 3f, 6f),
  lookAt = (0f, 0f, 0f)
)

// With custom up vector
Camera(
  position = (0f, 5f, 0f),
  lookAt = (0f, 0f, 0f),
  up = (0f, 0f, 1f)
)

// Field of view (needs `import menger.spec.Degrees`): the HORIZONTAL angle in degrees, 1 to 179, the same whatever the image's
// aspect ratio (a taller image shows more above and below, not more to the sides).
// Left out, it is 45. A smaller angle zooms in without moving the eye.
Camera(
  position = (0f, 1f, 9f),
  fov = Some(Degrees(35f))
)
```
Example: `examples.dsl.NarrowFieldOfView`. An animated scene may change `fov` from frame to frame.

**Plane (Ground/Floor):**
```scala
// Axis syntax: Y at -2 means Y-axis plane at position -2
Plane(Y at -2, color = "#808080")

// Checkered pattern
Plane.checkered(Y at -1, ("#FFFFFF", "#000000"))

// X or Z planes
Plane(X at 5, color = "#FF0000")   // Vertical wall
Plane(Z at -3, color = "#00FF00")  // Back wall

// Image texture and PBR maps (Task 21.6) — planar UV, repeating per world unit
Plane(Y at -1, texture = Some("stone.png"), normalMap = Some("stone_n.png"))
Plane(Y at -1, texture = Some("tile.png"), roughnessMap = Some("tile_r.png"))

// Rectangular video texture (resolved relative to --texture-dir)
Cube(videoTexture = Some(VideoTexture("video/two-frame-rgba.mov")))
```

### Caustics

```scala
// High-quality preset
Some(Caustics.HighQuality)  // 500K photons, 20 iterations

// Default settings
Some(Caustics.Default)       // 100K photons, 10 iterations

// Custom configuration
Some(Caustics(
  photonsPerIteration = 250000,
  iterations = 15,
  initialRadius = Some(0.08f),
  radiusReduction = 0.75f
))

// Caustic radiance multiplied by 5, same photon budget
Some(Caustics(intensity = 5f))

// Disabled
None
```

`intensity` (default `1.0f`, range above 0 up to 100) multiplies the caustic radiance before tone
mapping: `intensity = 5f` feeds the tone map five times the radiance, `0.5f` half of it. The shown
brightness does not scale with it, because the colour is clamped after the tone map: without tone
mapping a caustic that is already bright saturates to white and grows in area rather than in
brightness, and Reinhard or ACES compress the result. A value outside the range fails the scene
with `Caustics.intensity must be in (0, 100]`. More `photonsPerIteration` or `iterations` only
reduce the noise of the caustics; they do not make them brighter. On the command line it is
`--caustics-intensity` (a scene's own `Caustics` wins).

### Fog

```scala
// Light blue-gray haze (default color)
fog = Some(Fog(density = 0.05f))

// Custom color and density
fog = Some(Fog(density = 0.15f, color = Color(0.9f, 0.9f, 0.95f)))

// Disabled (default)
fog = None
```

`density` controls attenuation rate: `exp(-density × distance)`.
At density=0.05 and distance=20, fog is ~37% of scene color.

### Environment Map

An equirectangular `.hdr` file rendered as the scene background. On its own it only paints the
background and lights nothing (the next sections' `ibl` makes it light the scene; it emits no
caustic photons either way, see `Sun`):

```scala
// Enable HDR background
envMap = Some("cliffside_2k.hdr")   // resolved relative to --texture-dir

// Disabled (default — solid background color)
envMap = None
```

The path is resolved relative to `--texture-dir` at render time. Only `.hdr` (Radiance RGBE)
is supported.

**Lighting with `ibl` on (optix-jni 0.5.3).** The environment is the sky and lighting is
physically scaled: a matte surface of albedo `a` returns `a * E / pi`, `E` the irradiance of the
map, so under a uniform sky of radiance `L` it is as bright as the background it faces. There is
no ambient fill and no 0.7 blend factor on lights, IBL and highlights, so a surface that neither
the environment nor a light reaches is black, and **the ambient setting has no effect** (the 0.3
fill, and `RenderSettings.ambient` / `--ambient` of menger#175). A light of intensity `I` and the
map's sun of irradiance `E_sun` agree when `I = E_sun / pi`; `Sun.fromEnvMap` measures exactly
that, and leaves the map's sun out of the lighting so it is not counted twice. With `ibl` off,
or without a loaded map, nothing changes: the 0.3 ambient fill plus 0.7 times the direct light.

### Environment Map Video

An equirectangular 2:1 video can be used as the animated background. It uses the same
`VideoPlayback` controls as object video textures:

```scala
envMapVideo = Some(EnvMapVideo(
  "video/two-frame-equirect-rgba.mov",
  VideoPlayback(
    timeMapping = VideoTimeMapping.TProgress,
    repeat = VideoRepeat.Loop,
    fpsOverride = Some(2.0)
  )
))
```

`envMap` and `envMapVideo` are mutually exclusive. When `ibl` is enabled, the same
sampled video frame lights the scene.

### Tone Mapping

Controls how HDR values (> 1.0) are mapped to display range [0,1]:

```scala
// No tone mapping — clamp (default, fine for non-HDR scenes)
toneMapping = ToneMapping.None

// Reinhard — smooth roll-off, recommended with HDR backgrounds
toneMapping = ToneMapping.Reinhard(exposure = 1.2f)

// ACES Narkowicz 2015 filmic — stronger contrast S-curve
toneMapping = ToneMapping.ACES(exposure = 0.9f)
```

`exposure` is a pre-tone-map multiplier. Values above 1.0 brighten; below 1.0 darken.
Tone mapping covers the whole image: lit surfaces, the env map background and caustics are each
mapped once, where their radiance becomes a display value (optix-jni 0.5.3). A reflection or
refraction carries the mapped colour of what it saw. `ToneMapping.None` clamps to [0,1].

### Ambient Light

Every surface gets an ambient fill, 0.3 times the light colour, however the lights are placed.
`RenderSettings.ambient` chooses how it is computed:

```scala
render = Some(RenderSettings(ambient = Some(Ambient.Constant)))                       // same everywhere
render = Some(RenderSettings(ambient = Some(Ambient.Occlusion())))                     // 16 samples, unlimited radius
render = Some(RenderSettings(ambient = Some(Ambient.Occlusion(samples = 32, radius = 0.5f))))
```

| Model | Effect |
|-------|--------|
| `Ambient.Constant` | The fill is the same everywhere: the holes of a sponge are as bright as its faces. |
| `Ambient.Occlusion(samples, radius)` | The fill is weighted by how much of the hemisphere above the surface is open: cavities, creases and the contact line under an object darken; a surface with nothing above it keeps the full fill. |

`samples` is the number of rays per surface point (1-64, default 16). `radius` is how far from a
surface an occluder still counts, in world units (at least 0.01, default `Float.PositiveInfinity`,
which counts every occluder at any distance). A scene without `ambient` gets
`Ambient.Occlusion(16, Float.PositiveInfinity)`. A value out of range is rejected when the scene
loads, with a message naming the field, the range and the value. The fill does not depend on
shadows, which are always on: `RenderSettings` has no field for them.

Occlusion is estimated with random rays: one frame is grainy, more `samples` or `accumulation`
smooth it. An unlimited radius is the grainiest case: an infinite floor covers half the sky of
every vertical face, and every ray counts. A finite radius darkens only what is near and is
smoother for the same number of rays. `--ambient` on the command line overrides the scene's choice
(see the [User Guide](user-guide.md#ambient-light)).

### Complete Scene Example

```scala
package examples.dsl

import scala.language.implicitConversions
import menger.dsl.*

object GlassAndMetalScene:
  val scene = Scene(
    camera = Camera(
      position = (5f, 3f, 7f),
      lookAt = (0f, 0f, 0f)
    ),

    objects = List(
      // Left: Tinted glass sphere
      Sphere(
        pos = (-2.5f, 0f, 0f),
        material = Material.Glass.copy(
          color = Color(0.9f, 0.95f, 1.0f, 0.02f)
        ),
        size = 1.0f
      ),

      // Center: Chrome cube
      Cube(
        pos = (0f, 0f, 0f),
        material = Material.Chrome,
        size = 1.2f
      ),

      // Right: Brushed gold sphere
      Sphere(
        pos = (2.5f, 0f, 0f),
        material = Material.Gold.copy(roughness = 0.3f),
        size = 1.0f
      )
    ),

    lights = List(
      // Key light from upper right
      Directional(
        direction = (1f, -1f, -1f),
        intensity = 1.5f
      ),
      // Fill light from left
      Directional(
        direction = (-1f, -0.5f, -1f),
        intensity = 0.5f
      ),
      // Warm accent from above
      Point(
        position = (0f, 5f, 0f),
        intensity = 1.2f,
        color = "#FFCC88"
      )
    ),

    plane = Some(Plane(Y at -2, color = "#404040")),
    caustics = Some(Caustics.HighQuality)
  )

  SceneRegistry.register("glass-and-metal", scene)
```

### Reusable Components Pattern

**Create a materials library (`examples/dsl/common/Materials.scala`):**
```scala
package examples.dsl.common

import menger.dsl.*

object Materials:
  val TintedGlass = Material.Glass.copy(
    color = Color(0.85f, 0.9f, 1.0f, 0.02f)
  )

  val BrushedGold = Material.Gold.copy(roughness = 0.4f)

  val RoseGold = Material.metal(Color(0.85f, 0.5f, 0.5f)).copy(
    roughness = 0.1f
  )
```

**Create a lighting library (`examples/dsl/common/Lighting.scala`):**
```scala
package examples.dsl.common

import menger.dsl.*

object Lighting:
  val ThreePointLighting = List(
    Directional(direction = (1f, -1f, -1f), intensity = 1.5f),
    Directional(direction = (-1f, -0.5f, -1f), intensity = 0.5f),
    Directional(direction = (0f, 0.5f, 1f), intensity = 0.8f)
  )

  val GoldenHourLighting = List(
    Directional(
      direction = (1f, -0.3f, -1f),
      intensity = 1.8f,
      color = "#FFCC88"  // Warm orange
    ),
    Directional(
      direction = (-1f, 0.5f, 1f),
      intensity = 0.4f,
      color = "#88AAFF"  // Cool blue
    )
  )
```

**Use in your scene:**
```scala
package examples.dsl

import scala.language.implicitConversions
import menger.dsl.*
import examples.dsl.common.Materials.*
import examples.dsl.common.Lighting.*

object MyScene:
  val scene = Scene(
    camera = Camera.Default,
    objects = List(
      Sphere(pos = (-1f, 0f, 0f), material = TintedGlass),
      Sphere(pos = (1f, 0f, 0f), material = BrushedGold)
    ),
    lights = ThreePointLighting,
    plane = Some(Plane(Y at -1, color = "#606060"))
  )
```

### Included Example Scenes

All example scenes are in `menger-app/src/main/scala/examples/dsl/`. Load them by class name
(`--scene examples.dsl.ThreeMaterials`) or, where registered, by short name.

- **SimpleScene** - Minimal single chrome sphere
- **ThreeMaterials** - Glass, Chrome, Gold showcase with two lights
- **GlassSphere** - Glass sphere with caustics on white floor
- **CausticsDemo** - High-quality caustics demonstration
- **CustomMaterials** - Five custom materials using `.copy()` and factories
- **ComplexLighting** - Five-light setup (key, fill, rim, warm, cool)
- **SpongeShowcase** - Three sponge types comparison
- **MengerShowcase** - Classic Menger Sponge with three-point lighting
- **TesseractDemo** - 4D hypercube (tesseract) with custom projection and glass material
- **ColouredTesseract**, **ColouredPenteractSponge** - per-vertex `colouring` by coordinates and by eye distances
- **PolytopeGallery** - The five regular 4D polytopes besides the tesseract, side by side
- **FilmSphere** - Thin-film interference demonstration with Film material
- **ReusableComponents** - Demonstrates importing common materials/lighting
- **MixedMetallicShowcase** - Five spheres at metallic 0.0→1.0, same roughness
- **TwoSpheres**, **CausticsCanonical**, **CausticsReference** - Caustics validation scenes
- **EnvMapDemo**, **IblSphereDemo**, **DenoiseIblDemo** - HDR environment lighting
- **PrismDispersion**, **DiamondFire** - Wavelength-dependent refraction
- **TrefoilKnot** - B-spline curve primitive
- **VideoTextureCube** - Video texture on a cube
- **RenderSettingsDemo** - Render-quality settings from the DSL
- Animated (`def scene(t: Float)`, use with `--t`, `--frames` or `--preview`):
  **OrbitingSphere**, **PulsingSponge**, **SpongeLevelAnimation**, **RotatingSilverSponge**,
  **SierpinskiHDRRotation**, **FractalWithHDR** (HDR lighting), **EnvMapVideoSponge**
  (video environment map)

#### All Built-in Scenes

Short names accepted by `--scene` (registered in `SceneIndex`):

| Topic | Short names |
|-------|-------------|
| Basics & materials | `simple`, `three-materials`, `custom-materials`, `mixed-metallic`, `film-sphere`, `reusable-components`, `render-settings-demo` |
| Sponges & 4D | `menger-showcase`, `sponge-showcase`, `tesseract-demo`, `polytope-gallery`, `coloured-tesseract`, `coloured-penteract-sponge` |
| Lighting & environment | `complex-lighting`, `env-map-demo`, `ibl-sphere-demo`, `denoise-ibl-demo` |
| Caustics | `glass-sphere`, `caustics-demo`, `two-spheres`, `two-spheres-off`, `caustics-canonical`, `caustics-canonical-off`, `caustics-canonical-parametric`, `caustics-canonical-parametric-off`, `caustics-reference`, `caustics-reference-default` |
| Parametric surfaces | `parametric-sphere`, `parametric-sphere-caustics`, `parametric-torus`, `parametric-torus-caustics`, `parametric-wavy-sheet`, `parametric-moebius`, `parametric-klein-bottle`, `parametric-klein-bottle-film` |
| Curves & textures | `trefoil-knot`, `video-texture-cube` |

The `-off` variants render the same scene with caustics disabled (for A/B comparison).

**Render an example:**
```bash
sbt "run --scene examples.dsl.ThreeMaterials"
sbt "run --scene glass-sphere"
sbt "run --scene menger-showcase"
```

### Tips and Best Practices

1. **Always import `scala.language.implicitConversions`** at the top of your scene files for tuple syntax to work
2. **Use `Some()` for optional fields** like `caustics` and `plane`
3. **Register short names** with `SceneRegistry.register()` for convenience
4. **Build component libraries** - create reusable materials and lighting in `common/` packages
5. **Use `.copy()`** to customize presets rather than defining from scratch
6. **Type safety** - let the compiler catch errors before runtime
7. **IDE support** - use IntelliJ IDEA or Metals for auto-completion and type hints

---

← [Advanced Features](advanced.md) | [User Guide Index](../USER_GUIDE.md) | → [Tutorials](tutorials.md)
