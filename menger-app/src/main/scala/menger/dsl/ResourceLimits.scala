package menger.dsl

import scala.annotation.tailrec

import menger.common.Const
import menger.objects.LSystemGrammar
import menger.objects.higher_d.NdSponge

/** Central resource ceilings, enforced identically wherever a scene can request them: DSL
  * object constructors' `require`s, the CLI `ObjectSpecParser`, and
  * `InteractiveEngine`'s level table. One number per limit instead of several copies that can
  * drift apart -- a DSL scene had no upper bound at all on sponge/L-system/parametric-surface
  * size, only the CLI path did (usability review 2026-09, T1#3).
  */
object ResourceLimits:

  /** `warnAt`: log a slowness warning at or above this level. `max`: hard reject above this
    * level (`require`/`Left`, not just a log line). */
  case class LevelLimit(warnAt: Int, max: Int)

  // One limit per 3D sponge type (usability review 2026-10, session 4, F86).
  // `Const.Engine.cubeSpongeMaxLevel` predates the split and names the 3D ("cube-based")
  // sponges as a family; the `cube-sponge` type it was named after is removed (menger#210).

  /** `sponge`: one CPU mesh of the 20^level cubes' visible faces. Level 5 (13.1M
    * triangles) used to run the render window out of memory while it was merged level by
    * level; written straight into the two mesh arrays, in parallel, the build takes under a second
    * and needs no more heap than the mesh itself, about 1 GB (measured 2026-11-16, menger#68). */
  val spongeLevel: LevelLimit =
    LevelLimit(Const.Engine.spongeLevelWarningThreshold, Const.Engine.cubeSpongeMaxLevel)

  /** Edge tubes on a 3D mesh sponge (`MeshEdges3D`): one cylinder instance per edge, 22,512
    * at level 3 and 427,728 at level 4, past `Const.maxInstancesLimit`. Checked from the level
    * (`SceneCost`), since counting the edges means building the mesh: refusing a level-4
    * sponge's edges that way took 5 GB (menger#132). A fractional level draws the next level's
    * edges too, so 3.x is over as well. */
  val edgeTubeSpongeMaxLevel = 3
  val tesseractSpongeLevel: LevelLimit =
    LevelLimit(Const.Engine.tesseractSpongeWarnLevel, Const.Engine.tesseractSpongeMaxLevel)

  /** Every face of a mesh sponge or n-cube is a square: two triangles. */
  val TrianglesPerFace = 2L

  /** How many times over the budget the cheap face-count bound may run before an n-sponge level
    * is refused without counting. The count is exact and free, so this only caps the key array
    * that a build allocates. */
  val NdSpongeBoundHeadroom = 4L

  /** The upper limit of an n-sponge's level (`HypercubeSponge.level`) in `n` dimensions at the
    * default k: the highest level whose cheap bound of faces is within [[NdSpongeBoundHeadroom]]
    * times the scene's triangle budget and which the build can allocate. It is a limit on what a
    * constructor accepts, not a promise that the level fits: the bound is up to about 2x above
    * the true face count, so `SceneCost` decides a scene at load time, counting exactly. At 16M
    * triangles the limits are 3, 2, 2, 1, 1 (4D to 8D). The highest level offered is no promise
    * that it fits. `sceneMaxTriangles` is read on every call, so a budget made configurable
    * (menger#179) moves the limit with it. */
  def ndSpongeLevel(n: Int): LevelLimit =
    // ponytail: the 4x headroom lets the exact count in SceneCost decide the levels between the
    // bound and the budget; it is no promise that a level up to the bound fits.
    def admitted(level: Int): Boolean =
      NdSponge.isBuildable(n, level, NdSponge.DefaultMaxCentreCoordinates) &&
        ndSpongeBoundAdmits(
          NdSponge.upperBoundFaces(n, level, NdSponge.DefaultMaxCentreCoordinates)
        )
    @tailrec
    def highest(level: Int): Int = if admitted(level + 1) then highest(level + 1) else level
    val max = highest(0)
    LevelLimit(max, max)

  /** Whether an n-sponge with at most `upperBoundFaces` faces is within the bound's headroom
    * over `budget` triangles (`sceneMaxTriangles` unless the engine knows the free GPU memory):
    * divided, not multiplied, since the bound saturates at Long.MaxValue. */
  def ndSpongeBoundAdmits(upperBoundFaces: Long, budget: Long = sceneMaxTriangles): Boolean =
    upperBoundFaces / NdSpongeBoundHeadroom <= budget / TrianglesPerFace

  /** Keyed by normalized object-type name (`menger.spec.ObjectType.normalize`). Shared by
    * `InteractiveEngine`'s level table and `ObjectSpecParser.validateSpongeLevel`. */
  val levelLimitByObjectType: Map[String, LevelLimit] = Map(
    "sponge"                   -> spongeLevel,
    "tesseract-sponge"         -> tesseractSpongeLevel,
  )

  /** `sponge-recursive-ias` accepts levels from `recursiveIasMinLevel` up to (excluding)
    * `recursiveIasMaxLevel + 1`; it has no entry in `levelLimitByObjectType` because it shares
    * none of the mesh-based types' ceilings (usability review 2026-10, session 3, F59). */
  val recursiveIasMinLevel = 1
  val recursiveIasMaxLevel = 13

  /** Recursion-depth ceiling shared by all three GPU-projected 4D IFS types (menger4d,
    * sierpinski4d, hexadecachoron4d, `Instanced4DSceneBuilder`'s `IFS4DType.maxLevel`). The
    * shaders' depth-first stacks are sized for exactly this level at compile time
    * (`IFS4D_MAX_LEVEL`), so every level the DSL accepts is traversed in full. The dsl layer
    * may not see menger-geometry, so the number is repeated there (`Ifs4dLevels.Max`) and in the
    * shaders' header; `Ifs4dTraversalStackSuite` keeps the three equal.
    */
  val ifs4dMaxLevel = 14

  /** `LSystem.iterations` upper bound (`SceneObject.scala`'s `LSystem` already enforces this
    * at DSL construction time; the CLI `--objects type=lsystem:level=N` path did not). */
  val lsystemMaxIterations = 12

  /** `ParametricSurface.uSteps * vSteps` upper bound -- was a log-and-continue warning
    * (`MemoryWarningThreshold`), now a hard reject. */
  val parametricSurfaceMaxSamples = 1_000_000L

  /** `RenderSettings.accumulation` / `--accumulation-frames` upper bound. Every accumulation frame
    * re-runs the whole render, caustics included; the corpus goes up to 64. */
  val renderAccumulationMax = 256

  // --- Render output caps (decided by user 2026-12-10: "8K, 36k frames", menger#140) -------------
  // Enforced by the CLI (`CliValidation`) and mirrored by `docker/scene-validator/render-caps.sh`
  // (a test holds the two to the same numbers): the render window's host X server is sized from
  // `--width`/`--height` outside any cgroup, and every frame is a file on a writable mount.

  /** 8K UHD: 7680 x 4320. */
  val Uhd8kWidth = 7680
  val Uhd8kHeight = 4320

  /** Either side may be as long as 8K UHD's long one (a portrait render), but together they may
    * not exceed 8K UHD's pixel count: 7680 x 7680 is within each cap and 1.8 times the pixels. */
  val renderMaxWidth = Uhd8kWidth
  val renderMaxHeight = Uhd8kWidth
  val renderMaxPixels: Long = Uhd8kWidth.toLong * Uhd8kHeight

  /** `--frames` and the total of `--animate`'s `frames=N` parts: 20 minutes at 30 fps. */
  val renderMaxFrames = 36_000

  /** `Occlusion.samples` / `--ambient occlusion:<samples>` upper bound: the ceiling optix-jni
    * checks in `setAmbient` (`kMaxAmbientSamples`). The lower bound is 1. */
  val ambientSamplesMax = 64

  /** `Occlusion.radius` lower bound (world units; infinity is allowed and means unlimited):
    * optix-jni's `kMinAmbientRadius`. */
  val ambientRadiusMin = 0.01f

  // --- Scene-wide budget (review 2026-10-14, menger#80) -----------------------------------
  // Each limit above caps one field; the budget caps what they multiply into, so a scene with
  // every field inside its own cap still cannot hang or run the host renderer out of memory.
  // Checked by `SceneCost` in SceneValidator (a scene defect the agent can repair) and before
  // every engine build.

  /** Triangles held at once by all mesh objects, both levels of a fractional one counted. One
    * level-5 sponge (13.1M, about 4.5 GB heap) fits; two -- which ran the render window
    * out of memory in usability sessions 3 and 4 -- do not. This is the budget wherever the free
    * GPU memory is unknown (the scene validator and the manifest, which see no GPU, an engine
    * before it has a renderer); an engine with a renderer uses what the free GPU memory takes
    * instead (`VramBudget`, menger#179), which on a bigger GPU is more. */
  val sceneMaxTriangles = 16_000_000L

  /** Symbols of expanded L-system strings and control points of curves, all objects together:
    * what a build of these objects (neither has a triangle mesh) allocates and walks. It is the
    * longest string one L-system rewrite may reach (`LSystemGrammar.MaxLength`), which that
    * rewrite already refused one step too late. */
  val sceneMaxProceduralElements: Long = LSystemGrammar.MaxLength

  /** Whole renders per displayed frame: level-mix worlds (`LevelMix.worldCount`) x accumulation. */
  val sceneMaxRendersPerFrame = 128L

  /** Caustics photons traced per displayed frame: photons x iterations x renders per frame.
    * `Caustics.HighQuality` (10^7 per render) at 128 renders fits. */
  val sceneMaxPhotonsPerFrame = 2_000_000_000L
