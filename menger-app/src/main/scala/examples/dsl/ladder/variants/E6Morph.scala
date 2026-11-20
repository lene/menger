package examples.dsl.ladder.variants

import examples.dsl.ladder.Choreography
import examples.dsl.ladder.Choreography.Kind
import examples.dsl.ladder.DimensionLadder
import examples.dsl.ladder.Look
import menger.dsl.Scene

/** Does the cap fade read as a morph (menger#170)? A fractional level fades the hole caps of
  * level n over level n+1. The variants differ in the breath's material only: `Metal` stays the
  * look's metal for every bell value, `Glass` stays its glass, `Today` is `Look.default` (metal
  * into glass). Everything else is the default scene: top 6, the default depths and cycle.
  * `--scene examples.dsl.ladder.variants.E6Metal --at 0,1,2,3,4,5,6` shows the seven steps from
  * level 1 to level 2 of the 3D breath, `E6Metal4` those of the 4D breath, and
  * `E6ClipMetal` plays the 3D breath from 0.3 s before level 1 for a clip. */
final case class MorphVariant(look: Look):
  val timeline: Choreography =
    Choreography(DimensionLadder.cycleSeconds, DimensionLadder.topDimension, look.depths)

  /** The seven steps of the breath of `dimension`, one per column. */
  def moments(dimension: Int): Vector[Moment] =
    MorphVariant.levels.map: level =>
      Moment(Kind.Breath, dimension, MorphVariant.inhaleU(level, timeline.breathDepth(dimension)))

  def scene(dimension: Int)(t: Float): Scene =
    DimensionLadder.sceneAt(Moment.ofColumn(timeline, moments(dimension))(t), look = look)

  /** Where the clip begins: `MorphVariant.leadSeconds` before the 3D breath reaches level 1. */
  def clipStart: Float =
    val start = moments(3).head
    Moment.of(timeline, start.kind, start.dimension, start.u) - MorphVariant.leadSeconds

  /** `t` seconds into the clip. */
  def clipScene(t: Float): Scene = DimensionLadder.sceneAt(clipStart + t, look = look)

object MorphVariant:
  /** The levels of the steps, from level 1 to level 2. */
  val levels: Vector[Float] = Vector(1.0f, 1.17f, 1.33f, 1.5f, 1.67f, 1.83f, 2.0f)

  /** How long before level 1 the clip starts. */
  val leadSeconds = 0.3f

  /** The `u` in the inhale (0 < u <= 0.5) at which `depth * bell(u)` is `level`. */
  def inhaleU(level: Float, depth: Int): Float =
    val share = level / depth
    require(share > 0f && share <= 1f, s"level $level is not reached by a breath of depth $depth")
    (math.acos(1.0 - 2.0 * share) / (2.0 * math.Pi)).toFloat

  val metal: MorphVariant =
    MorphVariant(Look.default.copy(breathMaterial = Some(_ => Look.default.metal)))
  val glass: MorphVariant =
    MorphVariant(Look.default.copy(breathMaterial = Some(_ => Look.default.glass)))
  val today: MorphVariant = MorphVariant(Look.default)

object E6Metal:
  def scene(t: Float): Scene = MorphVariant.metal.scene(3)(t)

object E6Glass:
  def scene(t: Float): Scene = MorphVariant.glass.scene(3)(t)

object E6Today:
  def scene(t: Float): Scene = MorphVariant.today.scene(3)(t)

object E6Metal4:
  def scene(t: Float): Scene = MorphVariant.metal.scene(4)(t)

object E6Glass4:
  def scene(t: Float): Scene = MorphVariant.glass.scene(4)(t)

object E6Today4:
  def scene(t: Float): Scene = MorphVariant.today.scene(4)(t)

object E6ClipMetal:
  def scene(t: Float): Scene = MorphVariant.metal.clipScene(t)

object E6ClipGlass:
  def scene(t: Float): Scene = MorphVariant.glass.clipScene(t)

object E6ClipToday:
  def scene(t: Float): Scene = MorphVariant.today.clipScene(t)
