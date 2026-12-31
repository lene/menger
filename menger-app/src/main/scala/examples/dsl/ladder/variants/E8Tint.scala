package examples.dsl.ladder.variants

import examples.dsl.ladder.Choreography
import examples.dsl.ladder.Choreography.Kind
import examples.dsl.ladder.DimensionLadder
import examples.dsl.ladder.Look
import menger.dsl.Color
import menger.dsl.Material
import menger.dsl.Scene

/** Which hue the scene's tint takes (menger#172, round 1): "a hue from the highest dimension
  * reached". Each row sets the metal to the hue and tints the glass of the top dimension's breath
  * with it; every other breath keeps the default clear glass, since `Look.breathMaterial` does not
  * know the dimension and the tint is the top's. The columns (`--at 0,1,2`): the hold, the
  * middle of the top's breath, and the middle of the last collapse, where the metal cube returns.
  * Round 2, when the tint appears and how it rides through the descent, waits for the hue. */
object E8Tint:
  val top: Int = DimensionLadder.topDimension

  val moments: Vector[Moment] = Vector(
    Moment(Kind.Hold, 3, 0.5f), Moment(Kind.Breath, top, 0.5f), Moment(Kind.Collapse, 4, 0.5f))

  val today: Color = DimensionLadder.tint
  val gold: Color = Color(1.00f, 0.86f, 0.57f)
  val rose: Color = Color(0.95f, 0.76f, 0.76f)
  val teal: Color = Color(0.62f, 0.86f, 0.84f)
  val neutral: Color = Color(0.80f, 0.80f, 0.80f)

  val timeline: Choreography =
    Choreography(DimensionLadder.cycleSeconds, top, Look.defaultDepths)

  /** The default look with the metal in `hue`. */
  def metalLook(hue: Color): Look = Look.default.copy(metal = Material.metal(hue))

  /** The same, with the glass of the breath tinted too: the look of the top's breath. */
  def tintedLook(hue: Color): Look = metalLook(hue).copy(glass = Material.glass(hue))

  private def isTopBreath(t: Float): Boolean =
    val (segment, _) = timeline.segmentAt(timeline.phaseOf(t))
    segment.kind == Kind.Breath && segment.dimension == top

  def scene(hue: Color)(column: Float): Scene =
    val t = Moment.ofColumn(timeline, moments)(column)
    DimensionLadder.sceneAt(t, look = if isTopBreath(t) then tintedLook(hue) else metalLook(hue))

/** The control: the default look, whose metal has today's tint and whose glass is clear. */
object E8Default:
  def scene(column: Float): Scene =
    DimensionLadder.sceneAt(Moment.ofColumn(E8Tint.timeline, E8Tint.moments)(column))

object E8Today:
  def scene(column: Float): Scene = E8Tint.scene(E8Tint.today)(column)

object E8Gold:
  def scene(column: Float): Scene = E8Tint.scene(E8Tint.gold)(column)

object E8Rose:
  def scene(column: Float): Scene = E8Tint.scene(E8Tint.rose)(column)

object E8Teal:
  def scene(column: Float): Scene = E8Tint.scene(E8Tint.teal)(column)

object E8Neutral:
  def scene(column: Float): Scene = E8Tint.scene(E8Tint.neutral)(column)
