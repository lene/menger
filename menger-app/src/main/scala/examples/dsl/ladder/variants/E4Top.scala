package examples.dsl.ladder.variants

import examples.dsl.ladder.Choreography
import examples.dsl.ladder.Choreography.Kind
import examples.dsl.ladder.DimensionLadder
import examples.dsl.ladder.Look
import examples.dsl.ladder.RestDepth
import menger.dsl.Scene

/** How high the ladder may climb (menger#168): the ladder with `top` as its top dimension and
  * a breath of depth 1 at that dimension, on its own natural cycle, with the rest depth of the
  * object that cycle holds. `--scene examples.dsl.ladder.variants.E4Top6 --at 0,1,2,3,4` shows
  * the moments of `moments`; `E4Fold6` plays the fold into the top for a clip. */
final case class TopVariant(top: Int):
  val depths: Map[Int, Int] = Look.defaultDepths + (top -> 1)

  val cycle: Float = Choreography.naturalCycle(top, depths)

  val timeline: Choreography = Choreography(cycle, top, depths)

  val look: Look =
    val withDepths = Look.default.copy(depths = depths)
    withDepths.copy(restDepth = Some(RestDepth.measure(top, withDepths, cycle)))

  /** The five columns of the sheet: the middle of the fold into the top, the full top cube, the
    * solid metal one, the level-1 sponge at the peak of its breath, and half way to it. */
  val moments: Vector[Moment] = Vector(
    Moment(Kind.Fold, top, 0.5f), Moment(Kind.Fold, top, 1f), Moment(Kind.Solidify, top, 1f),
    Moment(Kind.Breath, top, 0.5f), Moment(Kind.Breath, top, 0.25f))

  /** Where the fold into the top begins, for the clip. */
  def foldStart: Float = Moment.of(timeline, Kind.Fold, top, 0f)

  def scene(t: Float): Scene =
    DimensionLadder.sceneAt(Moment.ofColumn(timeline, moments)(t), cycle, top, look)

  /** `t` seconds into the fold into the top. */
  def foldScene(t: Float): Scene = DimensionLadder.sceneAt(foldStart + t, cycle, top, look)

object E4Top5:
  private val variant = TopVariant(5)
  def scene(t: Float): Scene = variant.scene(t)

object E4Top6:
  private val variant = TopVariant(6)
  def scene(t: Float): Scene = variant.scene(t)

object E4Top7:
  private val variant = TopVariant(7)
  def scene(t: Float): Scene = variant.scene(t)

object E4Top8:
  private val variant = TopVariant(8)
  def scene(t: Float): Scene = variant.scene(t)

object E4Fold5:
  private val variant = TopVariant(5)
  def scene(t: Float): Scene = variant.foldScene(t)

object E4Fold6:
  private val variant = TopVariant(6)
  def scene(t: Float): Scene = variant.foldScene(t)

object E4Fold7:
  private val variant = TopVariant(7)
  def scene(t: Float): Scene = variant.foldScene(t)

object E4Fold8:
  private val variant = TopVariant(8)
  def scene(t: Float): Scene = variant.foldScene(t)
