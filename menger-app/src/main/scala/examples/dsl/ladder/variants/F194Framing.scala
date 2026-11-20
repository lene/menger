package examples.dsl.ladder.variants

import examples.dsl.ladder.Choreography
import examples.dsl.ladder.Choreography.Kind
import examples.dsl.ladder.DimensionLadder
import examples.dsl.ladder.Fit
import examples.dsl.ladder.Framing
import examples.dsl.ladder.Look
import menger.dsl.Scene

/** How the camera frames the ladder (menger#194): the default look, top 6 and the default
  * timeline, with one `Framing` per row. The framing only moves the camera, so every row shows
  * the same object at the same moment. `--scene examples.dsl.ladder.variants.F194Today
  * --at 0,1,2,3,4,5,6` is the columns of `moments`. A field of view other than 45 degrees reaches
  * the renderer only through its `menger.horizontalFovDegrees` property (see `F194Numbers`). */
object F194Framing:
  val top: Int = DimensionLadder.topDimension

  /** The hold, and the moment of each kind of segment where the object is largest: the peak of
    * each breath, the full cube at the end of a fold, the start of the collapse. */
  val moments: Vector[Moment] = Vector(
    Moment(Kind.Hold, 3, 0.5f), Moment(Kind.Breath, 3, 0.5f), Moment(Kind.Fold, 4, 1f),
    Moment(Kind.Breath, 4, 0.5f), Moment(Kind.Fold, 6, 1f), Moment(Kind.Breath, 6, 0.5f),
    Moment(Kind.Collapse, 6, 0f))

  val today: Framing = Framing.default
  val extent45: Framing = Framing(fit = Fit.Extent)
  val extent35: Framing = Framing(fovDegrees = 35f, fit = Fit.Extent)
  val bound85: Framing = Framing(margin = 0.85f)

  /** The rows by name, in the order of the sheet. */
  val rows: List[(String, Framing)] = List(
    "F194Today" -> today, "F194Extent45" -> extent45, "F194Extent35" -> extent35,
    "F194Bound85" -> bound85)

  def look(framing: Framing): Look = Look.default.copy(framing = framing)

  val timeline: Choreography =
    Choreography(DimensionLadder.cycleSeconds, top, Look.defaultDepths)

  def scene(framing: Framing)(t: Float): Scene =
    DimensionLadder.sceneAt(Moment.ofColumn(timeline, moments)(t), look = look(framing))

object F194Today:
  def scene(t: Float): Scene = F194Framing.scene(F194Framing.today)(t)

object F194Extent45:
  def scene(t: Float): Scene = F194Framing.scene(F194Framing.extent45)(t)

object F194Extent35:
  def scene(t: Float): Scene = F194Framing.scene(F194Framing.extent35)(t)

object F194Bound85:
  def scene(t: Float): Scene = F194Framing.scene(F194Framing.bound85)(t)
