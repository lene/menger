package examples.dsl.ladder.variants

import examples.dsl.ladder.Choreography
import examples.dsl.ladder.Choreography.Kind
import examples.dsl.ladder.DimensionLadder
import examples.dsl.ladder.Look
import menger.dsl.Caustics
import menger.dsl.Scene

/** Does the caustic flicker or swim from frame to frame, and what removes it (menger#161)? Every
  * row is the default look with other photon counts, over a clip of one second (30 frames at
  * 30 fps, `scene(t)` for t = 0 to 1) centred on the middle of the 3D breath, where the object
  * turns and the caustic moves across the plinth. The rows differ only in `Look.caustics`;
  * `E1Off` has none, and shows how much of the clip's flicker is not the caustic's. */
object E1Caustics:
  val clipSeconds = 1f

  val timeline: Choreography =
    Choreography(DimensionLadder.cycleSeconds, DimensionLadder.topDimension, Look.defaultDepths)

  /** Where the clip begins: half a second before the middle of the 3D breath. */
  def clipStart: Float = Moment.of(timeline, Kind.Breath, 3, 0.5f) - clipSeconds / 2f

  private val today = Look.default.caustics

  val few: Caustics = today.copy(photonsPerIteration = 50000)
  val moreIterations: Caustics = today.copy(iterations = 20)
  val many: Caustics = today.copy(photonsPerIteration = 1000000)

  def look(caustics: Caustics): Look = Look.default.copy(caustics = caustics)

  def scene(caustics: Caustics)(t: Float): Scene =
    DimensionLadder.sceneAt(clipStart + t, look = look(caustics))

object E1Off:
  def scene(t: Float): Scene = E1Caustics.scene(Caustics.Disabled)(t)

object E1Today:
  def scene(t: Float): Scene = E1Caustics.scene(Look.default.caustics)(t)

object E1Few:
  def scene(t: Float): Scene = E1Caustics.scene(E1Caustics.few)(t)

object E1Iter:
  def scene(t: Float): Scene = E1Caustics.scene(E1Caustics.moreIterations)(t)

object E1Many:
  def scene(t: Float): Scene = E1Caustics.scene(E1Caustics.many)(t)
