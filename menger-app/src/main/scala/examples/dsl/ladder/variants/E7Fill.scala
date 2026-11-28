package examples.dsl.ladder.variants

import examples.dsl.ladder.Choreography
import examples.dsl.ladder.Choreography.Kind
import examples.dsl.ladder.DimensionLadder
import examples.dsl.ladder.Look
import examples.dsl.ladder.Stage
import menger.dsl.Color
import menger.dsl.IBL
import menger.dsl.Point
import menger.dsl.Scene
import menger.dsl.Vec3

/** Fill light for the backlit cube (menger#171): the default look with other light besides the
  * sun, which stays the first light (only the first light emits caustic photons). The columns
  * (`--at 0,1,2,3,4,5`): the hold, the metal tesseract that has just solidified, the middle of
  * the 3D breath, the middle of the 5D fold, and the two moments the metal and the glass go
  * nearly black (menger#202 renders): the start of the 4D unsolidify and the end of the 4D
  * breath, so that one sheet shows whether a fill cures those as well. */
object E7Fill:
  val top: Int = DimensionLadder.topDimension

  val moments: Vector[Moment] = Vector(
    Moment(Kind.Hold, 3, 0.5f), Moment(Kind.Solidify, 4, 1f), Moment(Kind.Breath, 3, 0.5f),
    Moment(Kind.Fold, 5, 0.5f), Moment(Kind.Unsolidify, 4, 0.05f), Moment(Kind.Breath, 4, 0.95f))

  // More sky light: the sun counts once, so a stronger map adds only sky.
  val sky15: IBL = IBL(strength = 1.5f)
  val sky20: IBL = IBL(strength = 2.0f)

  // The light the stone throws back: a share of the sun's irradiance at the object's centre.
  val bounceShare = 0.08f
  // Where it stands: this far from the plinth's axis toward the camera, this high above its top.
  private val bounceRadius = 1.2f
  private val bounceHeight = 0.15f

  // The share of the sun the key light keeps in the SunDown row, and what the sky gets.
  val sunDownShare = 0.6f
  val sunDownIbl: IBL = IBL(strength = 1.0f)

  val timeline: Choreography =
    Choreography(DimensionLadder.cycleSeconds, top, Look.defaultDepths)

  private val stage: Stage =
    Stage(Look.default.keyLight.direction, Stage.restDepth(top), Look.default.framing)

  // The camera stands on one side of the plinth for the whole cycle; the point light goes between
  // it and the object.
  private def towardsCamera: Vec3 =
    val position = stage.cameraAt(timeline.segments.head, 0f).position
    Vec3(position.x, 0f, position.z).normalize

  // The plinth's colour scaled to a largest channel of 1: the stone's warm tint at full strength.
  private def stoneTint: Color =
    val colour = stage.plinth.material.fold(Color.White)(_.color)
    val largest = math.max(colour.r, math.max(colour.g, colour.b))
    Color(colour.r / largest, colour.g / largest, colour.b / largest)

  /** A point light whose light at the object's centre is `bounceShare` of the sun's: its falloff is
    * 1 / (1 + d^2) at distance d, so the intensity is scaled up by that. */
  def bounce: Point =
    val position = towardsCamera * bounceRadius + Vec3(0f, Stage.plinthTopY + bounceHeight, 0f)
    val distance = (position - stage.centre).magnitude
    Point(position = position, color = stoneTint,
      intensity = bounceShare * Look.default.keyLight.intensity * (1f + distance * distance))

  def look(fills: List[Point] = Nil, ibl: IBL = Look.default.ibl, sunShare: Float = 1f): Look =
    val sun = Look.default.keyLight
    Look.default.copy(keyLight = sun.copy(intensity = sun.intensity * sunShare),
      fillLights = fills, ibl = ibl)

  def scene(look: Look)(t: Float): Scene =
    DimensionLadder.sceneAt(Moment.ofColumn(timeline, moments)(t), look = look)

object E7None:
  def scene(t: Float): Scene = E7Fill.scene(E7Fill.look())(t)

object E7Sky15:
  def scene(t: Float): Scene = E7Fill.scene(E7Fill.look(ibl = E7Fill.sky15))(t)

object E7Sky20:
  def scene(t: Float): Scene = E7Fill.scene(E7Fill.look(ibl = E7Fill.sky20))(t)

object E7Bounce:
  def scene(t: Float): Scene = E7Fill.scene(E7Fill.look(fills = List(E7Fill.bounce)))(t)

object E7BounceSky:
  def scene(t: Float): Scene =
    E7Fill.scene(E7Fill.look(fills = List(E7Fill.bounce), ibl = E7Fill.sky15))(t)

object E7SunDown:
  def scene(t: Float): Scene =
    E7Fill.scene(E7Fill.look(ibl = E7Fill.sunDownIbl, sunShare = E7Fill.sunDownShare))(t)
