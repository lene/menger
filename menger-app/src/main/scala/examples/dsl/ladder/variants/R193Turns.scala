package examples.dsl.ladder.variants

import scala.language.implicitConversions

import examples.dsl.ladder.Choreography
import examples.dsl.ladder.Choreography.Kind
import examples.dsl.ladder.Choreography.axisLetters
import examples.dsl.ladder.Choreography.smoothstep
import examples.dsl.ladder.DimensionLadder
import examples.dsl.ladder.Look
import menger.dsl.Scene
import menger.spec.PlaneRotation

/** The schedules of the rotation experiment (menger#193), each a `Look.Turns`. Every one keeps
  * the treatment's two rules: the descent turns only in planes among the extra axes (a 3D plane
  * the row adds does not change while the descent runs), and the loop is seamless (the 3D
  * planes' angles at phase 0 and at the cycle's end agree modulo 360). The default timeline's
  * xz turntable runs throughout in every row, as today. */
object R193Schedules:
  val tiltDegrees = 20f
  val precessionsPerAscent = 2
  private val fullTurn = 360f
  private val wakingPartners = "xyz"

  /** Today's schedule. */
  val today: Look.Turns = Look.choreographyTurns

  /** How far through the ascent `phase` is, 0 to 1; it stays 1 during the descent. */
  def ascentShare(timeline: Choreography)(phase: Float): Float =
    val descentStart = timeline.segments.find(_.kind == Kind.Collapse).fold(timeline.cycle)(_.start)
    math.min(1f, math.max(0f, phase / descentStart))

  // A yz angle goes first: a 3D object turns yz, then xz, and a higher one its planes in list order.
  private def withYz(timeline: Choreography, phase: Float, degrees: Float): List[PlaneRotation] =
    PlaneRotation("yz", degrees) :: timeline.planeAngles(phase)

  /** A fixed 20 degree yz tilt under today's schedule. */
  val tilt: Look.Turns = timeline => phase => withYz(timeline, phase, tiltDegrees)

  /** Today's xz turn and a yz turn of one full turn over the ascent, held at that turn (the
    * same orientation as 0) during the descent. */
  val twoPlanes: Look.Turns = timeline => phase =>
    withYz(timeline, phase, fullTurn * ascentShare(timeline)(phase))

  /** The turn in xz under a yz tilt of 20 degrees * sin(2 pi * 2 * s), s the share of the ascent
    * (0 to 1): two swings of the axis in the ascent, back at 0 for the descent. */
  val precess: Look.Turns = timeline => phase =>
    val swing = math.sin(2.0 * math.Pi * precessionsPerAscent * ascentShare(timeline)(phase))
    withYz(timeline, phase, tiltDegrees * swing.toFloat)

  /** The extra turn of one wake plane during the breath of its dimension: a full turn, eased in
    * and out. After the breath it stays at the full turn, which is the orientation it started
    * from. */
  private def breathTurn(timeline: Choreography, plane: String, phase: Float): Float =
    val dimension = axisLetters.indexOf(plane.last) + 1
    timeline.segments.find(s => s.kind == Kind.Breath && s.dimension == dimension).fold(0f): breath =>
      fullTurn * smoothstep((phase - breath.start) / breath.seconds)

  /** Today's schedule, and during every breath of 4D and above, the planes between the newest
    * axis and x, y, z turn one more full turn. */
  val extraBreath: Look.Turns = timeline => phase =>
    timeline.planeAngles(phase).map: rotation =>
      val plane = rotation.plane.letters
      if wakingPartners.contains(plane.head) && !wakingPartners.contains(plane.last) then
        PlaneRotation(plane, rotation.angle.value + breathTurn(timeline, plane, phase))
      else rotation

/** The place a clip starts, by what the timeline shows there. */
enum R193Place(val label: String):
  case Breath3 extends R193Place("the middle of the 3D breath, 3 s before it")
  case Fold4 extends R193Place("the fold into 4D at u = 0.25")
  case Breath5 extends R193Place("the middle of the 5D breath, 3 s before it")
  case Fold6 extends R193Place("the fold into 6D at u = 0.25")
  case Breath6 extends R193Place("the middle of the 6D breath, 2 s before it")
  case Descent extends R193Place("1 s before the descent starts (the first collapse)")

  /** The cycle time where a clip begins. */
  def start(timeline: Choreography): Float = this match
    case Breath3 => Moment.of(timeline, Kind.Breath, 3, 0.5f) - R193Row.clipSeconds / 2f
    case Fold4 => Moment.of(timeline, Kind.Fold, 4, 0.25f)
    case Breath5 => Moment.of(timeline, Kind.Breath, 5, 0.5f) - R193Row.clipSeconds / 2f
    case Fold6 => Moment.of(timeline, Kind.Fold, 6, 0.25f)
    case Breath6 => Moment.of(timeline, Kind.Breath, 6, 0.5f) - R193Row.clipSeconds / 2f
    case Descent =>
      Moment.of(timeline, Kind.Collapse, DimensionLadder.topDimension, 0f) - R193Row.leadInSeconds

/** One row of the card: the default look with another turn schedule and the rest depth it needs
  * over the default timeline (top 6, the default depths). */
final case class R193Row(turns: Look.Turns):
  val timeline: Choreography =
    Choreography(DimensionLadder.cycleSeconds, DimensionLadder.topDimension, Look.defaultDepths)

  lazy val look: Look =
    Look.default.copy(turns = turns).withMeasuredRestDepth(DimensionLadder.topDimension)

  /** The scene at cycle time `t`. */
  def scene(t: Float): Scene = DimensionLadder.sceneAt(t, look = look)

  /** The scene `t` seconds into the clip that begins at `place`. */
  def clipScene(place: R193Place)(t: Float): Scene = scene(place.start(timeline) + t)

object R193Row:
  /** The length of a clip: 6 s was planned; the breath's glass sponge took 11 s a frame, so
    * the clips were shortened to 4 s. */
  val clipSeconds = 4f

  /** How long before the descent's first collapse the `Descent` clip begins. */
  val leadInSeconds = 1f

  val today: R193Row = R193Row(R193Schedules.today)
  val tilt: R193Row = R193Row(R193Schedules.tilt)
  val twoPlanes: R193Row = R193Row(R193Schedules.twoPlanes)
  val precess: R193Row = R193Row(R193Schedules.precess)
  val extraBreath: R193Row = R193Row(R193Schedules.extraBreath)

  val named: List[(String, R193Row)] = List(
    "Today" -> today, "Tilt" -> tilt, "TwoPlanes" -> twoPlanes, "Precess" -> precess,
    "ExtraBreath" -> extraBreath)

// `--scene examples.dsl.ladder.variants.R193Tilt --t 30` is the row at cycle time 30 s.
object R193Today:
  def scene(t: Float): Scene = R193Row.today.scene(t)

object R193Tilt:
  def scene(t: Float): Scene = R193Row.tilt.scene(t)

object R193TwoPlanes:
  def scene(t: Float): Scene = R193Row.twoPlanes.scene(t)

object R193Precess:
  def scene(t: Float): Scene = R193Row.precess.scene(t)

object R193ExtraBreath:
  def scene(t: Float): Scene = R193Row.extraBreath.scene(t)

// `R193Clip<Row><Place>`: six seconds from the place, `t` counts from the clip's start.
object R193ClipTodayBreath3:
  def scene(t: Float): Scene = R193Row.today.clipScene(R193Place.Breath3)(t)

object R193ClipTodayFold4:
  def scene(t: Float): Scene = R193Row.today.clipScene(R193Place.Fold4)(t)

object R193ClipTodayBreath5:
  def scene(t: Float): Scene = R193Row.today.clipScene(R193Place.Breath5)(t)

object R193ClipTiltBreath3:
  def scene(t: Float): Scene = R193Row.tilt.clipScene(R193Place.Breath3)(t)

object R193ClipTiltFold4:
  def scene(t: Float): Scene = R193Row.tilt.clipScene(R193Place.Fold4)(t)

object R193ClipTiltBreath5:
  def scene(t: Float): Scene = R193Row.tilt.clipScene(R193Place.Breath5)(t)

object R193ClipTwoPlanesBreath3:
  def scene(t: Float): Scene = R193Row.twoPlanes.clipScene(R193Place.Breath3)(t)

object R193ClipTwoPlanesFold4:
  def scene(t: Float): Scene = R193Row.twoPlanes.clipScene(R193Place.Fold4)(t)

object R193ClipTwoPlanesBreath5:
  def scene(t: Float): Scene = R193Row.twoPlanes.clipScene(R193Place.Breath5)(t)

object R193ClipPrecessBreath3:
  def scene(t: Float): Scene = R193Row.precess.clipScene(R193Place.Breath3)(t)

object R193ClipPrecessFold4:
  def scene(t: Float): Scene = R193Row.precess.clipScene(R193Place.Fold4)(t)

object R193ClipPrecessBreath5:
  def scene(t: Float): Scene = R193Row.precess.clipScene(R193Place.Breath5)(t)

object R193ClipExtraBreathBreath3:
  def scene(t: Float): Scene = R193Row.extraBreath.clipScene(R193Place.Breath3)(t)

object R193ClipExtraBreathFold4:
  def scene(t: Float): Scene = R193Row.extraBreath.clipScene(R193Place.Fold4)(t)

object R193ClipExtraBreathBreath5:
  def scene(t: Float): Scene = R193Row.extraBreath.clipScene(R193Place.Breath5)(t)

// The 6D parts and the descent (menger#193, follow-up menger#200).
object R193ClipTodayFold6:
  def scene(t: Float): Scene = R193Row.today.clipScene(R193Place.Fold6)(t)

object R193ClipTodayBreath6:
  def scene(t: Float): Scene = R193Row.today.clipScene(R193Place.Breath6)(t)

object R193ClipTodayDescent:
  def scene(t: Float): Scene = R193Row.today.clipScene(R193Place.Descent)(t)

object R193ClipTiltFold6:
  def scene(t: Float): Scene = R193Row.tilt.clipScene(R193Place.Fold6)(t)

object R193ClipTiltBreath6:
  def scene(t: Float): Scene = R193Row.tilt.clipScene(R193Place.Breath6)(t)

object R193ClipTiltDescent:
  def scene(t: Float): Scene = R193Row.tilt.clipScene(R193Place.Descent)(t)

object R193ClipTwoPlanesFold6:
  def scene(t: Float): Scene = R193Row.twoPlanes.clipScene(R193Place.Fold6)(t)

object R193ClipTwoPlanesBreath6:
  def scene(t: Float): Scene = R193Row.twoPlanes.clipScene(R193Place.Breath6)(t)

object R193ClipTwoPlanesDescent:
  def scene(t: Float): Scene = R193Row.twoPlanes.clipScene(R193Place.Descent)(t)

object R193ClipPrecessFold6:
  def scene(t: Float): Scene = R193Row.precess.clipScene(R193Place.Fold6)(t)

object R193ClipPrecessBreath6:
  def scene(t: Float): Scene = R193Row.precess.clipScene(R193Place.Breath6)(t)

object R193ClipPrecessDescent:
  def scene(t: Float): Scene = R193Row.precess.clipScene(R193Place.Descent)(t)

object R193ClipExtraBreathFold6:
  def scene(t: Float): Scene = R193Row.extraBreath.clipScene(R193Place.Fold6)(t)

object R193ClipExtraBreathBreath6:
  def scene(t: Float): Scene = R193Row.extraBreath.clipScene(R193Place.Breath6)(t)

object R193ClipExtraBreathDescent:
  def scene(t: Float): Scene = R193Row.extraBreath.clipScene(R193Place.Descent)(t)
