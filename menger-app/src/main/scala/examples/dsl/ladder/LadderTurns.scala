package examples.dsl.ladder

import examples.dsl.ladder.Choreography.Kind
import examples.dsl.ladder.Choreography.Segment
import examples.dsl.ladder.Choreography.dimensionOfPlane
import examples.dsl.ladder.Choreography.fullTurn
import examples.dsl.ladder.Choreography.isWakePlane
import examples.dsl.ladder.Choreography.smoothstep
import menger.spec.PlaneRotation

/** The turn schedule of the default look (menger#193, decided 2026-11-21: "precess in 3D, two
  * planes in 4, extra breath in 5"; the 6D breath continues the extra breath, menger#200):
  *  - the timeline's own turns and the xz turntable, throughout, the descent included;
  *  - yz, the plane the schedule adds: in 3D the axis precesses, swinging once each way to
  *    +-`swingDegrees`; in 4D yz turns one full turn; from then on it rests, upright (360 is 0);
  *  - the planes between the newest axis and x, y, z turn one more eased full turn: in the breath
  *    of 5D, and from the fold into 6D to the end of its breath.
  *
  * Every angle is continuous at every hand-over, and so is its angular velocity: the swing
  * starts and ends upright, at rest, and every other turn is a smoothstep. The loop is seamless
  * (yz is 0 at phase 0 and 360 at the end), and the descent changes no 3D plane but xz. */
object LadderTurns:
  val swingDegrees = 20f
  private[ladder] val firstExtraBreathDimension = 5
  // The extra turn starts with the fold into the dimension from here up. The user decided it for
  // 6D (menger#200): the breath alone is too short for a full turn at a gentle pace. Spreading
  // 7D and 8D the same way is proposed (agent), not decided; the default top is 6.
  private[ladder] val firstSpreadDimension = 6
  private val yzPlane = "yz"
  // sin(2 pi s) sin^2(pi s) peaks at 3 sqrt(3) / 8, at s = 1/3 (and its negative at 2/3).
  private val swingShapePeak = 3.0 * math.sqrt(3.0) / 8.0

  /** The hand-overs of yz: where 3D ends and the full turn begins, where it ends, and where the
    * ascent ends. */
  private final case class Spans(foldTo4: Float, turnEnd: Float, descentStart: Float)

  private def spansOf(timeline: Choreography): Spans =
    def startOf(kind: Kind, dimension: Int): Option[Float] =
      timeline.segments.find(s => s.kind == kind && s.dimension == dimension).map(_.start)
    val descentStart = startOf(Kind.Collapse, timeline.top).getOrElse(timeline.cycle)
    val foldTo4 = startOf(Kind.Fold, Choreography.minTop).getOrElse(descentStart)
    Spans(foldTo4, startOf(Kind.Fold, Choreography.minTop + 1).getOrElse(descentStart),
      descentStart)

  /** One swing each way from rest, back to rest: zero angle, velocity and acceleration at both
    * ends, `swingDegrees` at the peaks. `share` is how far through the swing, 0 to 1. */
  private def swingDegreesAt(share: Float): Float =
    val angle = 2.0 * math.Pi * share
    val shape = math.sin(angle) * (1.0 - math.cos(angle)) / 2.0
    (swingDegrees * shape / swingShapePeak).toFloat

  /** The angle of yz at `phase`: the swing in 3D, then the full turn, smoothstepped over the 4D
    * span, then held. */
  private def yzDegrees(timeline: Choreography)(phase: Float): Float =
    val spans = spansOf(timeline)
    if phase < spans.foldTo4 then swingDegreesAt(phase / spans.foldTo4)
    else fullTurn * smoothstep((phase - spans.foldTo4) / (spans.turnEnd - spans.foldTo4))

  private def segmentOf(timeline: Choreography, kind: Kind, dimension: Int): Option[Segment] =
    timeline.segments.find(s => s.kind == kind && s.dimension == dimension)

  /** The extra full turn of `plane`: eased over its dimension's breath, or from the start of the
    * fold into the dimension to the end of the breath, and held after. */
  private def extraBreathDegrees(timeline: Choreography, plane: String, phase: Float): Float =
    val dimension = dimensionOfPlane(plane)
    if !isWakePlane(plane) || dimension < firstExtraBreathDimension then 0f
    else
      segmentOf(timeline, Kind.Breath, dimension).fold(0f): breath =>
        val start =
          if dimension >= firstSpreadDimension then
            segmentOf(timeline, Kind.Fold, dimension).fold(breath.start)(_.start)
          else breath.start
        fullTurn * smoothstep((phase - start) / (breath.end - start))

  /** A 3D object turns yz first, then xz; a higher one its planes in list order. */
  val combined: Look.Turns = timeline => phase =>
    PlaneRotation(yzPlane, yzDegrees(timeline)(phase)) ::
      timeline.planeAngles(phase).map: rotation =>
        val plane = rotation.plane.letters
        PlaneRotation(plane, rotation.angle.value + extraBreathDegrees(timeline, plane, phase))
