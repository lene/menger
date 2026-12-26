package examples.dsl.ladder

import examples.dsl.ladder.Choreography.Kind
import examples.dsl.ladder.Choreography.Segment
import examples.dsl.ladder.Choreography.minTop
import examples.dsl.ladder.Choreography.smoothstep
import menger.dsl.Color
import menger.dsl.Material

/** The hue the steel warms towards, how far (`strength`, 0 to 1: the share of the way from the
  * steel to the hue at the full tint) and when (`schedule`), so that the cube the loop returns to
  * has earned its warmth (menger#172). */
final case class Tint(hue: Color, strength: Float, schedule: Tint.Schedule):
  require(strength >= 0f && strength <= 1f, s"the tint's strength is 0 to 1, got $strength")

  /** The metal mixed towards the hue as far as the schedule says at `phase`; the colour only. */
  def warm(metal: Material, timeline: Choreography, phase: Float): Material =
    val share = strength * schedule(timeline)(phase)
    if share == 0f then metal
    else
      def towards(from: Float, to: Float): Float = from + (to - from) * share
      metal.copy(color = Color(towards(metal.color.r, hue.r), towards(metal.color.g, hue.g),
        towards(metal.color.b, hue.b), metal.color.a))

  /** The glass coloured by the hue, with the glass's own absorption. */
  def tinted(glass: Material): Material = glass.copy(color = hue.copy(a = glass.color.a))

object Tint:
  /** The share of the full tint, 0 to 1, at a phase of the timeline's cycle (its end included). */
  type Schedule = Choreography => Float => Float

  val never: Schedule = _ => _ => 0f

  val none: Tint = Tint(Color.White, 0f, never)

  private val absent = 0f
  private val full = 1f
  // The tint leaves over the first half of the 3D breath, the inhale.
  private val inhaleShare = 0.5f

  /** Decided by user 2026-11-29: "1. deepens". One eased step per dimension reached on the
    * ascent: the top's breath makes the last of (top - 2) equal steps, each step across the fold
    * into the dimension and its solidify, up to the start of its breath. The tint holds through
    * the descent and the opening cube, and fades during the 3D breath's inhale, so that it is
    * the same at the start and at the end of the cycle. */
  val deepens: Schedule = timeline =>
    val keys = deepensKeyframes(timeline)
    phase =>
      keys.zip(keys.tail).find((from, to) => phase >= from._1 && phase < to._1) match
        case Some((from, to)) =>
          from._2 + (to._2 - from._2) * smoothstep((phase - from._1) / (to._1 - from._1))
        case None => keys.last._2

  private def segmentOf(timeline: Choreography, kind: Kind, dimension: Int): Segment =
    timeline.segments.find(s => s.kind == kind && s.dimension == dimension).get

  // The tint at points of the cycle, eased between neighbours.
  private def deepensKeyframes(timeline: Choreography): List[(Float, Float)] =
    val firstBreath = segmentOf(timeline, Kind.Breath, 3)
    val opening = List(0f -> full, firstBreath.start -> full,
      (firstBreath.start + inhaleShare * firstBreath.seconds) -> absent)
    val dimensions = (minTop to timeline.top).toList
    val steps = dimensions.size + 1
    val ascent = dimensions.flatMap: n =>
      val before = (n - minTop).toFloat / steps
      List(segmentOf(timeline, Kind.Fold, n).start -> before,
        segmentOf(timeline, Kind.Breath, n).start -> (before + 1f / steps))
    val summit = segmentOf(timeline, Kind.Breath, timeline.top)
    opening ++ ascent ++ List(summit.end -> full, timeline.cycle -> full)
