package examples.dsl.ladder

import examples.dsl.ladder.Choreography.Kind
import org.scalatest.flatspec.AnyFlatSpec
import org.scalatest.matchers.should.Matchers

/** The default look's turn schedule (menger#193, menger#200): continuous in angle and in angular
  * velocity at every hand-over and at the loop's seam, no dead stop, and the descent turns only
  * among the extra axes (and xz, the turntable). */
class LadderTurnsSuite extends AnyFlatSpec with Matchers:

  private val tops = 4 to 8
  private val today: Look.Turns = Look.choreographyTurns
  private val combined: Look.Turns = LadderTurns.combined

  // Angles are Floats of up to some 800 degrees (resolution 6e-5), the timeline's phases are
  // Floats of up to some 250 s.
  private val sampleOffset = 1e-3f
  private val angleTolerance = 0.05f
  // The angular velocity is estimated by one-sided differences over `velocityOffset`. Where it
  // is continuous, the estimates either side of a point still differ by about the acceleration
  // times the offset (the 6D extra turn, 540 degrees with the wake turn over 23 s, gives about
  // 0.06 degrees/s at 0.01 s), so a jump is twice the step at half the offset, less the step at
  // the offset: the part that does not shrink with the offset. A real jump is the velocity itself:
  // the dead stop of the experiment's TwoPlanes row (360 degrees over the ascent, then still) was
  // 2.5 degrees/s. Today's schedule has no jump, so it measures about 0 this way (0.0375 by the
  // plain step at the offset); the tolerance is the noise floor of the estimate: angles of some
  // 800 degrees resolve to 6e-5, over 0.005 s that is 0.012 degrees/s, and the estimate sums four
  // such differences.
  private val velocityOffset = 0.01f
  private val velocityJumpTolerance = 0.1f
  private val restingVelocity = 0.05f
  private val seamVelocityTolerance = 0.05f
  // menger#200: "35.6" degrees/s, the pace of the 6D planes the user accepted.
  private val acceptedPeakSpeed = 35.6f
  private val peakSpeedTolerance = 0.3f
  private val speedOffset = 0.05f
  private val spreadFrom = LadderTurns.firstSpreadDimension
  private val extraBreathFrom = LadderTurns.firstExtraBreathDimension
  private val fullTurn = Choreography.fullTurn
  private val framesChecked = 2000
  private val planes3D = List("yz", "xz", "xy")
  private val interiorMargin = 0.5f

  private def timelineOf(top: Int): Choreography =
    Choreography(DimensionLadder.cycleSeconds, top, Look.defaultDepths)

  private def descentStartOf(timeline: Choreography): Float =
    timeline.segments.find(_.kind == Kind.Collapse).get.start

  private def foldStartOf(timeline: Choreography, dimension: Int): Float =
    timeline.segments.find(s => s.kind == Kind.Fold && s.dimension == dimension).get.start

  private def handOversOf(timeline: Choreography): List[(String, Float)] =
    (4 to timeline.top).toList.map(n => s"the fold into ${n}D" -> foldStartOf(timeline, n)) :+
      ("the descent start" -> descentStartOf(timeline))

  private def angles(turns: Look.Turns, timeline: Choreography)(t: Float): Map[String, Float] =
    turns(timeline)(t).groupMapReduce(_.plane.letters)(_.angle.value)(_ + _)

  private def angleOf(turns: Look.Turns, timeline: Choreography, plane: String, t: Float) =
    angles(turns, timeline)(t).getOrElse(plane, 0f)

  private def velocityOf(turns: Look.Turns, timeline: Choreography, plane: String)(
      from: Float, to: Float): Float =
    (angleOf(turns, timeline, plane, to) - angleOf(turns, timeline, plane, from)) / (to - from)

  private def differenceModulo360(a: Float, b: Float): Float =
    val difference = (((a - b) % 360f) + 360f) % 360f
    math.min(difference, 360f - difference)

  private def planesOf(turns: Look.Turns, timeline: Choreography): Set[String] =
    angles(turns, timeline)(0f).keySet

  /** How much a plane's angular velocity jumps at `t`: the difference of the one-sided
    * estimates either side of it, extrapolated to an offset of 0. */
  private def velocityJump(turns: Look.Turns, timeline: Choreography, plane: String, t: Float) =
    val velocity = velocityOf(turns, timeline, plane)
    def step(offset: Float) = velocity(t, t + offset) - velocity(t - offset, t)
    math.abs(2f * step(velocityOffset / 2f) - step(velocityOffset))

  "Every plane's angle" should "be continuous at every fold and at the descent" in:
    for top <- tops; (name, handOver) <- handOversOf(timelineOf(top)) do
      val timeline = timelineOf(top)
      val (before, after) = (
        angles(combined, timeline)(handOver - sampleOffset),
        angles(combined, timeline)(handOver + sampleOffset))
      before.keySet shouldBe after.keySet
      for plane <- before.keySet do
        withClue(s"top $top, $name, plane $plane: ")(after(plane) shouldBe before(plane) +-
          angleTolerance)

  "The angular velocity" should "not jump at a hand-over, more than today's does" in:
    for top <- tops do
      val timeline = timelineOf(top)
      for (name, handOver) <- handOversOf(timeline); plane <- planesOf(combined, timeline) do
        withClue(s"top $top, $name, plane $plane: "):
          val todays = if planesOf(today, timeline).contains(plane) then
            velocityJump(today, timeline, plane, handOver) else 0f
          velocityJump(combined, timeline, plane, handOver) should
            be <= todays + velocityJumpTolerance

  it should "not jump anywhere in the cycle" in:
    val timeline = timelineOf(DimensionLadder.topDimension)
    val times = (0 to framesChecked).map: i =>
      interiorMargin + (timeline.cycle - 2f * interiorMargin) * i / framesChecked
    for plane <- planesOf(combined, timeline); t <- times do
      withClue(s"plane $plane, t $t: ")(
        velocityJump(combined, timeline, plane, t) should be <= velocityJumpTolerance)

  it should "be the same at the cycle's end as at its start, where the loop closes" in:
    for top <- tops do
      val timeline = timelineOf(top)
      for plane <- planesOf(combined, timeline) do
        val velocity = velocityOf(combined, timeline, plane)
        withClue(s"top $top, plane $plane: ")(
          velocity(0f, velocityOffset) shouldBe velocity(timeline.cycle - velocityOffset,
            timeline.cycle) +- seamVelocityTolerance)

  "yz" should "come to rest, its velocity easing to 0, where its full turn ends" in:
    for top <- tops do
      val timeline = timelineOf(top)
      val turnEnd =
        if top > Choreography.minTop then foldStartOf(timeline, Choreography.minTop + 1)
        else descentStartOf(timeline)
      val velocity = velocityOf(combined, timeline, "yz")
      withClue(s"top $top: "):
        velocity(turnEnd - velocityOffset, turnEnd) shouldBe 0f +- restingVelocity
        velocity(turnEnd, turnEnd + velocityOffset) shouldBe 0f +- restingVelocity
        math.abs(velocity(turnEnd - 2f, turnEnd - 2f + velocityOffset)) should be >
          math.abs(velocity(turnEnd - 0.5f, turnEnd - 0.5f + velocityOffset))
        angleOf(combined, timeline, "yz", turnEnd + 5f) shouldBe
          angleOf(combined, timeline, "yz", turnEnd) +- angleTolerance

  it should "start the loop at rest, as it ends" in:
    val timeline = timelineOf(DimensionLadder.topDimension)
    val velocity = velocityOf(combined, timeline, "yz")
    velocity(0f, velocityOffset) shouldBe 0f +- restingVelocity
    velocity(timeline.cycle - velocityOffset, timeline.cycle) shouldBe 0f +- restingVelocity

  it should "swing once each way between plus and minus 20 degrees, upright at both ends" in:
    val timeline = timelineOf(DimensionLadder.topDimension)
    val foldTo4 = foldStartOf(timeline, 4)
    val swing = (0 to framesChecked).map: i =>
      angleOf(combined, timeline, "yz", foldTo4 * i / framesChecked)
    swing.max shouldBe LadderTurns.swingDegrees +- angleTolerance
    swing.min shouldBe -LadderTurns.swingDegrees +- angleTolerance
    swing.head shouldBe 0f +- angleTolerance
    swing.last shouldBe 0f +- angleTolerance
    angleOf(combined, timeline, "yz", foldTo4 / 3f) shouldBe
      LadderTurns.swingDegrees +- angleTolerance
    angleOf(combined, timeline, "yz", foldTo4 * 2f / 3f) shouldBe
      -LadderTurns.swingDegrees +- angleTolerance
    angleOf(combined, timeline, "yz", foldTo4 / 2f) shouldBe 0f +- angleTolerance

  it should "turn one full turn in 4D from upright, and hold it, upright, in 5D and 6D" in:
    val timeline = timelineOf(DimensionLadder.topDimension)
    val (from, to) = (foldStartOf(timeline, 4), foldStartOf(timeline, 5))
    angleOf(combined, timeline, "yz", from) shouldBe 0f +- angleTolerance
    angleOf(combined, timeline, "yz", to) shouldBe fullTurn +- angleTolerance
    angleOf(combined, timeline, "yz", (from + to) / 2f) shouldBe fullTurn / 2f +- angleTolerance
    for t <- (0 to framesChecked).map(i => to + (timeline.cycle - to) * i / framesChecked) do
      differenceModulo360(angleOf(combined, timeline, "yz", t), 0f) shouldBe 0f +- angleTolerance

  // Where each dimension's extra full turn runs: the 5D breath; from the fold into the dimension
  // to the end of the breath from 6D up (6D decided, menger#200; 7D and 8D proposed by the agent).
  private def extraTurnSpan(timeline: Choreography, dimension: Int): (Float, Float) =
    val breath = timeline.segments.find(s => s.kind == Kind.Breath && s.dimension == dimension).get
    val start = if dimension >= spreadFrom then foldStartOf(timeline, dimension) else breath.start
    (start, breath.end)

  private def extraTurnsOf(top: Int): Unit =
    val timeline = timelineOf(top)
    for n <- Choreography.minTop to top; partner <- "xyz" do
      val plane = s"$partner${Choreography.axisLetters(n - 1)}"
      val (start, end) = extraTurnSpan(timeline, n)
      val extra = (t: Float) =>
        angleOf(combined, timeline, plane, t) - angleOf(today, timeline, plane, t)
      withClue(s"top $top, plane $plane: "):
        val full = if n >= extraBreathFrom then fullTurn else 0f
        extra(start) shouldBe 0f +- angleTolerance
        extra((start + end) / 2f) shouldBe full / 2f +- angleTolerance
        extra(end) shouldBe full +- angleTolerance

  "The extra breath" should "turn the 5D and 6D axes' planes one more turn, not 4D's" in:
    extraTurnsOf(DimensionLadder.topDimension)

  it should "spread the extra turn of 7D and 8D from their folds too (proposed, not decided)" in:
    extraTurnsOf(8)

  it should "turn the 6D planes at 35.6 degrees/s at most, the pace menger#200 accepted" in:
    val timeline = timelineOf(DimensionLadder.topDimension)
    val velocity = velocityOf(combined, timeline, "xu")
    val speeds = (0 until framesChecked).map: i =>
      val t = timeline.cycle * i / framesChecked
      math.abs(velocity(t, t + speedOffset))
    speeds.max shouldBe acceptedPeakSpeed +- peakSpeedTolerance

  it should "leave every plane but yz and the extra breath's as the timeline has it" in:
    val timeline = timelineOf(DimensionLadder.topDimension)
    val extraBreath = for n <- extraBreathFrom to timeline.top; partner <- "xyz"
      yield s"$partner${Choreography.axisLetters(n - 1)}"
    val others = planesOf(today, timeline).filterNot(extraBreath.contains)
    for plane <- others; t <- (0 to framesChecked).map(timeline.cycle * _ / framesChecked) do
      withClue(s"plane $plane, t $t: ")(
        angleOf(combined, timeline, plane, t) shouldBe angleOf(today, timeline, plane, t) +-
          angleTolerance)

  "The descent" should "turn no 3D plane but xz (it has no xy at all), and xz as today" in:
    for top <- tops do
      val timeline = timelineOf(top)
      val from = descentStartOf(timeline)
      val times = (0 to framesChecked).map(i => from + (timeline.cycle - from) * i / framesChecked)
      for t <- times do
        withClue(s"top $top, yz, t $t: ")(
          angleOf(combined, timeline, "yz", t) shouldBe angleOf(combined, timeline, "yz", from) +-
            angleTolerance)
        angles(combined, timeline)(t).keySet should not contain "xy"
      for t <- times do
        withClue(s"top $top, xz, t $t: ")(
          angleOf(combined, timeline, "xz", t) shouldBe angleOf(today, timeline, "xz", t) +-
            angleTolerance)

  it should "keep xz turning, as today, in the whole cycle" in:
    val timeline = timelineOf(DimensionLadder.topDimension)
    for t <- (0 to framesChecked).map(timeline.cycle * _ / framesChecked) do
      angleOf(combined, timeline, "xz", t) shouldBe timeline.turntableDegrees(t) +- angleTolerance

  // The timeline's own planes above 3D end the cycle at a half turn, where the object is the 3D
  // cube again and they show nothing: the loop is seamless in the 3D planes, and in every
  // angle the schedule adds to the timeline's.
  "The loop" should "be seamless: the 3D planes at 0 and at the cycle's end agree mod 360" in:
    for top <- tops; plane <- planes3D do
      val timeline = timelineOf(top)
      withClue(s"top $top, plane $plane: ")(
        differenceModulo360(angleOf(combined, timeline, plane, 0f),
          angleOf(combined, timeline, plane, timeline.cycle)) shouldBe 0f +- angleTolerance)

  it should "add to the timeline's angles whole turns only, over the cycle" in:
    for top <- tops do
      val timeline = timelineOf(top)
      for plane <- planesOf(today, timeline) do
        def added(t: Float) =
          angleOf(combined, timeline, plane, t) - angleOf(today, timeline, plane, t)
        withClue(s"top $top, plane $plane: ")(
          differenceModulo360(added(0f), added(timeline.cycle)) shouldBe 0f +- angleTolerance)

  "The schedule" should "list the 3D planes in the order a 3D object turns them" in:
    val timeline = timelineOf(DimensionLadder.topDimension)
    for t <- (0 to framesChecked).map(timeline.cycle * _ / framesChecked) do
      val among = combined(timeline)(t).map(_.plane.letters).filter(planes3D.contains)
      withClue(s"t $t: ")(among.map(planes3D.indexOf) shouldBe among.map(planes3D.indexOf).sorted)
