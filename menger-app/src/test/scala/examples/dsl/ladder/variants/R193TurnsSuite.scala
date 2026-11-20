package examples.dsl.ladder.variants

import examples.dsl.ladder.Choreography
import examples.dsl.ladder.Choreography.Kind
import examples.dsl.ladder.DimensionLadder
import examples.dsl.ladder.Look
import org.scalatest.flatspec.AnyFlatSpec
import org.scalatest.matchers.should.Matchers

class R193TurnsSuite extends AnyFlatSpec with Matchers:

  private val timeline: Choreography =
    Choreography(DimensionLadder.cycleSeconds, DimensionLadder.topDimension, Look.defaultDepths)
  private val schedules: List[(String, Look.Turns)] = List(
    "today" -> R193Schedules.today, "tilt" -> R193Schedules.tilt,
    "twoPlanes" -> R193Schedules.twoPlanes, "precess" -> R193Schedules.precess,
    "extraBreath" -> R193Schedules.extraBreath)
  private val planes3D = List("yz", "xz", "xy")
  private val framesChecked = 600
  private val angleTolerance = 1e-2f

  private def angleOf(turns: Look.Turns, plane: String, t: Float): Float =
    turns(timeline)(t).filter(_.plane.letters == plane).map(_.angle.value).sum

  private def modulo360(angle: Float): Float = ((angle % 360f) + 360f) % 360f

  private def sameAngle(a: Float, b: Float): Unit =
    val difference = modulo360(a - b)
    math.min(difference, 360f - difference) shouldBe 0f +- angleTolerance

  private def sampledTimes: Seq[Float] =
    (0 until framesChecked).map(i => timeline.cycle * i / framesChecked)

  "Every row's 3D planes" should "agree at phase 0 and at the cycle's end, modulo 360" in:
    for (name, turns) <- schedules; plane <- planes3D do
      withClue(s"$name, $plane: "):
        sameAngle(angleOf(turns, plane, 0f), angleOf(turns, plane, timeline.cycle))

  "Every row" should "turn the descent in the planes among the extra axes, and in xz as today" in:
    val descent = timeline.segments.filter(_.kind == Kind.Collapse)
    val from = descent.head.start
    for (name, turns) <- schedules; plane <- List("yz", "xy"); t <- sampledTimes.filter(_ >= from) do
      withClue(s"$name, $plane, t $t: "):
        angleOf(turns, plane, t) shouldBe angleOf(turns, plane, from) +- angleTolerance
    for (name, turns) <- schedules; t <- sampledTimes do
      withClue(s"$name, xz, t $t: "):
        angleOf(turns, "xz", t) shouldBe angleOf(R193Schedules.today, "xz", t) +- angleTolerance

  it should "list its 3D planes in the order a 3D object turns them" in:
    for (name, turns) <- schedules; t <- sampledTimes do
      val among = turns(timeline)(t).map(_.plane.letters).filter(planes3D.contains)
      withClue(s"$name, t $t: ")(among.map(planes3D.indexOf) shouldBe among.map(planes3D.indexOf).sorted)

  "The tilt" should "hold 20 degrees in yz throughout" in:
    for t <- sampledTimes do
      angleOf(R193Schedules.tilt, "yz", t) shouldBe 20f +- angleTolerance

  "The two planes" should "turn yz one full turn over the ascent and hold it in the descent" in:
    val descentStart = timeline.segments.find(_.kind == Kind.Collapse).get.start
    angleOf(R193Schedules.twoPlanes, "yz", 0f) shouldBe 0f +- angleTolerance
    angleOf(R193Schedules.twoPlanes, "yz", descentStart / 2f) shouldBe 180f +- angleTolerance
    angleOf(R193Schedules.twoPlanes, "yz", descentStart) shouldBe 360f +- angleTolerance

  "The precession" should "swing the tilt to 20 degrees and back twice in the ascent" in:
    val descentStart = timeline.segments.find(_.kind == Kind.Collapse).get.start
    angleOf(R193Schedules.precess, "yz", descentStart / 8f) shouldBe 20f +- angleTolerance
    angleOf(R193Schedules.precess, "yz", descentStart * 3f / 8f) shouldBe -20f +- angleTolerance
    angleOf(R193Schedules.precess, "yz", descentStart * 5f / 8f) shouldBe 20f +- angleTolerance
    angleOf(R193Schedules.precess, "yz", descentStart / 2f) shouldBe 0f +- angleTolerance

  "The extra breath" should "turn each wake plane one more turn during the breath of its dimension" in:
    val extra = R193Schedules.extraBreath
    for n <- 4 to timeline.top; partner <- "xyz" do
      val plane = s"$partner${Choreography.axisLetters(n - 1)}"
      val breath = timeline.segments.find(s => s.kind == Kind.Breath && s.dimension == n).get
      val difference = (t: Float) =>
        angleOf(extra, plane, t) - angleOf(R193Schedules.today, plane, t)
      withClue(s"plane $plane: "):
        difference(breath.start) shouldBe 0f +- angleTolerance
        difference(breath.start + breath.seconds / 2f) shouldBe 180f +- angleTolerance
        difference(breath.end) shouldBe 360f +- angleTolerance

  it should "leave every other plane as today's" in:
    val waking = for n <- 4 to timeline.top; partner <- "xyz"
      yield s"$partner${Choreography.axisLetters(n - 1)}"
    val others = timeline.planeAngles(0f).map(_.plane.letters).filterNot(waking.contains)
    for plane <- others; t <- sampledTimes do
      withClue(s"plane $plane, t $t: "):
        angleOf(R193Schedules.extraBreath, plane, t) shouldBe
          angleOf(R193Schedules.today, plane, t) +- angleTolerance

  "The clips" should "centre on the middle of the breaths and start at u = 0.25 of the fold" in:
    val half = R193Row.clipSeconds / 2f
    R193Place.Breath3.start(timeline) shouldBe
      Moment.of(timeline, Kind.Breath, 3, 0.5f) - half +- 1e-3f
    R193Place.Breath5.start(timeline) shouldBe
      Moment.of(timeline, Kind.Breath, 5, 0.5f) - half +- 1e-3f
    R193Place.Fold4.start(timeline) shouldBe Moment.of(timeline, Kind.Fold, 4, 0.25f) +- 1e-3f

  "A row's rest depth" should "be at least the default's, measured over its own turns" in:
    val row = R193Row(R193Schedules.tilt)
    row.look.restDepth.get should be >= examples.dsl.ladder.Stage.restDepth(6) - 1e-4f
    val spec = row.clipScene(R193Place.Fold4)(0f).objects.last.toObjectSpec
    spec.objectType shouldBe "n-cube"
