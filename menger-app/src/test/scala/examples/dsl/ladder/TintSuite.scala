package examples.dsl.ladder

import examples.dsl.ladder.Choreography.Kind
import menger.dsl.Color
import menger.dsl.Material
import org.scalatest.flatspec.AnyFlatSpec
import org.scalatest.matchers.should.Matchers

/** The tint (menger#172): the steel warms towards the hue as the ladder reaches higher and keeps
  * it, so the loop returns to a warm cube. `Deepens` is the schedule the artist decided. */
class TintSuite extends AnyFlatSpec with Matchers:

  private val tops = 4 to 8
  private val tolerance = 1e-5f
  private val samples = 2000

  private def timeline(top: Int): Choreography =
    Choreography(DimensionLadder.cycleSeconds, top, Look.defaultDepths)

  private def segment(top: Int, kind: Kind, dimension: Int): Choreography.Segment =
    timeline(top).segments.find(s => s.kind == kind && s.dimension == dimension).get

  private def deepens(top: Int)(phase: Float): Float = Tint.deepens(timeline(top))(phase)

  "Tint.deepens" should "be seamless: the tint at phase 0 is the one at the end of the cycle" in:
    for top <- tops do
      withClue(s"top $top: "):
        deepens(top)(0f) shouldBe deepens(top)(timeline(top).cycle)
        deepens(top)(0f) shouldBe 1f

  it should "stay between 0 and 1 over the whole cycle, for every top dimension" in:
    for top <- tops; k <- 0 to samples do
      val phase = k * timeline(top).cycle / samples
      withClue(s"top $top, phase $phase: "):
        deepens(top)(phase) should (be >= 0f and be <= 1f)

  it should "have no jump: nearby phases differ by little" in:
    val step = 1e-3f
    val steepest = 1.5f / 2f // a smoothstep over the shortest ramp (the 2 s solidify) is < 1.5 / 2 s
    for top <- tops; k <- 0 to samples do
      val phase = math.min(k * timeline(top).cycle / samples, timeline(top).cycle - step)
      withClue(s"top $top, phase $phase: "):
        math.abs(deepens(top)(phase + step) - deepens(top)(phase)) should be <= steepest * step * 2f

  it should "hold the full tint through the opening cube and the 3D breath's start" in:
    val breath = segment(6, Kind.Breath, 3)
    for phase <- List(0f, segment(6, Kind.Hold, 3).end / 2f, breath.start) do
      deepens(6)(phase) shouldBe 1f +- tolerance

  it should "fade during the 3D breath's inhale and be gone from its middle on" in:
    val breath = segment(6, Kind.Breath, 3)
    val inhale = (0 to 20).map(k => deepens(6)(breath.start + k / 20f * breath.seconds / 2f))
    inhale.zip(inhale.tail).foreach((before, after) => after should be <= before)
    inhale.head shouldBe 1f +- tolerance
    inhale.last shouldBe 0f +- tolerance
    deepens(6)(breath.end) shouldBe 0f +- tolerance
    deepens(6)(segment(6, Kind.Fold, 4).start) shouldBe 0f +- tolerance

  it should "rise by one quarter per dimension reached, each step across the fold into it" in:
    for (dimension, value) <- List(4 -> 0.25f, 5 -> 0.5f, 6 -> 0.75f) do
      withClue(s"dimension $dimension: "):
        deepens(6)(segment(6, Kind.Fold, dimension).start) shouldBe (value - 0.25f) +- tolerance
        deepens(6)(segment(6, Kind.Breath, dimension).start) shouldBe value +- tolerance
        // eased, not linear: half way through the step is half way up
        val fold = segment(6, Kind.Fold, dimension)
        val breath = segment(6, Kind.Breath, dimension)
        val middle = (fold.start + breath.start) / 2f
        deepens(6)(middle) shouldBe (value - 0.125f) +- tolerance

  it should "hold each step until the next dimension's fold" in:
    for dimension <- List(4, 5) do
      val breath = segment(6, Kind.Breath, dimension)
      val held = deepens(6)(breath.start)
      for k <- 0 to 10 do
        deepens(6)(breath.start + k / 10f * (segment(6, Kind.Fold, dimension + 1).start -
          breath.start)) shouldBe held +- tolerance

  it should "reach the full tint at the end of the top's breath and hold it through the descent" in:
    deepens(6)(segment(6, Kind.Breath, 6).end) shouldBe 1f +- tolerance
    for s <- timeline(6).segments.filter(_.kind == Kind.Collapse) do
      deepens(6)(s.start) shouldBe 1f +- tolerance
      deepens(6)(s.end - 1e-3f) shouldBe 1f +- tolerance

  it should "take one step per dimension for every top: (n - 3) / (top - 2) at the breath of n" in:
    for top <- tops; n <- 4 to top do
      withClue(s"top $top, dimension $n: "):
        deepens(top)(segment(top, Kind.Breath, n).start) shouldBe
          (n - 3).toFloat / (top - 2) +- tolerance

  private val steel = Material.metal(Color(0.62f, 0.64f, 0.67f)).copy(roughness = 0.25f)
  private val gold = Color(1.00f, 0.86f, 0.57f)

  "Tint.warm" should "mix the metal's colour to the hue by the strength times the schedule" in:
    val tint = Tint(gold, 0.5f, Tint.deepens)
    val warm = tint.warm(steel, timeline(6), 0f)
    warm.color.r shouldBe (0.62f + (1.00f - 0.62f) * 0.5f) +- tolerance
    warm.color.g shouldBe (0.64f + (0.86f - 0.64f) * 0.5f) +- tolerance
    warm.color.b shouldBe (0.67f + (0.57f - 0.67f) * 0.5f) +- tolerance

  it should "change the colour only: alpha, roughness and the rest stay the metal's" in:
    val warm = Tint(gold, 0.5f, Tint.deepens).warm(steel, timeline(6), 0f)
    warm.copy(color = steel.color) shouldBe steel

  it should "leave the metal alone where the schedule is 0" in:
    val breath = segment(6, Kind.Breath, 3)
    Tint(gold, 0.5f, Tint.deepens).warm(steel, timeline(6), breath.end) shouldBe steel

  it should "leave the metal alone at strength 0" in:
    Tint(gold, 0f, Tint.deepens).warm(steel, timeline(6), 0f) shouldBe steel

  it should "reject a strength outside 0 to 1" in:
    an[IllegalArgumentException] should be thrownBy Tint(gold, 1.1f, Tint.deepens)
    an[IllegalArgumentException] should be thrownBy Tint(gold, -0.1f, Tint.deepens)

  "Tint.tinted" should "colour a glass with the hue and keep its absorption" in:
    val glass = Material.GlassDispersive
    val tinted = Tint(gold, 0.5f, Tint.deepens).tinted(glass)
    tinted.color shouldBe gold.copy(a = glass.color.a)
    tinted.copy(color = glass.color) shouldBe glass

  "Tint.none" should "never tint" in:
    Tint.none.warm(steel, timeline(6), 0f) shouldBe steel
    Tint.none.strength shouldBe 0f
