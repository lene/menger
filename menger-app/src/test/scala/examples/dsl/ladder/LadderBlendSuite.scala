package examples.dsl.ladder

import examples.dsl.ladder.DimensionLadder.Kind
import menger.engines.scene.LevelMixing
import menger.engines.scene.SceneCost
import menger.spec.ObjectSpec
import org.scalatest.flatspec.AnyFlatSpec
import org.scalatest.matchers.should.Matchers

/** The decided ladder and the blend across the refractive switch (lene/optix-jni#137): the
  * breathing object is one that blends, and no frame of the cycle, the breaths' band of IOR
  * included, is over the render or triangle budget. */
class LadderBlendSuite extends AnyFlatSpec with Matchers:

  private val look = Look.default
  private val cycle = DimensionLadder.cycleSeconds
  private val breathSamples = 100
  private val accumulation = look.render.accumulation

  private val breathObjectTypes = Set("sponge", "tesseract-sponge", "n-sponge")

  private def breathSpecs: Seq[ObjectSpec] =
    for
      segment <- DimensionLadder.segments(cycle) if segment.kind == Kind.Breath
      i       <- 0 to breathSamples
    yield DimensionLadder.objectAt(segment, i.toFloat / breathSamples, cycle).toObjectSpec

  "The decided ladder's breathing object" should "be a sponge, tesseract-sponge or n-sponge with a level" in:
    breathSpecs.foreach: spec =>
      breathObjectTypes should contain(spec.objectType)
      spec.level should not be empty

  it should "be one that blends across the switch whenever its IOR is inside the band" in:
    val inBand = breathSpecs.filter(spec =>
      LevelMixing.blends(menger.engines.scene.MaterialExtractor.extract(spec)))
    inBand should not be empty
    inBand.foreach(spec => LevelMixing.blendsAcrossSwitch(spec) shouldBe true)

  "Every frame of the cycle, sampled every second" should "be within the render and triangle budgets" in:
    (0 until cycle.toInt).foreach: second =>
      val specs = DimensionLadder.sceneAt(second.toFloat, cycle).objects.map(_.toObjectSpec).toList
      val estimate = SceneCost.estimate(specs, accumulation, SceneCost.CausticsLoad.None)
      withClue(s"at $second s: "):
        SceneCost.check(estimate) shouldBe Right(())

  "Every sampled frame of every breath" should "be within the render and triangle budgets" in:
    breathSpecs.foreach: spec =>
      val estimate = SceneCost.estimate(List(spec), accumulation, SceneCost.CausticsLoad.None)
      withClue(s"${spec.objectType} level ${spec.level}: "):
        SceneCost.check(estimate) shouldBe Right(())
