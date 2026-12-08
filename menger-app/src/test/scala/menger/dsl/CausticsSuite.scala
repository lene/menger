package menger.dsl

import org.scalatest.flatspec.AnyFlatSpec
import org.scalatest.matchers.should.Matchers

class CausticsSuite extends AnyFlatSpec with Matchers:

  "Caustics" should "have correct defaults" in:
    val caustics = Caustics()
    caustics.enabled shouldBe true
    caustics.photonsPerIteration shouldBe 100000
    caustics.iterations shouldBe 10
    caustics.initialRadius shouldBe None
    caustics.radiusReduction shouldBe 0.7f
    caustics.intensity shouldBe 1.0f

  it should "map a None radius to the auto-derive sentinel" in:
    Caustics().toCausticsConfig.initialRadius shouldBe menger.common.CausticsConfig.AutoRadius

  it should "be constructible with custom parameters" in:
    val caustics = Caustics(
      enabled = true,
      photonsPerIteration = 200000,
      iterations = 15,
      initialRadius = Some(0.2f),
      radiusReduction = 0.8f
    )
    caustics.photonsPerIteration shouldBe 200000
    caustics.iterations shouldBe 15
    caustics.initialRadius shouldBe Some(0.2f)
    caustics.radiusReduction shouldBe 0.8f

  it should "validate photonsPerIteration range" in:
    an[IllegalArgumentException] should be thrownBy Caustics(photonsPerIteration = 0)
    an[IllegalArgumentException] should be thrownBy Caustics(photonsPerIteration = 10000001)

  it should "validate iterations range" in:
    an[IllegalArgumentException] should be thrownBy Caustics(iterations = 0)
    an[IllegalArgumentException] should be thrownBy Caustics(iterations = 1001)

  it should "validate initialRadius range" in:
    an[IllegalArgumentException] should be thrownBy Caustics(initialRadius = Some(-0.1f))
    an[IllegalArgumentException] should be thrownBy Caustics(initialRadius = Some(10.1f))

  it should "accept a None radius (auto-derive) without throwing" in:
    noException should be thrownBy Caustics(initialRadius = None)

  it should "validate radiusReduction range" in:
    an[IllegalArgumentException] should be thrownBy Caustics(radiusReduction = 0f)
    an[IllegalArgumentException] should be thrownBy Caustics(radiusReduction = 1f)

  it should "accept an intensity inside (0, 100], bounds included" in:
    Caustics(intensity = 5f).intensity shouldBe 5f
    Caustics(intensity = java.lang.Float.MIN_NORMAL).intensity shouldBe java.lang.Float.MIN_NORMAL
    Caustics(intensity = 100f).intensity shouldBe 100f

  it should "reject an intensity outside (0, 100], naming the range" in:
    Seq(0f, -1f, 100.01f, Float.NaN, Float.PositiveInfinity).foreach: bad =>
      val e = the[IllegalArgumentException] thrownBy Caustics(intensity = bad)
      e.getMessage should include ("Caustics.intensity must be in (0, 100]")

  // Reflection: OptiXRenderer.MaxCausticsIntensity is private[optix], not visible from Scala.
  it should "limit the intensity exactly as the renderer does" in:
    val rendererMax = classOf[io.github.lene.optix.OptiXRenderer]
      .getMethod("MaxCausticsIntensity").invoke(null)
    Caustics.MaxIntensity shouldBe rendererMax

  it should "export the intensity bounds to the manifest" in:
    val bounds = FieldConstraints.fields(("Caustics", "intensity"))
    bounds.admits(1d) shouldBe true
    bounds.admits(100d) shouldBe true
    bounds.admits(0d) shouldBe false
    bounds.admits(100.5d) shouldBe false

  "Caustics.Disabled" should "have correct configuration" in:
    val caustics = Caustics.Disabled
    caustics.enabled shouldBe false

  "Caustics.Default" should "have correct configuration" in:
    val caustics = Caustics.Default
    caustics.enabled shouldBe true
    caustics.photonsPerIteration shouldBe 100000

  "Caustics.HighQuality" should "have correct configuration" in:
    val caustics = Caustics.HighQuality
    caustics.enabled shouldBe true
    caustics.photonsPerIteration shouldBe 500000
    caustics.iterations shouldBe 20
    caustics.initialRadius shouldBe Some(1.0f)
    caustics.radiusReduction shouldBe 0.8f

  "Caustics.toCausticsConfig" should "convert to OptiX CausticsConfig correctly" in:
    val dsl = Caustics(
      enabled = true,
      photonsPerIteration = 150000,
      iterations = 12,
      initialRadius = Some(0.15f),
      radiusReduction = 0.75f
    )
    val config = dsl.toCausticsConfig

    config.enabled shouldBe true
    config.photonsPerIteration shouldBe 150000
    config.iterations shouldBe 12
    config.initialRadius shouldBe 0.15f
    config.alpha shouldBe 0.75f

  it should "convert Disabled correctly" in:
    val config = Caustics.Disabled.toCausticsConfig
    config.enabled shouldBe false
