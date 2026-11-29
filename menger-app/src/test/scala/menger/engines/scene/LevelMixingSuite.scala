package menger.engines.scene

import menger.common.Color
import menger.common.Material
import org.scalatest.flatspec.AnyFlatSpec
import org.scalatest.matchers.should.Matchers

/** Which objects are drawn as alternatives that the renderer mixes, and the two sides of a
  * material that crosses the refractive switch (lene/optix-jni#137). */
class LevelMixingSuite extends AnyFlatSpec with Matchers:

  private def withIor(ior: Float) = Material(Color(0.8f, 0.8f, 0.9f, 0.5f), ior = ior)

  private val below = LevelMixing.BlendFromIor - 0.01f
  private val above = LevelMixing.BlendToIor + 0.01f
  private val inside = (LevelMixing.BlendFromIor + LevelMixing.BlendToIor) / 2f

  "The blend band" should "contain the refractive switch" in:
    LevelMixing.BlendFromIor should be < LevelMixing.RefractiveIor
    LevelMixing.BlendToIor should be > LevelMixing.RefractiveIor

  "LevelMixing.refractiveShare" should "be 0 below the band and 1 above it" in:
    LevelMixing.refractiveShare(withIor(1f)) shouldBe 0f
    LevelMixing.refractiveShare(withIor(below)) shouldBe 0f
    LevelMixing.refractiveShare(withIor(above)) shouldBe 1f
    LevelMixing.refractiveShare(Material.Glass) shouldBe 1f

  it should "rise smoothly through the band, to one half in its middle" in:
    val shares = (0 to 20).map(i =>
      LevelMixing.BlendFromIor + (LevelMixing.BlendToIor - LevelMixing.BlendFromIor) * i / 20f)
      .map(ior => LevelMixing.refractiveShare(withIor(ior)))
    shares.sliding(2).foreach(pair => pair(1) should be >= pair(0))
    LevelMixing.refractiveShare(withIor(inside)) shouldBe 0.5f +- 1e-4f
    shares.head shouldBe 0f
    shares.last shouldBe 1f +- 1e-6f

  "LevelMixing.blends" should "hold for a material inside the band only" in:
    LevelMixing.blends(withIor(inside)) shouldBe true
    LevelMixing.blends(withIor(below)) shouldBe false
    LevelMixing.blends(withIor(above)) shouldBe false

  "The two sides of a material" should "differ in whether they refract, and in nothing else" in:
    val material = withIor(1.07f)
    val plain = LevelMixing.plainSide(material)
    val refractive = LevelMixing.refractiveSide(material)
    LevelMixing.isRefractive(plain) shouldBe false
    LevelMixing.isRefractive(refractive) shouldBe true
    plain.copy(ior = material.ior) shouldBe material
    refractive.copy(ior = material.ior) shouldBe material

  they should "keep the IOR of the side the material is on" in:
    LevelMixing.plainSide(withIor(1.03f)).ior shouldBe 1.03f
    LevelMixing.refractiveSide(withIor(1.08f)).ior shouldBe 1.08f

  "LevelMixing.alternativeCount" should "not mix an object outside the band, or without a level" in:
    LevelMixing.alternativeCount(Some(2.5f), withIor(below)) shouldBe 0
    LevelMixing.alternativeCount(Some(2f), withIor(below)) shouldBe 0
    LevelMixing.alternativeCount(None, withIor(inside)) shouldBe 0

  it should "draw a refractive fractional object as its two levels, as before" in:
    LevelMixing.alternativeCount(Some(2.5f), Material.Glass) shouldBe 2
    LevelMixing.alternativeCount(Some(2f), Material.Glass) shouldBe 0

  it should "draw a fractional object in the band as plain, lower and upper" in:
    LevelMixing.alternativeCount(Some(2.5f), withIor(inside)) shouldBe 3

  it should "draw a whole-level object in the band as plain and refractive" in:
    LevelMixing.alternativeCount(Some(2f), withIor(inside)) shouldBe 2
