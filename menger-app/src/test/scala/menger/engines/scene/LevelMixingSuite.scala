package menger.engines.scene

import io.github.lene.optix.InstanceId
import menger.common.Color
import menger.common.Material
import menger.geometry.LevelMix
import menger.spec.ObjectSpec
import org.scalatest.flatspec.AnyFlatSpec
import org.scalatest.matchers.should.Matchers

/** Which objects are drawn as alternatives that the renderer mixes, and the two sides of a
  * material that crosses the refractive switch (lene/optix-jni#137). */
class LevelMixingSuite extends AnyFlatSpec with Matchers:

  private def withIor(ior: Float) = Material(Color(0.8f, 0.8f, 0.9f, 0.5f), ior = ior)

  private def specOf(objectType: String, level: Float, material: Material) =
    ObjectSpec(objectType = objectType, level = Some(level), material = Some(material))

  private def sponge(level: Float, material: Material) = specOf("sponge", level, material)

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

  it should "not hold where one side weighs less than the negligible weight" in:
    LevelMixing.blends(withIor(LevelMixing.BlendFromIor + 1e-4f)) shouldBe false
    LevelMixing.blends(withIor(LevelMixing.BlendToIor - 1e-4f)) shouldBe false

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
    LevelMixing.alternativeCount(sponge(2.5f, withIor(below))) shouldBe 0
    LevelMixing.alternativeCount(sponge(2f, withIor(below))) shouldBe 0
    val withoutLevel = ObjectSpec(objectType = "sponge", material = Some(withIor(inside)))
    LevelMixing.alternativeCount(withoutLevel) shouldBe 0

  it should "draw a refractive fractional object as its two levels, as before" in:
    LevelMixing.alternativeCount(sponge(2.5f, Material.Glass)) shouldBe 2
    LevelMixing.alternativeCount(sponge(2f, Material.Glass)) shouldBe 0

  it should "draw a fractional object in the band as plain, lower and upper" in:
    LevelMixing.alternativeCount(sponge(2.5f, withIor(inside))) shouldBe 3

  it should "draw a whole-level object in the band as plain and refractive" in:
    LevelMixing.alternativeCount(sponge(2f, withIor(inside))) shouldBe 2

  it should "take the object type into account: only some sponges blend" in:
    val material = withIor(1.07f)
    LevelMixing.alternativeCount(specOf("tesseract-sponge", 1.5f, material)) shouldBe 3
    LevelMixing.alternativeCount(specOf("n-sponge", 1.5f, material)) shouldBe 3
    LevelMixing.alternativeCount(specOf("sponge-recursive-ias", 2.5f, material)) shouldBe 2
    LevelMixing.alternativeCount(specOf("sierpinski4d", 1.5f, material)) shouldBe 2
    LevelMixing.alternativeCount(specOf("sponge-recursive-ias", 2f, material)) shouldBe 0

  it should "count one render fewer for each side that weighs nothing" in:
    LevelMixing.alternativeCount(sponge(2.5f, withIor(LevelMixing.BlendFromIor + 1e-4f))) shouldBe 0
    LevelMixing.alternativeCount(sponge(2.5f, withIor(LevelMixing.BlendToIor - 1e-4f))) shouldBe 2

  "LevelMixing.mixOf" should "put each side's instances into its group, and none into an unmixed one" in:
    val (plain, lower, upper) = (Seq(InstanceId(1)), Seq(InstanceId(2)), Seq(InstanceId(3)))
    val mix = LevelMixing.mixOf(sponge(2.25f, withIor(inside)), plain, lower, upper)
    mix.map(_.plain) shouldBe Some(plain.toVector)
    mix.map(_.lower) shouldBe Some(lower.toVector)
    mix.map(_.upper) shouldBe Some(upper.toVector)
    mix.map(_.fraction) shouldBe Some(0.25f)
    mix.get.share shouldBe 0.5f +- 1e-4f
    LevelMixing.mixOf(sponge(2.25f, withIor(below)), Nil, lower, upper) shouldBe None

  it should "weigh a refractive object's two levels, with no plain side" in:
    val (lower, upper) = (Seq(InstanceId(2)), Seq(InstanceId(3)))
    val mix = LevelMixing.mixOf(sponge(2.25f, Material.Glass), Nil, lower, upper)
    mix.map(_.share) shouldBe Some(1f)
    mix.map(_.alternatives.map(_._2).size) shouldBe Some(2)

  it should "draw a whole level in the band as its lower alternative" in:
    val (plain, lower) = (Seq(InstanceId(1)), Seq(InstanceId(2)))
    val mix = LevelMixing.mixOf(sponge(2f, withIor(inside)), plain, lower, Nil)
    mix.map(_.fraction) shouldBe Some(0f)
    mix.map(_.alternatives.map(_._1)) shouldBe
      Some(Vector(Vector(InstanceId(1)), Vector(InstanceId(2))))

  it should "count the same alternatives as `alternativeCount`" in:
    val specs = List(1.0f, below, 1.03f, inside, 1.07f, 1.0999f, above, 1.5f).flatMap(ior =>
      List(2f, 2.25f).map(level => sponge(level, withIor(ior))))
    specs.foreach: spec =>
      LevelMixing.alternativeCount(spec) shouldBe
        LevelMixing.mixOf(spec, Seq(InstanceId(1)), Seq(InstanceId(2)), Seq(InstanceId(3)))
          .fold(0)(_.alternatives.size)

  "The worlds of a scene" should "not step where an object enters the band" in:
    // three two-level objects are 8 worlds; a fourth entering the band at a negligible share is
    // not an alternative yet, so the frame stays exact instead of falling to first order
    val glass = sponge(1.5f, Material.Glass)
    val entering = sponge(1.5f, withIor(LevelMixing.BlendFromIor + 1e-4f))
    val counts = List(glass, glass, glass, entering).map(LevelMixing.alternativeCount).filter(_ > 0)
    LevelMix.worldCount(counts) shouldBe 8L
