package menger.geometry

import io.github.lene.optix.InstanceId
import org.scalatest.flatspec.AnyFlatSpec
import org.scalatest.matchers.should.Matchers

/** Which renders a frame with level-mixed objects needs, and how they are combined. */
class LevelMixSuite extends AnyFlatSpec with Matchers:

  private def weights(worlds: Vector[(Vector[Int], Double)]) = worlds.map(_._2)

  // Two alternatives per object, weights 1 - f and f: the two levels of a refractive sponge.
  private def levels(fractions: Double*) = fractions.toVector.map(f => Vector(1.0 - f, f))

  "LevelMix.alternativeWorlds" should "render both levels, weighted 1 - f and f" in:
    LevelMix.alternativeWorlds(levels(0.25)) shouldBe Vector((Vector(0), 0.75), (Vector(1), 0.25))

  it should "render every combination of two objects' levels, weighted by the product" in:
    val worlds = LevelMix.alternativeWorlds(levels(0.25, 0.75))
    worlds.map(_._1) should contain theSameElementsAs Seq(
      Vector(0, 0), Vector(1, 0), Vector(0, 1), Vector(1, 1)
    )
    worlds.toMap.apply(Vector(1, 0)) shouldBe (0.25 * 0.25 +- 1e-9)
    worlds.toMap.apply(Vector(0, 1)) shouldBe (0.75 * 0.75 +- 1e-9)
    weights(worlds).sum shouldBe (1.0 +- 1e-9)

  it should "render 2^k combinations up to the exact limit" in:
    LevelMix.alternativeWorlds(levels(Seq.fill(LevelMix.MaxExactMixes)(0.5)*)).size shouldBe
      (1 << LevelMix.MaxExactMixes)

  it should "fall back to k + 1 renders beyond it" in:
    val k = LevelMix.MaxExactMixes + 1
    val worlds = LevelMix.alternativeWorlds(levels(Seq.fill(k)(0.4)*))
    worlds.size shouldBe k + 1
    worlds.head shouldBe ((Vector.fill(k)(0), 1.0 - k * 0.4))
    worlds.tail.map(_._1.sum) shouldBe Vector.fill(k)(1)
    weights(worlds).sum shouldBe (1.0 +- 1e-9)

  it should "render every combination of alternatives of any number, weighted by the product" in:
    val worlds = LevelMix.alternativeWorlds(Vector(Vector(0.6, 0.3, 0.1), Vector(0.5, 0.5)))
    worlds.size shouldBe 6
    worlds.toMap.apply(Vector(1, 0)) shouldBe (0.15 +- 1e-9)
    weights(worlds).sum shouldBe (1.0 +- 1e-9)

  it should "count the worlds of a three-alternative and a two-level object" in:
    val threeAndTwo = Vector(Vector(0.5, 0.3, 0.2), Vector(0.5, 0.5))
    LevelMix.alternativeWorlds(threeAndTwo).size shouldBe LevelMix.worldCount(Seq(3, 2)).toInt
    LevelMix.worldCount(Seq(3, 2)) shouldBe 6L
    LevelMix.worldCount(Seq(3, 3)) shouldBe 9L

  it should "fall back with the heaviest alternative of each object as the base" in:
    val objects = Vector(
      Vector(0.1, 0.2, 0.7), Vector(0.5, 0.3, 0.2), Vector(0.6, 0.4), Vector(0.5, 0.5))
    LevelMix.worldCount(objects.map(_.size)) shouldBe (1L + 2 + 2 + 1 + 1)
    val worlds = LevelMix.alternativeWorlds(objects)
    worlds.size shouldBe 7
    worlds.head._1 shouldBe Vector(2, 0, 0, 0)
    worlds.head._2 shouldBe (1.0 - (0.1 + 0.2 + 0.3 + 0.2 + 0.4 + 0.5) +- 1e-9)

  it should "not overflow for any number of objects" in:
    val worlds = LevelMix.alternativeWorlds(Vector.fill(40)(Vector(0.5, 0.5)))
    worlds.size shouldBe 41
    LevelMix.worldCount(Seq.fill(40)(2)) shouldBe 41L
    LevelMix.worldCount(Seq.fill(40)(3)) shouldBe 81L
    LevelMix.worldCount(Seq.fill(64)(2)) shouldBe 65L

  "LevelMix.mix" should "weight and round each channel" in:
    val mixed = LevelMix.mix(Seq((Array[Byte](0, 100, -1), 0.75), (Array[Byte](100, 0, -1), 0.25)))
    mixed.map(_ & 0xff).toSeq shouldBe Seq(25, 75, 255)

  it should "clamp to 0..255 where the first-order sum weights a render negatively" in:
    val mixed = LevelMix.mix(Seq((Array[Byte](10, -56), -0.5), (Array[Byte](10, -56), 2.0)))
    mixed.map(_ & 0xff).toSeq shouldBe Seq(15, 255)

  private val (plainId, lowerId, upperId) = (InstanceId(1), InstanceId(2), InstanceId(3))

  private def blended(share: Float, fraction: Float) =
    LevelMix(Vector(lowerId), Vector(upperId), fraction, Vector(plainId), share)

  private def totalOf(mix: LevelMix) = mix.alternatives.map(_._2).sum

  "LevelMix" should "need a fraction in 0 to 1 and a share above 0 up to 1" in:
    def mix(fraction: Float) = LevelMix(Vector(lowerId), Vector(upperId), fraction)
    an[IllegalArgumentException] should be thrownBy mix(-0.1f)
    an[IllegalArgumentException] should be thrownBy mix(1.1f)
    an[IllegalArgumentException] should be thrownBy blended(share = 0f, fraction = 0.5f)
    an[IllegalArgumentException] should be thrownBy blended(share = 1.1f, fraction = 0.5f)
    LevelMix(Vector(lowerId), Vector(upperId), 0.5f).contains(upperId) shouldBe true

  "A blended LevelMix" should "weight its plain drawing 1 - share and split the rest by level" in:
    val mix = blended(share = 0.4f, fraction = 0.25f)
    mix.alternatives.map(_._1) shouldBe Vector(Vector(plainId), Vector(lowerId), Vector(upperId))
    mix.alternatives.map(_._2).zip(Vector(0.6, 0.4 * 0.75, 0.4 * 0.25)).foreach: (got, want) =>
      got shouldBe (want +- 1e-6)
    totalOf(mix) shouldBe (1.0 +- 1e-9)

  it should "contain the plain drawing's instances too" in:
    blended(0.5f, 0.5f).contains(plainId) shouldBe true

  it should "draw a whole level as its lower alternative" in:
    val mix = LevelMix(Vector(lowerId), Vector.empty, 0f, Vector(plainId), 0.3f)
    mix.alternatives.map(_._1) shouldBe Vector(Vector(plainId), Vector(lowerId))
    mix.alternatives.map(_._2).zip(Vector(0.7, 0.3)).foreach: (got, want) =>
      got shouldBe (want +- 1e-6)

  it should "show one alternative per world, hiding the others" in:
    val mix = blended(0.5f, 0.5f)
    mix.instances shouldBe Vector(plainId, lowerId, upperId)
    (0 until 3).map(mix.visibility) shouldBe Seq(
      Vector(true, false, false), Vector(false, true, false), Vector(false, false, true))

  it should "update its level fraction and keep its share" in:
    val moved = blended(0.4f, 0.25f).withFraction(0.5f)
    moved.fraction shouldBe 0.5f
    moved.share shouldBe 0.4f

  "An alternative of negligible weight" should "not be rendered, and its instances stay hidden" in:
    val mix = blended(share = (LevelMix.NegligibleWeight / 2).toFloat, fraction = 0.5f)
    mix.alternatives.map(_._1) shouldBe Vector(Vector(plainId))
    totalOf(mix) shouldBe (1.0 +- 1e-9)
    mix.instances shouldBe Vector(plainId, lowerId, upperId)
    mix.visibility(0) shouldBe Vector(true, false, false)

  it should "leave the plain side out near the top of the band, and re-scale the rest" in:
    val mix = blended(share = (1 - LevelMix.NegligibleWeight / 2).toFloat, fraction = 0.25f)
    mix.alternatives.map(_._1) shouldBe Vector(Vector(lowerId), Vector(upperId))
    totalOf(mix) shouldBe (1.0 +- 1e-9)
    mix.visibility(1) shouldBe Vector(false, false, true)

  it should "leave a level out near a whole level" in:
    val mix = LevelMix(Vector(lowerId), Vector(upperId), (LevelMix.NegligibleWeight / 2).toFloat)
    mix.alternatives.map(_._1) shouldBe Vector(Vector(lowerId))

  "A LevelMix with an empty group" should "keep its weight as an alternative that shows nothing" in:
    // a mesh clipped to nothing: the old two-level mix drew the other level at its own weight
    val emptyLower = LevelMix(Vector.empty, Vector(upperId), 0.4f)
    emptyLower.alternatives.map(_._1) shouldBe Vector(Vector.empty, Vector(upperId))
    emptyLower.alternatives.map(_._2).zip(Vector(0.6, 0.4)).foreach: (got, want) =>
      got shouldBe (want +- 1e-6)
    emptyLower.visibility(0) shouldBe Vector(false)
    emptyLower.visibility(1) shouldBe Vector(true)
    val emptyUpper = LevelMix(Vector(lowerId), Vector.empty, 0.4f)
    emptyUpper.alternatives.map(_._1) shouldBe Vector(Vector(lowerId), Vector.empty)
    emptyUpper.visibility(0) shouldBe Vector(true)
    emptyUpper.visibility(1) shouldBe Vector(false)

  it should "not throw when blended either" in:
    val noPlain = LevelMix(Vector(lowerId), Vector(upperId), 0.5f, Vector.empty, 0.5f)
    noPlain.alternatives.map(_._1) shouldBe Vector(Vector.empty, Vector(lowerId), Vector(upperId))
