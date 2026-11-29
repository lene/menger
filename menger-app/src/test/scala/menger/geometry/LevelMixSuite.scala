package menger.geometry

import io.github.lene.optix.InstanceId
import org.scalatest.flatspec.AnyFlatSpec
import org.scalatest.matchers.should.Matchers

/** Which renders a frame with level-mixed objects needs, and how they are combined. */
class LevelMixSuite extends AnyFlatSpec with Matchers:

  private def weights(worlds: Vector[(Vector[Boolean], Double)]) = worlds.map(_._2)

  "LevelMix.worlds" should "render one object's lower and upper level, weighted 1 - f and f" in:
    LevelMix.worlds(Vector(0.25f)) shouldBe Vector((Vector(false), 0.75), (Vector(true), 0.25))

  it should "render every combination of two objects' levels, weighted by the product" in:
    val worlds = LevelMix.worlds(Vector(0.25f, 0.75f))
    worlds.map(_._1) should contain theSameElementsAs Seq(
      Vector(false, false), Vector(true, false), Vector(false, true), Vector(true, true)
    )
    worlds.toMap.apply(Vector(true, false)) shouldBe (0.25 * 0.25 +- 1e-9)
    worlds.toMap.apply(Vector(false, true)) shouldBe (0.75 * 0.75 +- 1e-9)
    weights(worlds).sum shouldBe (1.0 +- 1e-9)

  it should "render 2^k combinations up to the exact limit" in:
    LevelMix.worlds(Vector.fill(LevelMix.MaxExactMixes)(0.5f)).size shouldBe
      (1 << LevelMix.MaxExactMixes)

  it should "fall back to k + 1 renders beyond it: all lower, then each object alone upper" in:
    val k = LevelMix.MaxExactMixes + 1
    val worlds = LevelMix.worlds(Vector.fill(k)(0.4f))
    worlds.size shouldBe k + 1
    worlds.head shouldBe ((Vector.fill(k)(false), 1.0 - k * 0.4f.toDouble))
    worlds.tail.map(_._1.count(identity)) shouldBe Vector.fill(k)(1)
    weights(worlds).sum shouldBe (1.0 +- 1e-6)

  "LevelMix.mix" should "weight and round each channel" in:
    val mixed = LevelMix.mix(Seq((Array[Byte](0, 100, -1), 0.75), (Array[Byte](100, 0, -1), 0.25)))
    mixed.map(_ & 0xff).toSeq shouldBe Seq(25, 75, 255)

  it should "clamp to 0..255 where the first-order sum weights a render negatively" in:
    val mixed = LevelMix.mix(Seq((Array[Byte](10, -56), -0.5), (Array[Byte](10, -56), 2.0)))
    mixed.map(_ & 0xff).toSeq shouldBe Seq(15, 255)

  "LevelMix" should "need a fraction strictly between 0 and 1" in:
    val (one, two) = (InstanceId(1), InstanceId(2))
    an[IllegalArgumentException] should be thrownBy LevelMix(Vector(one), Vector(two), 0f)
    an[IllegalArgumentException] should be thrownBy LevelMix(Vector(one), Vector(two), 1f)
    LevelMix(Vector(one), Vector(two), 0.5f).contains(two) shouldBe true

  private val (plainId, lowerId, upperId) = (InstanceId(1), InstanceId(2), InstanceId(3))

  private def blended(share: Float, fraction: Float) =
    LevelMix(Vector(lowerId), Vector(upperId), fraction, Vector(plainId), share)

  "A blended LevelMix" should "weight its plain drawing 1 - share and split the rest by level" in:
    val mix = blended(share = 0.4f, fraction = 0.25f)
    mix.alternatives.map(_._1) shouldBe Vector(Vector(plainId), Vector(lowerId), Vector(upperId))
    mix.alternatives.map(_._2).zip(Vector(0.6, 0.4 * 0.75, 0.4 * 0.25)).foreach: (got, want) =>
      got shouldBe (want +- 1e-6)
    mix.alternatives.map(_._2).sum shouldBe (1.0 +- 1e-6)

  it should "contain the plain drawing's instances too" in:
    blended(0.5f, 0.5f).contains(plainId) shouldBe true

  it should "need a plain drawing exactly when the share is below 1" in:
    an[IllegalArgumentException] should be thrownBy
      LevelMix(Vector(lowerId), Vector(upperId), 0.5f, Vector.empty, 0.5f)
    an[IllegalArgumentException] should be thrownBy
      LevelMix(Vector(lowerId), Vector(upperId), 0.5f, Vector(plainId), 1f)
    an[IllegalArgumentException] should be thrownBy blended(share = 0f, fraction = 0.5f)

  it should "draw one whole level as its refractive side when the level has no fraction" in:
    val mix = LevelMix(Vector.empty, Vector(upperId), 1f, Vector(plainId), 0.3f)
    mix.alternatives.map(_._1) shouldBe Vector(Vector(plainId), Vector(upperId))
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

  "LevelMix.alternativeWorlds" should "render every combination, weighted by the product" in:
    val worlds = LevelMix.alternativeWorlds(Vector(Vector(0.6, 0.3, 0.1), Vector(0.5, 0.5)))
    worlds.size shouldBe 6
    worlds.toMap.apply(Vector(1, 0)) shouldBe (0.15 +- 1e-9)
    worlds.map(_._2).sum shouldBe (1.0 +- 1e-9)

  it should "fall back to one render per extra alternative beyond the exact limit" in:
    val objects = Vector.fill(LevelMix.MaxExactMixes)(Vector(0.5, 0.3, 0.2))
    val worlds = LevelMix.alternativeWorlds(objects)
    worlds.size shouldBe 1 + 2 * LevelMix.MaxExactMixes
    val k = LevelMix.MaxExactMixes
    worlds.head shouldBe ((Vector.fill(k)(0), 1.0 - 0.5 * k))
    worlds.map(_._2).sum shouldBe (1.0 +- 1e-9)

  it should "agree with worlds for two alternatives" in:
    val binary = LevelMix.worlds(Vector(0.25f, 0.75f))
    val general = LevelMix.alternativeWorlds(Vector(Vector(0.75, 0.25), Vector(0.25, 0.75)))
    general.map((choice, w) => (choice.map(_ == 1), w)) shouldBe binary
