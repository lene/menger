package menger.spec

import menger.common.Color
import org.scalatest.flatspec.AnyFlatSpec
import org.scalatest.matchers.should.Matchers

/** The user-defined vertex colouring of a spec (menger#192): what the function is given, in
  * which units, and where a spec may carry one. */
class ColouringSpecSuite extends AnyFlatSpec with Matchers:

  private val Black = Color(0f, 0f, 0f, 1f)
  private val absolute = IndexedSeq(2f, 4f, 6f, 8f)

  "A coordinates colouring" should "be given the coordinates in units of the size" in:
    val colouring = ColouringSpec.Coordinates(p => Color(p(0) / 4f, p(1) / 4f, p(2) / 4f, p(3) / 4f))
    colouring.colourOf(absolute, IndexedSeq(1f), 2f) shouldBe Color(0.25f, 0.5f, 0.75f, 1f)
    colouring.kind shouldBe "coordinates"

  it should "ignore the eye distances" in:
    val colouring = ColouringSpec.Coordinates(p => Color(p.size / 10f, 0f, 0f, 1f))
    colouring.colourOf(absolute, IndexedSeq(1f, 2f, 3f), 1f) shouldBe Color(0.4f, 0f, 0f, 1f)

  "An eye distances colouring" should "be given the distances in units of the size" in:
    val colouring = ColouringSpec.EyeDistances(d => Color(d(0) / 4f, d(1) / 4f, 0f, 0.5f))
    colouring.colourOf(absolute, IndexedSeq(2f, 6f), 2f) shouldBe Color(0.25f, 0.75f, 0f, 0.5f)
    colouring.kind shouldBe "eyeDistances"

  it should "ignore the coordinates" in:
    val colouring = ColouringSpec.EyeDistances(d => Color(d.size / 10f, 0f, 0f, 1f))
    colouring.colourOf(absolute, IndexedSeq(1f, 2f), 1f) shouldBe Color(0.2f, 0f, 0f, 1f)

  "A colouring" should "leave the values as they are for a size that is not positive and finite" in:
    val colouring = ColouringSpec.Coordinates(p => Color(p(0) / 10f, 0f, 0f, 1f))
    Seq(0f, -2f, Float.NaN, Float.PositiveInfinity).foreach { size =>
      colouring.colourOf(absolute, IndexedSeq(1f), size) shouldBe Color(0.2f, 0f, 0f, 1f)
    }

  "An ObjectSpec" should "take a colouring on every projected nD type" in:
    val colouring = Some(ColouringSpec.Coordinates(_ => Black))
    ObjectType.COLOURABLE_TYPES should contain allOf (
      "tesseract", "tesseract-sponge", "pentachoron", "16-cell", "24-cell", "120-cell",
      "600-cell", "n-cube", "n-sponge"
    )
    ObjectType.COLOURABLE_TYPES.foreach { objectType =>
      ObjectSpec(objectType, colouring = colouring).colouring shouldBe colouring
    }

  it should "refuse a colouring on a type that has no projection, naming the types that do" in:
    val colouring = Some(ColouringSpec.EyeDistances(_ => Black))
    Seq("sphere", "cube", "sponge", "menger4d", "sierpinski4d", "parametric").foreach { objectType =>
      val refusal = the[IllegalArgumentException] thrownBy
        ObjectSpec(objectType, colouring = colouring)
      refusal.getMessage should (include("colouring") and include("tesseract") and
        include("n-sponge") and include(s"'$objectType'"))
    }

  it should "match the object type of a colouring case-insensitively" in:
    ObjectSpec("Tesseract", colouring = Some(ColouringSpec.Coordinates(_ => Black)))
      .colouring should not be empty
