package menger.spec

import org.scalatest.flatspec.AnyFlatSpec
import org.scalatest.matchers.should.Matchers

/** The 4D view as it is drawn (menger#66, F72b): eye and screen are in units of `size`, so every
  * consumer reads this, not the raw `projection4D`. */
class ObjectSpecEffectiveProjectionSuite extends AnyFlatSpec with Matchers:

  "ObjectSpec.effectiveProjection4D" should "be the default view for a spec of size 1 without one" in:
    ObjectSpec("tesseract").effectiveProjection4D shouldBe Projection4DSpec.default

  it should "scale the default eye and screen by the size" in:
    val view = ObjectSpec("tesseract", size = 2f).effectiveProjection4D
    (view.eyeW, view.screenW) shouldBe (6f, 3f)
    view.rotXW shouldBe Projection4DSpec.DefaultRotXW

  it should "scale a given view and keep its rotations" in:
    val written = Projection4DSpec(
      eyeW = 5f, screenW = 2f, rotXW = Degrees(30f), rotYW = Degrees(0f), rotZW = Degrees(7f)
    )
    ObjectSpec("pentachoron", size = 0.5f, projection = Some(written)).effectiveProjection4D shouldBe
      written.scaledBy(0.5f)

  it should "leave the raw projection4D as written" in:
    val spec = ObjectSpec("tesseract", size = 2f, projection = Some(Projection4DSpec(eyeW = 4f)))
    spec.projection4D shouldBe Some(Projection4DSpec(eyeW = 4f))

  it should "leave the view as written for a size that is not positive" in:
    ObjectSpec("tesseract", size = 0f).effectiveProjection4D shouldBe Projection4DSpec.default
    ObjectSpec("tesseract", size = -1f).effectiveProjection4D shouldBe Projection4DSpec.default

  it should "not scale the view of a ProjectionSpec object, which has no 4D shorthand" in:
    val spec = ObjectSpec("tesseract", size = 2f, projection = Some(ProjectionSpec(5)))
    spec.projection4D shouldBe None
    spec.isLegacyView shouldBe false
