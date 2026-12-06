package menger.spec

import org.scalatest.flatspec.AnyFlatSpec
import org.scalatest.matchers.should.Matchers

class ObjectTypeSpec extends AnyFlatSpec with Matchers:

  // === Basic Type Validation Tests ===

  "ObjectType.isValid" should "accept all standard types" in:
    ObjectType.isValid("sphere") shouldBe true
    ObjectType.isValid("cube") shouldBe true
    ObjectType.isValid("sponge") shouldBe true
    ObjectType.isValid("sponge-recursive-ias") shouldBe true
    ObjectType.isValid("cube-sponge") shouldBe false
    ObjectType.isValid("tesseract") shouldBe true
    ObjectType.isValid("tesseract-sponge") shouldBe true
    ObjectType.isValid("n-sponge") shouldBe true
    ObjectType.isValid("menger4d") shouldBe true

  it should "be case-insensitive" in:
    ObjectType.isValid("SPHERE") shouldBe true
    ObjectType.isValid("Tesseract") shouldBe true
    ObjectType.isValid("TESSERACT-SPONGE") shouldBe true
    ObjectType.isValid("Sponge") shouldBe true

  it should "reject invalid types" in:
    ObjectType.isValid("unknown") shouldBe false
    ObjectType.isValid("box") shouldBe false
    ObjectType.isValid("") shouldBe false
    ObjectType.isValid("tesseract-cube") shouldBe false

  it should "reject the removed and renamed sponge types (RemovedTypesSuite)" in:
    Seq(
      "sponge-surface", "sponge-2", "tesseract-sponge-surface", "tesseract-sponge-2",
      "n-sponge-surface", "sponge-volume", "tesseract-sponge-volume", "n-sponge-volume"
    ).foreach { removed =>
      withClue(s"$removed: ") { ObjectType.isValid(removed) shouldBe false }
    }

  // === Sponge Classification Tests ===

  "ObjectType.isSponge" should "identify 3D sponge types" in:
    ObjectType.isSponge("sponge") shouldBe true
    ObjectType.isSponge("sponge-recursive-ias") shouldBe true

  it should "be case-insensitive" in:
    ObjectType.isSponge("SPONGE") shouldBe true
    ObjectType.isSponge("Sponge-Recursive-IAS") shouldBe true

  it should "not classify non-sponge types as sponges" in:
    ObjectType.isSponge("sphere") shouldBe false
    ObjectType.isSponge("cube") shouldBe false
    ObjectType.isSponge("tesseract") shouldBe false
    ObjectType.isSponge("tesseract-sponge") shouldBe false

  // === Hypercube Classification Tests ===

  "ObjectType.isProjected4D" should "identify 4D hypercube types" in:
    ObjectType.isProjected4D("tesseract") shouldBe true
    ObjectType.isProjected4D("tesseract-sponge") shouldBe true

  it should "be case-insensitive" in:
    ObjectType.isProjected4D("TESSERACT") shouldBe true
    ObjectType.isProjected4D("Tesseract-Sponge") shouldBe true
    ObjectType.isProjected4D("TESSERACT-SPONGE") shouldBe true

  it should "not classify 3D types as hypercubes" in:
    ObjectType.isProjected4D("sphere") shouldBe false
    ObjectType.isProjected4D("cube") shouldBe false
    ObjectType.isProjected4D("sponge") shouldBe false
    ObjectType.isProjected4D("sponge-recursive-ias") shouldBe false

  // === 4D Sponge Classification Tests ===

  "ObjectType.is4DSponge" should "identify 4D sponge types" in:
    ObjectType.is4DSponge("tesseract-sponge") shouldBe true

  it should "be case-insensitive" in:
    ObjectType.is4DSponge("TESSERACT-SPONGE") shouldBe true
    ObjectType.is4DSponge("Tesseract-Sponge") shouldBe true

  it should "not classify non-4D-sponge types" in:
    ObjectType.is4DSponge("tesseract") shouldBe false
    ObjectType.is4DSponge("sponge") shouldBe false
    ObjectType.is4DSponge("sponge-recursive-ias") shouldBe false
    ObjectType.is4DSponge("sphere") shouldBe false
    ObjectType.is4DSponge("cube") shouldBe false

  // === Sponge or Cube Classification Tests ===

  "ObjectType.isSpongeOrCube" should "identify sponges and cubes" in:
    ObjectType.isSpongeOrCube("cube") shouldBe true
    ObjectType.isSpongeOrCube("sponge") shouldBe true
    ObjectType.isSpongeOrCube("sponge-recursive-ias") shouldBe true

  it should "not classify other types" in:
    ObjectType.isSpongeOrCube("sphere") shouldBe false
    ObjectType.isSpongeOrCube("tesseract") shouldBe false
    ObjectType.isSpongeOrCube("tesseract-sponge") shouldBe false

  // === Valid Types String Tests ===

  "ObjectType.validTypesString" should "contain all valid types" in:
    // whole tokens: include("sponge") is satisfied by "tesseract-sponge"
    val listed = ObjectType.validTypesString.split(", ").toSet
    listed should contain allOf ("sphere", "cube", "sponge", "sponge-recursive-ias", "tesseract",
      "parametric", "tesseract-sponge")
    listed should not contain "cube-sponge"
    listed should not contain "tesseract-sponge-surface"
    listed should not contain "sponge-volume"

  // === Mutual Exclusivity Tests ===

  "Type classification" should "have mutually exclusive sponge and hypercube categories" in:
    // 3D sponges are not hypercubes
    ObjectType.isSponge("sponge") shouldBe true
    ObjectType.isProjected4D("sponge") shouldBe false

    // 4D sponges are hypercubes but not 3D sponges
    ObjectType.is4DSponge("tesseract-sponge") shouldBe true
    ObjectType.isProjected4D("tesseract-sponge") shouldBe true
    ObjectType.isSponge("tesseract-sponge") shouldBe false

    // Regular tesseract is hypercube but not a sponge
    ObjectType.isProjected4D("tesseract") shouldBe true
    ObjectType.isSponge("tesseract") shouldBe false
    ObjectType.is4DSponge("tesseract") shouldBe false

  it should "classify 4D sponges as both is4DSponge and isProjected4D" in:
    ObjectType.is4DSponge("tesseract-sponge") shouldBe true
    ObjectType.isProjected4D("tesseract-sponge") shouldBe true

  // === Constants Access Tests ===

  "ObjectType.VALID_TYPES" should "contain all expected types" in:
    ObjectType.VALID_TYPES should contain("sphere")
    ObjectType.VALID_TYPES should contain("cube")
    ObjectType.VALID_TYPES should contain("sponge")
    ObjectType.VALID_TYPES should not contain "cube-sponge"
    ObjectType.VALID_TYPES should contain("tesseract")
    ObjectType.VALID_TYPES should contain("parametric")
    ObjectType.VALID_TYPES should contain("tesseract-sponge")
    ObjectType.VALID_TYPES should contain("sponge-recursive-ias")
    ObjectType.VALID_TYPES should contain("tetrahedron")
    ObjectType.VALID_TYPES should contain("octahedron")
    ObjectType.VALID_TYPES should contain("dodecahedron")
    ObjectType.VALID_TYPES should contain("icosahedron")
    ObjectType.VALID_TYPES should contain("cone")
    ObjectType.VALID_TYPES should contain("cylinder")
    ObjectType.VALID_TYPES should contain("plane")
    ObjectType.VALID_TYPES should contain("pentachoron")
    ObjectType.VALID_TYPES should contain("16-cell")
    ObjectType.VALID_TYPES should contain("24-cell")
    ObjectType.VALID_TYPES should contain("120-cell")
    ObjectType.VALID_TYPES should contain("600-cell")
    ObjectType.VALID_TYPES should contain("menger4d")
    ObjectType.VALID_TYPES should contain("sierpinski4d")
    ObjectType.VALID_TYPES should contain("hexadecachoron4d")
    ObjectType.VALID_TYPES should contain("curve")
    ObjectType.VALID_TYPES should contain("lsystem")
    ObjectType.VALID_TYPES should contain("n-sponge")
    ObjectType.VALID_TYPES.size shouldBe 26

  // menger#156: a cylinder mixes with meshes like the other analytic primitives, and only it
  // is shaded opaque whatever its material.
  "ObjectType" should "classify a cylinder as an opaque-only analytical primitive" in:
    ObjectType.isAnalyticalPrimitive("cylinder") shouldBe true
    ObjectType.isTriangleMesh("cylinder") shouldBe false
    ObjectType.OPAQUE_ONLY_TYPES shouldBe Set("cylinder")
    ObjectType.isOpaqueOnly("Cylinder") shouldBe true
    ObjectType.isOpaqueOnly("cone") shouldBe false

  "ObjectType.SPONGE_TYPES" should "contain only 3D sponge types" in:
    ObjectType.SPONGE_TYPES should contain("sponge")
    ObjectType.SPONGE_TYPES should contain("sponge-recursive-ias")
    ObjectType.SPONGE_TYPES.size shouldBe 2

  "ObjectType.PROJECTED_4D_TYPES" should "contain all 4D types" in:
    ObjectType.PROJECTED_4D_TYPES should contain("tesseract")
    ObjectType.PROJECTED_4D_TYPES should contain("pentachoron")
    ObjectType.PROJECTED_4D_TYPES should contain("16-cell")
    ObjectType.PROJECTED_4D_TYPES should contain("24-cell")
    ObjectType.PROJECTED_4D_TYPES should contain("120-cell")
    ObjectType.PROJECTED_4D_TYPES should contain("600-cell")
    ObjectType.PROJECTED_4D_TYPES should contain("tesseract-sponge")
    ObjectType.PROJECTED_4D_TYPES.size shouldBe 7

  // === Normalisation Tests ===

  "ObjectType.normalize" should "leave canonical names unchanged" in:
    ObjectType.normalize("sponge") shouldBe "sponge"
    ObjectType.normalize("tesseract-sponge") shouldBe "tesseract-sponge"
    ObjectType.normalize("n-sponge") shouldBe "n-sponge"
    ObjectType.normalize("sphere") shouldBe "sphere"

  it should "be case-insensitive" in:
    ObjectType.normalize("SPONGE") shouldBe "sponge"
    ObjectType.normalize("Tesseract-Sponge") shouldBe "tesseract-sponge"

  it should "not map the renamed -volume names to the new ones" in:
    ObjectType.normalize("sponge-volume") shouldBe "sponge-volume"
    ObjectType.isValid("sponge-volume") shouldBe false
    ObjectType.isValid("tesseract-sponge-volume") shouldBe false
    ObjectType.isValid("n-sponge-volume") shouldBe false

  // === Menger4D Type Tests ===

  "ObjectType.isMenger4D" should "identify menger4d" in:
    ObjectType.isMenger4D("menger4d") shouldBe true
    ObjectType.isMenger4D("MENGER4D") shouldBe true

  it should "not classify other types as menger4d" in:
    ObjectType.isMenger4D("sphere") shouldBe false
    ObjectType.isMenger4D("tesseract-sponge") shouldBe false
    ObjectType.isMenger4D("sponge-recursive-ias") shouldBe false

  "ObjectType.is4DSponge" should "include menger4d" in:
    ObjectType.is4DSponge("menger4d") shouldBe true

  // === Sierpinski4D Type Tests ===

  "ObjectType.isSierpinski4D" should "identify sierpinski4d" in:
    ObjectType.isSierpinski4D("sierpinski4d") shouldBe true
    ObjectType.isSierpinski4D("SIERPINSKI4D") shouldBe true

  it should "not classify other types as sierpinski4d" in:
    ObjectType.isSierpinski4D("sphere") shouldBe false
    ObjectType.isSierpinski4D("menger4d") shouldBe false
    ObjectType.isSierpinski4D("tesseract-sponge") shouldBe false

  "ObjectType.is4DSponge" should "include sierpinski4d" in:
    ObjectType.is4DSponge("sierpinski4d") shouldBe true

  "ObjectType.isValid" should "accept sierpinski4d" in:
    ObjectType.isValid("sierpinski4d") shouldBe true
    ObjectType.isValid("SIERPINSKI4D") shouldBe true
