package menger.dsl

import menger.spec.ColouringSpec
import org.scalatest.flatspec.AnyFlatSpec
import org.scalatest.matchers.should.Matchers

/** The DSL's two colouring constructors and the objects that take one (menger#192). */
class ColouringSuite extends AnyFlatSpec with Matchers:

  private val Half = Color(0.5f, 0.5f, 0.5f, 0.5f)

  private val values = menger.spec.VertexValues(
    objectCoordinates = IndexedSeq(0.5f, 0.25f, 1f, 9f),
    viewCoordinates = IndexedSeq(0.1f, 0.2f, 0.3f, 0.4f, 0.5f),
    eyeDistances = IndexedSeq(0.75f, 0.5f)
  )

  "Colouring.objectCoordinates" should "become an object coordinates colouring of the spec's colour" in:
    val spec = Colouring.objectCoordinates(p => Color(p(0), p(1), p(2), 0.25f)).toSpec
    spec.kind shouldBe "objectCoordinates"
    spec.colourOf(values, 1f) shouldBe menger.common.Color(0.5f, 0.25f, 1f, 0.25f)

  "Colouring.viewCoordinates" should "become a view coordinates colouring, with the view's dimension" in:
    val spec = Colouring.viewCoordinates(p => Color(p(0), p(4), 0f, 1f)).toSpec
    spec.kind shouldBe "viewCoordinates"
    spec.colourOf(values, 1f) shouldBe menger.common.Color(0.1f, 0.5f, 0f, 1f)

  "Colouring.eyeDistances" should "become an eye distances colouring, d(0) the first stage" in:
    val spec = Colouring.eyeDistances(d => Color(d(0), d(1), 0f, 1f)).toSpec
    spec.kind shouldBe "eyeDistances"
    spec.colourOf(values, 1f) shouldBe menger.common.Color(0.75f, 0.5f, 0f, 1f)

  "A colouring" should "give the colour the user's alpha, 0 transparent and 1 opaque" in:
    val transparent = Colouring.objectCoordinates(_ => Color(1f, 1f, 1f, 0f)).toSpec
    transparent.colourOf(values, 1f).a shouldBe 0f

  it should "be refused by Color for a component outside [0, 1], when the vertex is coloured" in:
    val spec = Colouring.viewCoordinates(p => Color(p(0) * 20f, 0f, 0f, 1f)).toSpec
    an[IllegalArgumentException] should be thrownBy spec.colourOf(values, 1f)

  it should "make one spec however often it is asked, so that a frame can compare it" in:
    val colouring = Colouring.eyeDistances(_ => Half)
    colouring.toSpec should be theSameInstanceAs colouring.toSpec
    Tesseract(colouring = Some(colouring)).toObjectSpec shouldBe
      Tesseract(colouring = Some(colouring)).toObjectSpec

  it should "make a different spec for a colouring made again, even from the same function" in:
    val f = (_: IndexedSeq[Float]) => Half
    Colouring.eyeDistances(f).toSpec should not be Colouring.eyeDistances(f).toSpec

  "Every object that is projected from nD" should "pass its colouring into its spec" in:
    val colouring = Colouring.eyeDistances(_ => Half)
    val objects: Seq[SceneObject] = Seq(
      Tesseract(colouring = Some(colouring)),
      Pentachoron(colouring = Some(colouring)),
      Hexadecachoron(colouring = Some(colouring)),
      Icositetrachoron(colouring = Some(colouring)),
      Hexacosichoron(colouring = Some(colouring)),
      Hecatonicosachoron(colouring = Some(colouring)),
      TesseractSponge(level = 1f, colouring = Some(colouring)),
      Hypercube(5, colouring = Some(colouring)),
      HypercubeSponge(5, 1f, colouring = Some(colouring))
    )
    objects.foreach { obj =>
      withClue(obj.getClass.getSimpleName) {
        obj.toObjectSpec.colouring.map(_.kind) shouldBe Some(ColouringSpec.EyeDistancesKind)
      }
    }

  it should "have no colouring by default" in:
    Seq(Tesseract(), Hypercube(5), HypercubeSponge(5, 1f), TesseractSponge(level = 1f))
      .foreach(_.toObjectSpec.colouring shouldBe None)

  "An object without a projection" should "have no colouring parameter" in:
    assertDoesNotCompile("Sphere(colouring = None)")
    assertDoesNotCompile("Cube(colouring = None)")
    assertDoesNotCompile("Menger4D(level = 1f, colouring = None)")
