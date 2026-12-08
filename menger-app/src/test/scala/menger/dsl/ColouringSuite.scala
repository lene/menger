package menger.dsl

import menger.spec.ColouringSpec
import org.scalatest.flatspec.AnyFlatSpec
import org.scalatest.matchers.should.Matchers

/** The DSL's two colouring constructors and the objects that take one (menger#192). */
class ColouringSuite extends AnyFlatSpec with Matchers:

  private val Half = Color(0.5f, 0.5f, 0.5f, 0.5f)

  "Colouring.coordinates" should "become a coordinates colouring of the spec's colour" in:
    val spec = Colouring.coordinates(p => Color(p(0), p(1), p(2), 0.25f)).toSpec
    spec.kind shouldBe "coordinates"
    spec.colourOf(IndexedSeq(0.5f, 0.25f, 1f, 9f), IndexedSeq(7f), 1f) shouldBe
      menger.common.Color(0.5f, 0.25f, 1f, 0.25f)

  "Colouring.eyeDistances" should "become an eye distances colouring, d(0) the first stage" in:
    val spec = Colouring.eyeDistances(d => Color(d(0), d(1), 0f, 1f)).toSpec
    spec.kind shouldBe "eyeDistances"
    spec.colourOf(IndexedSeq(9f), IndexedSeq(0.75f, 0.5f), 1f) shouldBe
      menger.common.Color(0.75f, 0.5f, 0f, 1f)

  "A colouring" should "give the colour the user's alpha, 0 transparent and 1 opaque" in:
    val transparent = Colouring.coordinates(_ => Color(1f, 1f, 1f, 0f)).toSpec
    transparent.colourOf(IndexedSeq(0f), IndexedSeq(1f), 1f).a shouldBe 0f

  it should "be refused by Color for a component outside [0, 1], when the vertex is coloured" in:
    val spec = Colouring.coordinates(p => Color(p(0), 0f, 0f, 1f)).toSpec
    an[IllegalArgumentException] should be thrownBy
      spec.colourOf(IndexedSeq(2f), IndexedSeq(1f), 1f)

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
