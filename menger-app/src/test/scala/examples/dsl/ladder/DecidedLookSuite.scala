package examples.dsl.ladder

import examples.dsl.ladder.Choreography.Kind
import examples.dsl.ladder.variants.Moment
import menger.common.{Material => CoreMaterial}
import menger.dsl.Color
import menger.dsl.Material
import menger.dsl.Point
import menger.dsl.Scene
import org.scalatest.flatspec.AnyFlatSpec
import org.scalatest.matchers.should.Matchers

/** The look session 2 decided (menger#169, #171, #172) is `Look.default`: steel, dispersive
  * glass, gold on the top breath's glass, the linear breath, the cross-fade that keeps the film's
  * alpha late, and the warm bounce light with the 1.5 sky. */
class DecidedLookSuite extends AnyFlatSpec with Matchers:

  private val look = Look.default
  private val top = DimensionLadder.topDimension
  private val timeline = Choreography(DimensionLadder.cycleSeconds, top, Look.defaultDepths)
  private val tolerance = 1e-5f
  private val gold = Color(1.00f, 0.86f, 0.57f)
  private val steel = Material.metal(Color(0.62f, 0.64f, 0.67f)).copy(roughness = 0.25f)

  private def sceneAt(kind: Kind, dimension: Int, u: Float, variant: Look = look): Scene =
    DimensionLadder.sceneAt(Moment.of(timeline, kind, dimension, u), look = variant)

  private def materialOf(scene: Scene): CoreMaterial =
    scene.objects.last.toObjectSpec.material.get

  private def same(actual: CoreMaterial, expected: Material): Unit =
    val b = expected.toCoreMaterial
    List(actual.color.r -> b.color.r, actual.color.g -> b.color.g, actual.color.b -> b.color.b,
      actual.color.a -> b.color.a, actual.ior -> b.ior, actual.roughness -> b.roughness,
      actual.metallic -> b.metallic, actual.specular -> b.specular,
      actual.emission -> b.emission, actual.filmThickness -> b.filmThickness,
      actual.dispersion -> b.dispersion)
      .foreach((x, y) => x shouldBe y +- tolerance * math.max(1f, math.abs(y)))

  private def bounce: Point = look.fillLights match
    case List(light: Point) => light
    case other => fail(s"expected the one bounce light, got $other")

  "The decided look" should "have steel for the metal and the dispersive glass" in:
    look.metal shouldBe steel
    look.glass shouldBe Material.GlassDispersive

  it should "make the top breath's glass gold, with the glass's own absorption" in:
    look.summitGlass shouldBe Some(
      Material.GlassDispersive.copy(color = gold.copy(a = Material.GlassDispersive.color.a)))

  it should "tint by the Deepens schedule at strength 0.5 towards gold" in:
    look.tint.hue shouldBe gold
    look.tint.strength shouldBe 0.5f
    look.tint.schedule shouldBe Tint.deepens

  it should "mix the breath linearly, every field, with no breath material of its own" in:
    look.breathMaterial shouldBe None

  it should "keep the cube the loop opens with warm steel, half way to gold" in:
    val cube = materialOf(sceneAt(Kind.Hold, 3, 0.5f))
    same(cube, steel.copy(color = Color(0.81f, 0.75f, 0.62f, steel.color.a)))

  it should "give the cube plain steel where the tint has left, at the breath's end" in:
    val coldLook = look.copy(tint = Tint.none)
    same(materialOf(sceneAt(Kind.Breath, 3, 1f)), steel)
    materialOf(sceneAt(Kind.Breath, 3, 1f)) shouldBe
      materialOf(sceneAt(Kind.Breath, 3, 1f, coldLook))

  it should "breathe the 3D sponge into the dispersive glass at the middle, the clear one" in:
    same(materialOf(sceneAt(Kind.Breath, 3, 0.5f)), Material.GlassDispersive)

  it should "breathe the 4D and 5D sponges into the clear dispersive glass too" in:
    for n <- List(4, 5) do
      withClue(s"dimension $n: "):
        same(materialOf(sceneAt(Kind.Breath, n, 0.5f)), Material.GlassDispersive)

  it should "breathe the top's sponge into gold glass" in:
    same(materialOf(sceneAt(Kind.Breath, top, 0.5f)), look.summitGlass.get)

  it should "mix the breath's start and end from the warmed steel, linearly" in:
    val u = 0.1f
    val bell = Choreography.bell(u)
    val segment = timeline.segments.find(s => s.kind == Kind.Breath && s.dimension == 4).get
    val warmed = look.tint.warm(look.metal, timeline, segment.start + u * segment.seconds)
    same(materialOf(sceneAt(Kind.Breath, 4, u)), Look.mix(warmed, look.glass, bell))

  it should "cross-fade with the film's alpha kept until the last tenth" in:
    val film = look.film
    // t is the film's share: 1 film, 0 metal
    look.crossfade(steel, film, 1f).color.a shouldBe film.color.a +- tolerance
    look.crossfade(steel, film, 0.5f).color.a shouldBe film.color.a +- tolerance
    look.crossfade(steel, film, 0.11f).color.a shouldBe film.color.a +- tolerance
    look.crossfade(steel, film, 0f).color.a shouldBe steel.color.a +- tolerance
    look.crossfade(steel, film, 0.05f).color.a should (be > film.color.a and be < steel.color.a)

  it should "mix colour and the rest of the cross-fade linearly" in:
    val mixed = look.crossfade(steel, look.film, 0.5f)
    mixed.color.r shouldBe (steel.color.r + look.film.color.r) / 2f +- tolerance
    mixed.metallic shouldBe (steel.metallic + look.film.metallic) / 2f +- tolerance

  it should "light with the sun first and one warm bounce light, under a sky of 1.5" in:
    look.ibl.strength shouldBe 1.5f
    look.fillLights should have length 1
    DimensionLadder.sceneAt(10f).lights.head shouldBe look.keyLight
    look.fillLights.head shouldBe a[Point]

  it should "throw back 8% of the sun's irradiance at the object's centre" in:
    val stage = Stage(look.keyLight.direction, Stage.restDepth(top), look.framing)
    val distance = (bounce.position - stage.centre).magnitude
    bounce.intensity / (1f + distance * distance) shouldBe 0.08f * look.keyLight.intensity +-
      0.08f * look.keyLight.intensity * 1e-4f

  it should "put the bounce light on the camera's side, above the plinth, in the stone's colour" in:
    val stage = Stage(look.keyLight.direction, Stage.restDepth(top), look.framing)
    val camera = stage.cameraAt(timeline.segments.head, 0f).position
    (bounce.position.x * camera.x + bounce.position.z * camera.z) should be > 0f
    bounce.position.y should be > Stage.plinthTopY
    val largest = math.max(bounce.color.r, math.max(bounce.color.g, bounce.color.b))
    largest shouldBe 1f +- tolerance
    bounce.color.r should be >= bounce.color.b

  it should "hold the seam with the tint on: scene(0) == scene(T)" in:
    DimensionLadder.scene(0f) shouldBe DimensionLadder.scene(DimensionLadder.cycleSeconds)

  it should "differ from the same look without the tint at the opening cube" in:
    val plain = look.copy(tint = Tint.none)
    DimensionLadder.sceneAt(0f, look = plain) should not be DimensionLadder.sceneAt(0f)
