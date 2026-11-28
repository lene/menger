package examples.dsl.ladder.variants

import java.awt.image.BufferedImage

import examples.dsl.ladder.Choreography.Kind
import examples.dsl.ladder.Choreography.bell
import examples.dsl.ladder.Look
import menger.dsl.Material
import menger.dsl.Scene
import org.scalatest.flatspec.AnyFlatSpec
import org.scalatest.matchers.should.Matchers

class E5MaterialsSuite extends AnyFlatSpec with Matchers:

  private val timeline = E5Materials.timeline
  private val groups = List(
    E5Materials.metalMoments, E5Materials.glassMoments, E5Materials.iorMoments,
    E5Materials.pairMoments, E5Materials.crossfadeMoments)

  "Every E5 moment" should "be a segment of the timeline, u of the way into it" in:
    for moments <- groups; (moment, column) <- moments.zipWithIndex do
      withClue(s"$moment: "):
        val t = Moment.ofColumn(timeline, moments)(column.toFloat)
        val (segment, u) = timeline.segmentAt(t)
        segment.kind shouldBe moment.kind
        segment.dimension shouldBe moment.dimension
        u shouldBe moment.u +- 1e-3f

  "E5Materials.inhaleU" should "solve the bell for its value" in:
    for value <- E5Materials.bellValues do
      bell(E5Materials.inhaleU(value)) shouldBe value +- 1e-5f

  "The IOR rows" should "differ in the breath's material only" in:
    def breathSpec(look: Look, bellValue: Float) =
      val column = E5Materials.bellValues.indexOf(bellValue).toFloat
      E5Materials.scene(look, E5Materials.iorMoments)(column).objects.last.toObjectSpec
    val metal = Look.default.metal.toCoreMaterial
    val glass = Look.default.glass.toCoreMaterial
    def ior(look: Look, bellValue: Float) = breathSpec(look, bellValue).material.get.ior
    ior(Look.default, 0.05f) shouldBe 1.025f +- 1e-3f
    ior(Look.default, 0.1f) shouldBe 1.05f +- 1e-3f
    ior(E5Materials.early, 0.0f) shouldBe metal.ior
    ior(E5Materials.early, 0.05f) shouldBe glass.ior
    ior(E5Materials.late, 0.9f) shouldBe metal.ior
    ior(E5Materials.late, 0.95f) shouldBe glass.ior
    breathSpec(E5Materials.step, 0.25f).material shouldBe Some(metal)
    breathSpec(E5Materials.step, 0.75f).material shouldBe Some(glass)
    val early = breathSpec(E5Materials.early, 0.25f).material.get
    val linear = breathSpec(Look.default, 0.25f).material.get
    early.color shouldBe linear.color
    early.metallic shouldBe linear.metallic

  "The pair moments" should "lie a hundredth of a bell value either side of each centre" in:
    val bells = E5Materials.pairMoments.map(moment => bell(moment.u))
    for (centre, i) <- E5Materials.pairCentres.zipWithIndex do
      bells(2 * i) shouldBe centre - 0.01f +- 1e-5f
      bells(2 * i + 1) shouldBe centre + 0.01f +- 1e-5f

  "The clips" should "start inside the breath and hold the switch" in:
    val breath = Moment.of(timeline, Kind.Breath, 3, 0f)
    for value <- List(0.05f, 0.5f, 0.95f) do
      E5Materials.clipStart(value) should be >= breath
    for value <- List(0.05f, 0.5f, 0.95f) do
      val switchTime = Moment.of(timeline, Kind.Breath, 3, E5Materials.inhaleU(value))
      E5Materials.clipStart(value) shouldBe switchTime - E5Materials.clipSeconds / 2f +- 1e-3f
    E5Materials.linearSwitch shouldBe 0.1f +- 1e-5f

  "The cross-fades" should "return the metal at 0 and the film at 1, as the fold needs" in:
    val metal = Look.default.metal
    val film = Look.default.film
    val fades = List(E5Materials.opaqueLate, E5Materials.noMetal, E5Materials.edgesFirst)
    for fade <- fades do
      fade(metal, film, 1f) shouldBe film
      fade(metal, film, 0f) shouldBe metal

  "E5cOpaqueLate" should "keep the film's alpha until nine tenths of the fade" in:
    val (metal, film) = (Look.default.metal, Look.default.film)
    E5Materials.opaqueLate(metal, film, 0.5f).color.a shouldBe film.color.a
    E5Materials.opaqueLate(metal, film, 0.11f).color.a shouldBe film.color.a
    E5Materials.opaqueLate(metal, film, 0.05f).color.a should be > film.color.a
    E5Materials.opaqueLate(metal, film, 0.5f).metallic shouldBe 0.5f * metal.metallic +- 1e-6f

  "E5cNoMetal" should "keep metallic at the film's until alpha reaches the metal's" in:
    val (metal, film) = (Look.default.metal, Look.default.film)
    E5Materials.noMetal(metal, film, 0.11f).metallic shouldBe film.metallic
    E5Materials.noMetal(metal, film, 0.1f).color.a shouldBe metal.color.a +- 1e-5f
    E5Materials.noMetal(metal, film, 0.05f).metallic shouldBe 0.5f * metal.metallic +- 1e-5f

  "E5cEdgesFirst" should "fade the film out to nothing, then the metal in" in:
    val (metal, film) = (Look.default.metal, Look.default.film)
    E5Materials.edgesFirst(metal, film, 0.5f).color.a shouldBe 0f
    val half = E5Materials.edgesFirst(metal, film, 0.75f)
    half.color shouldBe film.color.copy(a = 0.5f * film.color.a)
    half.metallic shouldBe film.metallic
    val metalSide = E5Materials.edgesFirst(metal, film, 0.25f)
    metalSide.color.a shouldBe 0.5f * metal.color.a +- 1e-5f
    metalSide.metallic shouldBe metal.metallic

  "A mask scene" should "hold the object alone, white on black, with no light" in:
    val scene: Scene = E5Materials.mask(Look.default, E5Materials.crossfadeMoments)(2f)
    scene.objects should have size 1
    scene.lights shouldBe empty
    scene.envMap shouldBe None
    scene.background shouldBe Some(menger.dsl.Color.Black)
    scene.camera shouldBe E5Materials.scene(Look.default, E5Materials.crossfadeMoments)(2f).camera

  "The metal rows" should "differ in the metal and nothing else" in:
    val rows = List(E5Materials.chrome, E5Materials.gold, E5Materials.copper,
      E5Materials.steelLook)
    for row <- rows do
      row.copy(metal = Look.default.metal) shouldBe Look.default
    E5Materials.steel.roughness shouldBe 0.25f
    val first = E5Materials.scene(E5Materials.gold, E5Materials.metalMoments)(0f)
    first.objects.last.toObjectSpec.material shouldBe
      Some(Material.Gold.toCoreMaterial)

class ImageStatsSuite extends AnyFlatSpec with Matchers:

  private val black = 0x000000
  private val white = 0xffffff

  private def image(width: Int, height: Int)(colour: (Int, Int) => Int): BufferedImage =
    val result = new BufferedImage(width, height, BufferedImage.TYPE_INT_RGB)
    for y <- 0 until height; x <- 0 until width do result.setRGB(x, y, colour(x, y))
    result

  private val leftHalf = image(4, 2)((x, _) => if x < 2 then white else black)

  "meanBrightness" should "average the luminance over the mask only" in:
    val grey = image(4, 2)((x, _) => if x < 2 then 0x808080 else white)
    ImageStats.meanBrightness(grey, leftHalf).get shouldBe 128.0 +- 0.5

  it should "be None for an empty mask" in:
    ImageStats.meanBrightness(leftHalf, image(4, 2)((_, _) => black)) shouldBe None

  "meanAbsoluteDifference" should "average the channel difference over both masks" in:
    val a = image(4, 2)((_, _) => 0x000000)
    val b = image(4, 2)((x, _) => if x < 2 then 0x0a1e00 else 0xffffff)
    val rightHalf = image(4, 2)((x, _) => if x >= 2 then white else black)
    ImageStats.meanAbsoluteDifference(a, b, leftHalf, leftHalf).get shouldBe
      (10.0 + 30.0) / 3 +- 1e-9
    ImageStats.meanAbsoluteDifference(a, b, leftHalf, rightHalf).get shouldBe
      ((10.0 + 30.0) / 3 + 255.0) / 2 +- 1e-9

  "largestStep" should "name the largest step and its left column, and skip unmeasured ones" in:
    ImageStats.largestStep(List(1.0, 5.0, 2.0)) shouldBe Some((5.0, 1))
    ImageStats.largestStep(List(Double.NaN, 2.0)) shouldBe Some((2.0, 1))
    ImageStats.largestStep(List(Double.NaN)) shouldBe None
    ImageStats.largestStep(Nil) shouldBe None
