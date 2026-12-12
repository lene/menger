package menger.engines.scene

import io.github.lene.optix.OptiXRenderer
import io.github.lene.optix.TextureIndex
import menger.cli.ObjectSpecParser
import menger.common.ImageSize
import menger.common.ProfilingConfig
import menger.common.TransformUtil
import menger.common.Vector
import menger.objects.Cube
import menger.spec.ObjectSpec
import org.scalatest.BeforeAndAfterEach
import org.scalatest.Outcome
import org.scalatest.flatspec.AnyFlatSpec
import org.scalatest.matchers.should.Matchers

/** menger#210, AD-39: the recursive-IAS sponge is a nested instance of hidden-side variants and
  * draws the faces of the mesh sponge, so the two render alike. */
class RecursiveSpongeRenderSuite extends AnyFlatSpec with Matchers with BeforeAndAfterEach:
  given ProfilingConfig = ProfilingConfig.disabled

  private val Size = ImageSize(160, 120)
  private val MaxInstances = 64
  private val ChannelsPerPixel = 4
  private val ChannelMax = 255
  // The same faces in a different triangle order and tree: the images differ at most on a few
  // edge pixels.
  private val MaxMeanChannelDifference = 0.5

  @SuppressWarnings(Array("org.wartremover.warts.Var"))
  private var rendererOpt: Option[OptiXRenderer] = None

  @SuppressWarnings(Array("org.wartremover.warts.Throw"))
  private def renderer: OptiXRenderer =
    rendererOpt.getOrElse(throw new IllegalStateException("Renderer not initialized"))

  override def withFixture(test: NoArgTest): Outcome =
    if rendererOpt.isDefined then super.withFixture(test)
    else cancel("OptiX native library not available")

  override def beforeEach(): Unit =
    super.beforeEach()
    try
      val _ = OptiXRenderer.isLibraryLoaded
      val r = new OptiXRenderer()
      if r.initialize(MaxInstances) then
        r.setCamera(Vector[3](1.2f, 1.0f, 3f), Vector[3](0f, 0f, 0f), Vector[3](0f, 1f, 0f), 45f)
        r.setLight(Vector[3](0.4f, -0.6f, -0.5f), 1f)
        rendererOpt = Some(r)
    catch case _: Throwable => ()

  override def afterEach(): Unit =
    try rendererOpt.foreach(_.dispose())
    finally
      rendererOpt = None
      super.afterEach()

  private def spec(definition: String): ObjectSpec =
    ObjectSpecParser.parse(definition).fold(e => fail(s"bad spec '$definition': $e"), identity)

  private def renderAlone(definition: String): Array[Byte] =
    renderer.clearAllInstances()
    TriangleMeshSceneBuilder(".").validateAndBuild(List(spec(definition)), renderer, MaxInstances)
      .fold(e => fail(s"build of '$definition' failed: $e"), identity)
    renderer.render(Size)

  private def meanChannelDifference(a: Array[Byte], b: Array[Byte]): Double =
    a.length shouldBe b.length
    a.zip(b).map((x, y) => Math.abs((x & 0xff) - (y & 0xff)).toDouble).sum / a.length

  private def distinctPixels(image: Array[Byte]): Int =
    image.grouped(ChannelsPerPixel).map(_.toSeq).toSet.size

  private val matteSponge = "material=matte:size=2:color=#C0C0C0"
  private val glassSponge = "material=glass:size=2"

  /** The sponge as it was drawn before AD-39: one cube under `level` IAS layers, every face of
    * every cube. */
  private def renderWholeCubes(definition: String): Array[Byte] =
    val sponge = spec(definition)
    renderer.clearAllInstances()
    renderer.addTriangleMesh(Cube(menger.common.Vector.Zero[3], 1f).toTriangleMesh)
    renderer.addRecursiveIASSpongeInstance(
      sponge.level.fold(fail("no level"))(_.toInt),
      TransformUtil.createEulerRotationScaleTranslation(
        sponge.rotX, sponge.rotY, sponge.rotZ, sponge.size, sponge.x, sponge.y, sponge.z
      ),
      MaterialExtractor.extract(sponge), TextureIndex.NoTexture
    )
    renderer.render(Size)

  "A recursive-IAS sponge" should "render through a nested instance, not as a blank image" in:
    val image = renderAlone(s"type=sponge-recursive-ias:level=2:$matteSponge")
    image.length shouldBe Size.width * Size.height * ChannelsPerPixel
    distinctPixels(image) should be > 10

  it should "place the DAG like the mesh sponge, in matte" in:
    val nested = renderAlone(s"type=sponge-recursive-ias:level=2:$matteSponge")
    val mesh = renderAlone(s"type=sponge:level=2:$matteSponge")
    val difference = meanChannelDifference(nested, mesh)
    info(f"mean difference per channel: $difference%.4f of $ChannelMax%d")
    difference should be < MaxMeanChannelDifference

  it should "render like the mesh sponge in glass, where the whole-cube sponge showed its walls" in:
    val nested = renderAlone(s"type=sponge-recursive-ias:level=2:$glassSponge")
    val mesh = renderAlone(s"type=sponge:level=2:$glassSponge")
    val wholeCubes = renderWholeCubes(s"type=sponge-recursive-ias:level=2:$glassSponge")
    val difference = meanChannelDifference(nested, mesh)
    val before = meanChannelDifference(wholeCubes, mesh)
    info(f"glass: DAG $difference%.4f, whole cubes $before%.4f from the mesh sponge, of " +
      f"$ChannelMax%d")
    difference should be < MaxMeanChannelDifference
    // the render is sensitive to the walls: with them it is far off
    before should be > 10 * MaxMeanChannelDifference

  it should "render a fractional level between its two whole levels" in:
    val coarse = renderAlone(s"type=sponge-recursive-ias:level=1:$matteSponge")
    val fine = renderAlone(s"type=sponge-recursive-ias:level=2:$matteSponge")
    val between = renderAlone(s"type=sponge-recursive-ias:level=1.5:$matteSponge")
    val levels = meanChannelDifference(coarse, fine)
    val fromCoarse = meanChannelDifference(between, coarse)
    val fromFine = meanChannelDifference(between, fine)
    info(f"level 1 to 2: $levels%.4f, 1.5 from 1: $fromCoarse%.4f, 1.5 from 2: $fromFine%.4f")
    fromCoarse should be > 0.0
    fromFine should be > 0.0
    fromCoarse should be < levels
    fromFine should be < levels
