package menger.geometry

import io.github.lene.optix.AmbientModel
import io.github.lene.optix.OptiXRenderer
import menger.common.Color
import menger.common.ImageSize
import menger.common.Material
import menger.common.Vector
import menger.common.{Light => CommonLight}
import org.scalatest.BeforeAndAfterEach
import org.scalatest.Outcome
import org.scalatest.Tag
import org.scalatest.flatspec.AnyFlatSpec
import org.scalatest.matchers.should.Matchers

object GPURequired extends Tag("menger.tags.GPURequired")

/** menger#217: the 4D intersection programs stop their cell walk at the first hit of a ray that
  * carries OPTIX_RAY_FLAG_TERMINATE_ON_FIRST_HIT (set by optix-jni#145 on occlusion rays of an
  * all-opaque scene). Every other ray, the primary rays above all, must still get the nearest hit.
  *
  * The nearest hit does not depend on the order in which the cell stack is walked, a first hit
  * does. The three fractals are symmetric under a half turn about the z axis, which also commutes
  * with a rotation in the ZW plane. It carries a camera on the x axis from one side of the fractal
  * to the other, upside down: the two pictures must be the same. The walk meets the cells near one
  * camera first and those near the other last, so a program that stopped early on primary rays
  * would find different hits in the two views. Always stopping early fails this for menger4d and
  * sierpinski4d (15-31% of the values differ, against none without). It does not for
  * hexadecachoron4d, whose rays hit the first leaf cell they meet at any level tried (4 and 6),
  * so for it the occlusion test below is the only discriminator.
  *
  * The occlusion test needs optix-jni 0.5.12 or later (optix-jni#145): without it no ray carries
  * the flag, both scenes take the nearest-hit path, and the test says nothing. */
class Ifs4dFirstHitSuite extends AnyFlatSpec with Matchers with BeforeAndAfterEach:

  private val Size = ImageSize(192, 144)
  private val MaxInstances = 8
  // deep enough that a ray crosses several leaf cells of the fractal
  private val MengerLevel = 3
  private val SierpinskiLevel = 5
  private val HexadecachoronLevel = 4
  private val DistanceThreshold = 2
  private val EyeW = 2.2f
  private val ScreenW = 1.1f
  private val CameraDistance = 4.0f
  private val FieldOfView = 16.0f
  private val NoRotation = 0.0f
  private val RotZW = 35.0f
  private val Scale = 1.0f
  private val MinimumForegroundShare = 0.1
  private val LightDistance = 3.0f
  private val LightIntensity = 4.0f
  private val DifferingLevel = 6
  private val TolerableDifferingShare = 0.002
  private val Gray = 0.7f
  private val White = Color(1f, 1f, 1f)
  private val FloorY = -1.0f
  private val FarAway = Vector[3](0f, -50f, 0f)
  private val Origin = Vector[3](0f, 0f, 0f)
  private val Opaque = Material.matte(Color(Gray, Gray, Gray))
  private val Translucent = Material(Color(Gray, Gray, Gray, 0.5f), 1.0f)

  @SuppressWarnings(Array("org.wartremover.warts.Var"))
  private var rendererOpt: Option[MengerRenderer] = None

  @SuppressWarnings(Array("org.wartremover.warts.Throw"))
  private def renderer: MengerRenderer =
    rendererOpt.getOrElse(throw new IllegalStateException("Renderer not initialized"))

  override def withFixture(test: NoArgTest): Outcome =
    if rendererOpt.isDefined then super.withFixture(test)
    else cancel("OptiX native library not available")

  override def beforeEach(): Unit =
    super.beforeEach()
    try
      val _ = OptiXRenderer.isLibraryLoaded
      val r = MengerRenderer()
      if r.initialize(MaxInstances) then
        r.updateImageDimensions(Size)
        r.setAntialiasing(false, 1, 0.1f)
        r.setShadows(false)
        rendererOpt = Some(r)
    catch case _: Throwable => ()

  override def afterEach(): Unit =
    try rendererOpt.foreach(_.dispose())
    finally
      rendererOpt = None
      super.afterEach()

  private val fractals: List[(String, MengerRenderer => Unit)] = List(
    "menger4d" -> (r => {
      val _ = r.addMenger4DInstance(
        MengerLevel, DistanceThreshold, Origin, Scale, EyeW, ScreenW,
        NoRotation, NoRotation, RotZW, Opaque)
    }),
    "sierpinski4d" -> (r => {
      val _ = r.addSierpinski4DInstance(
        SierpinskiLevel, Origin, Scale, EyeW, ScreenW, NoRotation, NoRotation, RotZW, Opaque)
    }),
    "hexadecachoron4d" -> (r => {
      val _ = r.addHexadecachoron4DInstance(
        HexadecachoronLevel, Origin, Scale, EyeW, ScreenW, NoRotation, NoRotation, RotZW, Opaque)
    })
  )

  private def render(): Array[Byte] = renderer.renderWithStats(Size).get().image

  private def lookFrom(side: Float): Unit =
    renderer.setCamera(
      Vector[3](side * CameraDistance, 0f, 0f), Origin, Vector[3](0f, side, 0f), FieldOfView)

  private def differingShare(a: Array[Byte], b: Array[Byte]): Double =
    val differing = a.indices.count(i => math.abs((a(i) & 0xff) - (b(i) & 0xff)) > DifferingLevel)
    differing.toDouble / a.length

  /** The share of the pixels that are not the background, whose colour the corner has. */
  private def foregroundShare(image: Array[Byte]): Double =
    val pixelBytes = 4
    val background = image.take(pixelBytes).toSeq
    val pixels = image.grouped(pixelBytes).toSeq
    pixels.count(_.toSeq != background).toDouble / pixels.size

  fractals.foreach: (name, add) =>
    s"The $name intersection program" should
      "find the nearest hit of a primary ray, whatever order it walks its cells in" taggedAs
        GPURequired in:
      // point lights on both sides, as the half turn exchanges them: their inverse-square
      // fall-off makes the shade depend on the depth of the hit, which a light along the view
      // direction would not
      renderer.setLights(Array(
        CommonLight.Point(Vector[3](LightDistance, 0f, 0f), White, LightIntensity),
        CommonLight.Point(Vector[3](-LightDistance, 0f, 0f), White, LightIntensity)))
      renderer.setAmbient(AmbientModel.Constant)
      add(renderer)
      lookFrom(side = 1f)
      val front = render()
      lookFrom(side = -1f)
      val back = render()
      withClue("the fractal is in the picture: "):
        foregroundShare(front) should be > MinimumForegroundShare
      info(f"foreground ${foregroundShare(front)}%.2f, differing ${differingShare(back, front)}%.4f")
      differingShare(back, front) should be <= TolerableDifferingShare

  /** A floor under the fractal that its occlusion rays can reach, and a light that does not shade
    * it from the side. */
  private def occludedScene(add: MengerRenderer => Unit): Unit =
    renderer.setLight(Vector[3](-1f, -1f, -1f), 1.0f)
    renderer.setAmbient(AmbientModel.Occlusion())
    val _ = renderer.addPlaneInstance(Vector[3](0f, 1f, 0f), FloorY, Opaque)
    add(renderer)
    renderer.setCamera(Vector[3](0f, 1f, CameraDistance), Origin, Vector[3](0f, 1f, 0f), FieldOfView)

  // Needs optix-jni 0.5.12 or later (optix-jni#145) to say anything about the early exit: before
  // it no ray carries the flag and both scenes take the nearest-hit path. A translucent instance nothing
  // can see still turns every occlusion ray of the scene to the nearest hit (optix-jni#145), so
  // the second scene is the reference the first (all opaque, first hit) must equal.
  fractals.foreach: (name, add) =>
    s"The occlusion rays of an opaque $name scene" should
      "shade the picture as nearest-hit occlusion rays do" taggedAs GPURequired in:
      occludedScene(add)
      val firstHit = render()
      renderer.clearAllInstances()
      occludedScene(add)
      val _ = renderer.addSphereInstance(FarAway, Translucent)
      val nearestHit = render()
      withClue("the fractal is in the picture: "):
        foregroundShare(firstHit) should be > MinimumForegroundShare
      firstHit shouldBe nearestHit
