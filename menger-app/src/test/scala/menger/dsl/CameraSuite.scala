package menger.dsl

import scala.language.implicitConversions

import org.scalatest.flatspec.AnyFlatSpec
import org.scalatest.matchers.should.Matchers
import menger.common.Const
import menger.config.CausticsSettings
import menger.engines.SceneConverter
import menger.spec.Degrees

class CameraSuite extends AnyFlatSpec with Matchers:

  private val fallback = CausticsSettings(Caustics.Disabled.toCausticsConfig)
  private def camConf(camera: Camera) =
    SceneConverter.convert(Scene(camera, Sphere(Material.Glass)), fallback).camera


  "Camera" should "have correct defaults" in:
    val camera = new Camera()
    camera.position shouldBe Vec3(0f, 0f, 3f)
    camera.lookAt shouldBe Vec3.Zero
    camera.up shouldBe Vec3(0f, 1f, 0f)

  it should "be constructible with position only" in:
    val camera = new Camera(position = Vec3(1f, 2f, 3f))
    camera.position shouldBe Vec3(1f, 2f, 3f)
    camera.lookAt shouldBe Vec3.Zero
    camera.up shouldBe Vec3(0f, 1f, 0f)

  it should "be constructible with position and lookAt" in:
    val camera = new Camera(position = Vec3(1f, 2f, 3f), lookAt = Vec3(4f, 5f, 6f))
    camera.position shouldBe Vec3(1f, 2f, 3f)
    camera.lookAt shouldBe Vec3(4f, 5f, 6f)
    camera.up shouldBe Vec3(0f, 1f, 0f)

  it should "be constructible with position, lookAt, and up" in:
    val camera = new Camera(Vec3(1f, 2f, 3f), Vec3(4f, 5f, 6f), Vec3(0f, 0f, 1f))
    camera.position shouldBe Vec3(1f, 2f, 3f)
    camera.lookAt shouldBe Vec3(4f, 5f, 6f)
    camera.up shouldBe Vec3(0f, 0f, 1f)

  it should "accept Float tuples for both position and lookAt" in:
    val camera = Camera((1f, 2f, 3f), (4f, 5f, 6f))
    camera.position shouldBe Vec3(1f, 2f, 3f)
    camera.lookAt shouldBe Vec3(4f, 5f, 6f)

  it should "accept Float tuples for position, lookAt, and up" in:
    val camera = Camera((1f, 2f, 3f), (4f, 5f, 6f), (0f, 0f, 1f))
    camera.position shouldBe Vec3(1f, 2f, 3f)
    camera.lookAt shouldBe Vec3(4f, 5f, 6f)
    camera.up shouldBe Vec3(0f, 0f, 1f)

  it should "accept Int tuples for both position and lookAt" in:
    val camera = Camera((1, 2, 3), (4, 5, 6))
    camera.position shouldBe Vec3(1f, 2f, 3f)
    camera.lookAt shouldBe Vec3(4f, 5f, 6f)

  it should "accept Double tuples for both position and lookAt" in:
    val camera = Camera((1.0, 2.0, 3.0), (4.0, 5.0, 6.0))
    camera.position shouldBe Vec3(1f, 2f, 3f)
    camera.lookAt shouldBe Vec3(4f, 5f, 6f)

  "Camera.Default" should "have correct configuration" in:
    val camera = Camera.Default
    camera.position shouldBe Vec3(0f, 0f, 3f)
    camera.lookAt shouldBe Vec3.Zero
    camera.up shouldBe Vec3(0f, 1f, 0f)

  "Camera" should "convert to CameraConfig correctly via SceneConverter" in:
    val camera = Camera(Vec3(1f, 2f, 3f), Vec3(4f, 5f, 6f), Vec3(0f, 1f, 0f))
    val config = camConf(camera)

    config.position(0) shouldBe 1f
    config.position(1) shouldBe 2f
    config.position(2) shouldBe 3f
    config.lookAt(0) shouldBe 4f
    config.lookAt(1) shouldBe 5f
    config.lookAt(2) shouldBe 6f
    config.up(0) shouldBe 0f
    config.up(1) shouldBe 1f
    config.up(2) shouldBe 0f

  it should "convert default camera correctly via SceneConverter" in:
    val config = camConf(Camera.Default)

    config.position(0) shouldBe 0f
    config.position(1) shouldBe 0f
    config.position(2) shouldBe 3f
    config.lookAt(0) shouldBe 0f
    config.lookAt(1) shouldBe 0f
    config.lookAt(2) shouldBe 0f

  "Camera.fov" should "default to None" in:
    Camera.Default.fov shouldBe None

  it should "be carried as the horizontal field of view of the converted camera" in:
    camConf(Camera(fov = Some(Degrees(35f)))).horizontalFov shouldBe 35f

  it should "give the renderer's default 45 degrees when None" in:
    camConf(Camera.Default).horizontalFov shouldBe Const.Renderer.horizontalFov
    Const.Renderer.horizontalFov shouldBe 45f

  it should "accept the ends of its range, 1 to 179 degrees" in:
    noException should be thrownBy Camera(fov = Some(Degrees(1f)))
    noException should be thrownBy Camera(fov = Some(Degrees(179f)))

  it should "reject an angle outside 1-179, naming the field, the range and the value" in:
    val tooWide = the[IllegalArgumentException] thrownBy Camera(fov = Some(Degrees(180f)))
    tooWide.getMessage should (include("fov") and include("1-179") and include("180"))
    an[IllegalArgumentException] should be thrownBy Camera(fov = Some(Degrees(0f)))
    an[IllegalArgumentException] should be thrownBy Camera(fov = Some(Degrees(-45f)))
    an[IllegalArgumentException] should be thrownBy Camera(fov = Some(Degrees(Float.NaN)))

  it should "be a declared bound of the manifest" in:
    FieldConstraints.fields(("Camera", "fov")).admits(45d) shouldBe true
    FieldConstraints.fields(("Camera", "fov")).admits(180d) shouldBe false
