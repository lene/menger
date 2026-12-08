package menger.dsl

import scala.language.implicitConversions

import org.scalatest.flatspec.AnyFlatSpec
import org.scalatest.matchers.should.Matchers
import menger.config.CausticsSettings
import menger.engines.SceneConverter

class SceneSuite extends AnyFlatSpec with Matchers:

  private val fallback = CausticsSettings(Caustics.Disabled.toCausticsConfig)
  private def sceneConf(scene: Scene) = SceneConverter.convert(scene, fallback).scene
  private def cameraConf(scene: Scene) = SceneConverter.convert(scene, fallback).camera


  "Scene" should "be constructible with camera and single object" in:
    val sphere = Sphere(Material.Glass)
    val scene = Scene(Camera.Default, sphere)
    scene.camera shouldBe Camera.Default
    scene.objects should have length 1
    scene.objects.head shouldBe sphere
    scene.lights shouldBe empty
    scene.caustics shouldBe None

  it should "be constructible with camera and objects list" in:
    val sphere = Sphere(Vec3(-2f, 0f, 0f), Material.Glass)
    val cube = Cube(Vec3(2f, 0f, 0f), Material.Gold)
    val scene = Scene(Camera.Default, List(sphere, cube))
    scene.objects should have length 2

  it should "be constructible with camera, object, and lights" in:
    val sphere = Sphere(Material.Glass)
    val light = Directional(Vec3(1f, -1f, -1f))
    val scene = Scene(Camera.Default, sphere, List(light))
    scene.lights should have length 1

  it should "be constructible with camera, objects, and lights" in:
    val sphere = Sphere(Material.Glass)
    val cube = Cube(Material.Gold)
    val light1 = Directional(Vec3(1f, -1f, -1f))
    val light2 = Point(Vec3(0f, 5f, 0f))
    val scene = Scene(Camera.Default, List(sphere, cube), List(light1, light2))
    scene.objects should have length 2
    scene.lights should have length 2

  it should "be constructible with camera, objects, lights, and caustics" in:
    val sphere = Sphere(Material.Glass)
    val light = Directional(Vec3(1f, -1f, -1f))
    val caustics = Caustics.Default
    val scene = Scene(Camera.Default, List(sphere), List(light), caustics)
    scene.caustics shouldBe Some(caustics)

  it should "require at least one object" in:
    an[IllegalArgumentException] should be thrownBy Scene(Camera.Default, List.empty)

  "Scene" should "convert objects to SceneConfig correctly via SceneConverter" in:
    val sphere = Sphere(Vec3(1f, 2f, 3f), Material.Glass, 0.5f)
    val cube = Cube(Vec3(-2f, 0f, 0f), Material.Copper, 1.5f)
    val scene = Scene(Camera.Default, List(sphere, cube))
    val config = sceneConf(scene)

    config.isMultiObject shouldBe true
    config.objectSpecs shouldBe defined
    val specs = config.objectSpecs.get
    specs should have length 2

    specs(0).objectType shouldBe "sphere"
    specs(0).x shouldBe 1f
    specs(0).y shouldBe 2f
    specs(0).z shouldBe 3f
    specs(0).size shouldBe 0.5f

    specs(1).objectType shouldBe "cube"
    specs(1).x shouldBe -2f
    specs(1).size shouldBe 1.5f

  it should "convert camera correctly via SceneConverter" in:
    val camera = new Camera(Vec3(1f, 2f, 3f), Vec3(4f, 5f, 6f))
    val sphere = Sphere(Material.Glass)
    val scene = Scene(camera, sphere)
    val cameraConfig = cameraConf(scene)

    cameraConfig.position(0) shouldBe 1f
    cameraConfig.position(1) shouldBe 2f
    cameraConfig.position(2) shouldBe 3f
    cameraConfig.lookAt(0) shouldBe 4f
    cameraConfig.lookAt(1) shouldBe 5f
    cameraConfig.lookAt(2) shouldBe 6f

  "Scene with sponges" should "convert correctly" in:
    val sponge = Sponge(Mesh, level = 2f, Material.Chrome)
    val scene = Scene(Camera.Default, List(sponge))
    val config = sceneConf(scene)

    val specs = config.objectSpecs.get
    specs should have length 1
    specs(0).objectType shouldBe "sponge"
    specs(0).level shouldBe Some(2f)

  "Scene.render" should "default to None" in:
    val sphere = Sphere(Material.Glass)
    val scene = Scene(Camera.Default, sphere)
    scene.render shouldBe None

  it should "accept Some(RenderSettings(antialiasing = true))" in:
    val sphere = Sphere(Material.Glass)
    val settings = RenderSettings(antialiasing = true)
    val scene = Scene(Camera.Default, List(sphere), render = Some(settings))
    scene.render shouldBe Some(settings)
    scene.render.get.antialiasing shouldBe true

  it should "be None when constructed via convenience apply methods" in:
    val sphere = Sphere(Material.Glass)
    val light = Directional(Vec3(1f, -1f, -1f))
    val root = SceneNode.leaf(sphere)

    Scene(Camera.Default, sphere).render shouldBe None
    Scene(Camera.Default, sphere, List(light)).render shouldBe None
    Scene(Camera.Default, List(sphere), List(light), Caustics.Default).render shouldBe None
    Scene(Camera.Default, root).render shouldBe None
    Scene(Camera.Default, root, List(light)).render shouldBe None
