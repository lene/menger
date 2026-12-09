package menger.engines

import io.github.lene.optix.OptiXRenderer
import menger.common.CausticsConfig
import menger.common.Light
import menger.common.ProfilingConfig
import menger.common.RenderConfig
import menger.common.Vector
import menger.config.CameraConfig
import menger.config.CausticsSettings
import menger.config.OptiXEngineConfig
import menger.config.SceneConfig
import menger.dsl.Camera
import menger.dsl.Caustics
import menger.dsl.Scene
import menger.dsl.Sphere
import menger.optix.CameraState
import menger.optix.SceneConfigurator
import menger.spec.ObjectSpec
import org.scalamock.scalatest.MockFactory
import org.scalatest.flatspec.AnyFlatSpec
import org.scalatest.matchers.should.Matchers

// Review 2026-10-14 (menger#101): a reload is checked before the current scene is torn down,
// and a scene over the budget never reaches the renderer on any build path. The mocked renderer
// has no expectations, so any call on it fails the test.
class LiveReloadSuite extends AnyFlatSpec with Matchers with MockFactory:

  given ProfilingConfig = ProfilingConfig.disabled

  private val sponge5 = ObjectSpec(objectType = "sponge", level = Some(5f))

  "LiveReload.precheck" should "accept a scene the renderer can build" in:
    TestEngine().check(List(ObjectSpec("sphere"), ObjectSpec("cube"))).isSuccess shouldBe true

  it should "refuse a scene over the scene budget" in:
    val result = TestEngine().check(List(sponge5, sponge5))
    result.failed.get.getMessage should include("scene over budget")

  // menger#138: the engine still holds the previous scene's accumulation when a reload is checked.
  it should "judge the reloaded scene on its own accumulation frames" in:
    val result = TestEngine().check(List(ObjectSpec("sphere")), accumulation = 256)
    result.failed.get.getMessage should include("renders per frame")

  // The F94 scene: edges of a level-3 tesseract sponge need more instances than the renderer has.
  it should "refuse a scene its builder rejects, with the validator's own reason" in:
    val edges =
      ObjectSpec(objectType = "tesseract-sponge", level = Some(3f), edgeRadius = Some(0.02f))
    TestEngine().check(List(edges)).failed.get.getMessage should include("instances")

  "BaseEngine.buildSceneFromConfigs" should "refuse an over-budget scene before the renderer" in:
    val renderer = mock[OptiXRenderer]
    val result = TestEngine().build(configsFor(List(sponge5, sponge5)), renderer)
    result.failed.get.getMessage should include("scene over budget")

  it should "judge a frame's scene on the frame's own accumulation frames" in:
    val renderer = mock[OptiXRenderer]
    val frame = configsFor(List(ObjectSpec("sphere"))).copy(accumulationFrames = 256)
    TestEngine().build(frame, renderer).failed.get.getMessage should include("renders per frame")

  // Reloading to a scene without `Caustics` is a fresh start: what the command line says, not
  // what the scene loaded before had.
  "InteractiveEngine.convertForReload" should "give a scene without caustics the command line's" in:
    val cliCaustics = CausticsSettings(CausticsConfig(enabled = true, iterations = 3), 2f)
    val loadedBefore = CausticsSettings(CausticsConfig(enabled = true, iterations = 9), 5f)
    val engine = interactiveEngine(caustics = loadedBefore, fallbackCaustics = cliCaustics)

    engine.convertForReload(Scene(Camera.Default, List(Sphere()))).caustics shouldBe cliCaustics

  it should "give a scene with caustics its own, intensity included" in:
    val engine = interactiveEngine(
      CausticsSettings.Disabled, CausticsSettings(CausticsConfig(enabled = true), 2f))
    val scene = Scene(Camera.Default, List(Sphere()), caustics = Some(Caustics(intensity = 7f)))

    engine.convertForReload(scene).caustics shouldBe
      CausticsSettings(Caustics(intensity = 7f).toCausticsConfig, 7f)

  "BuildPrecheck" should "find nothing in an empty scene" in:
    BuildPrecheck.problems(Nil) shouldBe empty

  private def interactiveEngine(
    caustics: CausticsSettings, fallbackCaustics: CausticsSettings
  ): InteractiveEngine =
    InteractiveEngine(OptiXEngineConfig.Testing.copy(
      scene = SceneConfig.multiObject(List(ObjectSpec("sphere"))),
      caustics = caustics, fallbackCaustics = fallbackCaustics))

  private def configsFor(specs: List[ObjectSpec]): SceneConverter.SceneConfigs =
    SceneConverter.SceneConfigs(
      scene = SceneConfig.multiObject(specs),
      camera = CameraConfig.Default,
      lights = List.empty,
      caustics = CausticsSettings(CausticsConfig())
    )

  private final class TestEngine extends BaseEngine(64) with LiveReload:
    private val eye = Vector[3](0f, 0f, 3f)
    override protected def sceneConfigurator: SceneConfigurator =
      SceneConfigurator(eye, Vector[3](0f, 0f, 0f), Vector[3](0f, 1f, 0f), Array.empty[Light])
    override protected def cameraState: CameraState =
      CameraState(eye, Vector[3](0f, 0f, 0f), Vector[3](0f, 1f, 0f))
    override protected def renderConfig: RenderConfig = RenderConfig.Default
    override protected def textureDir: String = "."
    override protected def eventsFor: Option[java.io.File] = None

    def check(specs: List[ObjectSpec], accumulation: Int = 1): scala.util.Try[Unit] =
      precheck(specs, accumulation)
    def build(configs: SceneConverter.SceneConfigs, renderer: OptiXRenderer): scala.util.Try[Unit] =
      buildSceneFromConfigs(configs, renderer)
