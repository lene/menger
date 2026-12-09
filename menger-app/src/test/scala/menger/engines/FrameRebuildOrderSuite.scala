package menger.engines

import io.github.lene.optix.OptiXRenderer
import menger.common.CausticsConfig
import menger.common.ProfilingConfig
import menger.common.RenderConfig
import menger.config.CausticsSettings
import menger.config.ExecutionConfig
import menger.config.OptiXEngineConfig
import menger.config.SceneConfig
import menger.config.TAnimationConfig
import menger.dsl.Camera
import menger.dsl.Scene
import menger.dsl.Sphere
import menger.optix.OptiXRendererWrapper
import menger.spec.ObjectSpec
import org.scalamock.scalatest.MockFactory
import org.scalatest.flatspec.AnyFlatSpec
import org.scalatest.matchers.should.Matchers

/** menger#138: a frame the budget refuses is refused before the scene the renderer holds is
  * torn down, in the animation export and in the interactive window's rebuilds alike. The
  * mocked renderer allows nothing but its capacity being asked: a `clearAllInstances` fails the
  * test. */
class FrameRebuildOrderSuite extends AnyFlatSpec with Matchers with MockFactory:

  given ProfilingConfig = ProfilingConfig.disabled

  private val RendererCapacity = 64
  private val sponge5 = ObjectSpec(objectType = "sponge", level = Some(5f))
  private val overBudget = List(sponge5, sponge5)
  private val aScene = Scene(Camera.Default, List(Sphere()))
  private val caustics = CausticsSettings(CausticsConfig())

  private def renderer(): OptiXRenderer =
    val renderer = mock[OptiXRenderer]
    (() => renderer.maxInstances).expects().returning(RendererCapacity).anyNumberOfTimes()
    renderer

  private def wrapperAround(held: OptiXRenderer): OptiXRendererWrapper =
    new OptiXRendererWrapper(RendererCapacity):
      override protected def initializeRenderer: OptiXRenderer = held

  "WithAnimation.updateFrameGeometry" should "leave the scene alone when the frame is over budget" in:
    val engine = AnimationEngine(
      sceneFunction = _ => aScene,
      animConfig = TAnimationConfig(startT = 0f, endT = 1f, frames = 2, savePattern = "f-%d.png"),
      executionConfig = ExecutionConfig(),
      renderConfig = RenderConfig.Default,
      causticsSettings = caustics
    )
    val configs = SceneConverter.convert(aScene, caustics)

    engine.updateFrameGeometry(configs, overBudget, renderer(), 0.5f, 1) shouldBe false

  "InteractiveEngine.rebuildScene" should "leave the scene alone when the rebuild is over budget" in:
    val held = renderer()
    val engine = InteractiveRebuildFixture(held)
    engine.adopt(overBudget)

    val result = engine.rebuildScene()

    result.failed.get.getMessage should include("scene over budget")

  private final class InteractiveRebuildFixture(held: OptiXRenderer)
      extends InteractiveEngine(OptiXEngineConfig.Testing.copy(
        scene = SceneConfig.multiObject(List(ObjectSpec("sphere"))))):
    override protected val rendererWrapper: OptiXRendererWrapper = wrapperAround(held)

    def adopt(specs: List[ObjectSpec]): Unit =
      applyReloaded(SceneConverter.SceneConfigs(
        scene = SceneConfig.multiObject(specs),
        camera = menger.config.CameraConfig.Default,
        lights = List.empty,
        caustics = caustics
      ))
