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
import menger.objects.higher_d.RotationProjectionParameters
import menger.optix.OptiXRendererWrapper
import menger.spec.ObjectSpec
import menger.spec.Projection4DSpec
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

  // menger#108: a reload changes what the window shows; Shift+drag follows what it shows now.
  "InteractiveEngine.has4DObjects" should "follow a reload that adds 4D objects" in:
    val engine = InteractiveRebuildFixture(renderer())
    engine.has4DObjects shouldBe false

    engine.adopt(List(ObjectSpec("tesseract")))

    engine.has4DObjects shouldBe true

  it should "follow a reload that removes them" in:
    val engine = InteractiveRebuildFixture(renderer(), List(ObjectSpec("tesseract")))
    engine.has4DObjects shouldBe true

    engine.adopt(List(ObjectSpec("sphere")))

    engine.has4DObjects shouldBe false

  // menger#139: the window's Shift+scroll steps of eye-w are kept in the offset a reload applies
  // to the file's new specs again, as its rotation is. The scene is over budget so that the
  // rebuild of the event touches no renderer.
  "InteractiveEngine.handleEvent" should "record a Shift+scroll step, which a reload keeps" in:
    val tesseracts = List.fill(2)(ObjectSpec(objectType = "tesseract-sponge", level = Some(5f)))
    val engine = InteractiveRebuildFixture(renderer(), tesseracts)
    val eyeW = (e: InteractiveRebuildFixture) =>
      e.shownSpecs.get.head.projection4D.getOrElse(Projection4DSpec.default).eyeW
    val atStart = eyeW(engine)

    engine.handleEvent(RotationProjectionParameters(0, 0, 0, eyeW = Some(65f)))
    engine.eyeWSteps shouldBe 1
    val scrolled = eyeW(engine)
    scrolled should be > atStart

    engine.adopt(tesseracts)
    eyeW(engine) shouldBe scrolled

  private final class InteractiveRebuildFixture(
    held: OptiXRenderer, initial: List[ObjectSpec] = List(ObjectSpec("sphere"))
  ) extends InteractiveEngine(
      OptiXEngineConfig.Testing.copy(scene = SceneConfig.multiObject(initial))):
    override protected val rendererWrapper: OptiXRendererWrapper = wrapperAround(held)

    def adopt(specs: List[ObjectSpec]): Unit =
      applyReloaded(SceneConverter.SceneConfigs(
        scene = SceneConfig.multiObject(specs),
        camera = menger.config.CameraConfig.Default,
        lights = List.empty,
        caustics = caustics
      ))
