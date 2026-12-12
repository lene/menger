package menger.engines

import scala.collection.mutable.ListBuffer
import scala.util.Success
import scala.util.Try

import io.github.lene.optix.OptiXRenderer
import menger.common.ImageSize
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
import menger.failure.Fail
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

  private def animationEngine(held: OptiXRenderer = renderer()): AnimationEngine =
    new AnimationEngine(
      sceneFunction = _ => aScene,
      animConfig = TAnimationConfig(startT = 0f, endT = 1f, frames = 2, savePattern = "f-%d.png"),
      executionConfig = ExecutionConfig(),
      renderConfig = RenderConfig.Default,
      causticsSettings = caustics
    ):
      override protected val rendererWrapper: OptiXRendererWrapper = wrapperAround(held)

  "WithAnimation.updateFrameGeometry" should
    "leave the scene alone and fail the frame when it is over budget" in:
    val configs = SceneConverter.convert(aScene, caustics)

    val result = animationEngine().updateFrameGeometry(configs, overBudget, renderer(), 0.5f)

    result.failed.get.getMessage should include("scene over budget")

  // An export saves every frame it renders: a frame over budget is not rendered with the
  // previous frame's geometry under the new camera.
  "WithAnimation.prepareFrame" should "fail a frame that is over budget, for the export to skip" in:
    val over = Scene(Camera.Default, List(Sphere()))
    val configs = SceneConverter.convert(over, caustics).copy(
      scene = SceneConfig.multiObject(overBudget))
    val engine = animationEngine(stub[OptiXRenderer])

    Try(engine.prepareFrame(configs, 0.5f, ImageSize(2, 2))).failed.get.getMessage should
      include("scene over budget")

  // menger#138: when the restore after a rebuild throws, the geometry the renderer holds is
  // unknown: the frame after it rebuilds, though it equals the one before.
  it should "rebuild again a frame equal to the last good one after a restore that threw" in:
    val calls = ListBuffer.empty[Int]
    val engine = new AnimationEngine(
      sceneFunction = _ => aScene,
      animConfig = TAnimationConfig(startT = 0f, endT = 1f, frames = 2, savePattern = "f-%d.png"),
      executionConfig = ExecutionConfig(),
      renderConfig = RenderConfig.Default,
      causticsSettings = caustics
    ):
      override protected val rendererWrapper: OptiXRendererWrapper =
        wrapperAround(stub[OptiXRenderer])
      override private[engines] def updateFrameGeometry(
        configs: SceneConverter.SceneConfigs, newSpecs: List[ObjectSpec],
        renderer: OptiXRenderer, t: Float
      ): Try[Unit] =
        calls += newSpecs.size
        if newSpecs.size == 2 then Fail.internal("restore failed") else Success(())
    val one = SceneConverter.convert(aScene, caustics)
    val two = one.copy(scene = SceneConfig.multiObject(overBudget))
    val size = ImageSize(2, 2)

    engine.prepareFrame(one, 0f, size)
    Try(engine.prepareFrame(two, 0.5f, size)).isFailure shouldBe true
    engine.prepareFrame(one, 1f, size)

    calls.toList shouldBe List(1, 2, 1)

  "InteractiveEngine.rebuildScene" should
    "leave the scene alone when the rebuild is over budget" in:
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
  // to the file's new specs again, as its rotation is. The rebuild of the event succeeds
  // without a renderer.
  private val tesseracts =
    List.fill(2)(ObjectSpec(objectType = "tesseract-sponge", level = Some(5f)))
  private val eyeW = (e: InteractiveRebuildFixture) =>
    e.shownSpecs.get.head.projection4D.getOrElse(Projection4DSpec.default).eyeW
  private val eyeWEvent = RotationProjectionParameters(0, 0, 0, eyeW = Some(65f))

  "InteractiveEngine.handleEvent" should "record a Shift+scroll step, which a reload keeps" in:
    val engine = InteractiveRebuildFixture(renderer(), tesseracts, rebuilds = Some(Success(())))
    val atStart = eyeW(engine)

    engine.handleEvent(eyeWEvent)
    engine.eyeWSteps shouldBe 1
    val scrolled = eyeW(engine)
    scrolled should be > atStart

    engine.adopt(tesseracts)
    eyeW(engine) shouldBe scrolled

  // menger#138: what a refused rebuild did not draw is not what the window shows: the view, the
  // offset and the cross stay as they were, and the next event starts from them. These scenes
  // are over budget, so the rebuild is refused before it touches the renderer.
  it should "keep the view and the offset when the rebuild is refused" in:
    val engine = InteractiveRebuildFixture(renderer(), tesseracts)
    val before = engine.shownSpecs

    engine.handleEvent(eyeWEvent)

    engine.shownSpecs shouldBe before
    engine.eyeWSteps shouldBe 0

  "InteractiveEngine.toggleCross" should "keep the cross as it was when the rebuild is refused" in:
    val engine = InteractiveRebuildFixture(renderer(), tesseracts)
    val before = engine.crossShown

    engine.toggleCross()

    engine.crossShown shouldBe before

  it should "toggle the cross when the rebuild succeeds" in:
    val engine = InteractiveRebuildFixture(renderer(), tesseracts, rebuilds = Some(Success(())))
    val before = engine.crossShown

    engine.toggleCross()

    engine.crossShown shouldBe !before

  private final class InteractiveRebuildFixture(
    held: OptiXRenderer,
    initial: List[ObjectSpec] = List(ObjectSpec("sphere")),
    rebuilds: Option[Try[Unit]] = None
  ) extends InteractiveEngine(
      OptiXEngineConfig.Testing.copy(scene = SceneConfig.multiObject(initial))):
    override protected val rendererWrapper: OptiXRendererWrapper = wrapperAround(held)

    override private[engines] def rebuildScene(
      settingsChanged: Boolean, specs: Option[List[ObjectSpec]], cross: Boolean
    ): Try[Unit] =
      rebuilds.getOrElse(super.rebuildScene(settingsChanged, specs, cross))

    def adopt(specs: List[ObjectSpec]): Unit =
      applyReloaded(SceneConverter.SceneConfigs(
        scene = SceneConfig.multiObject(specs),
        camera = menger.config.CameraConfig.Default,
        lights = List.empty,
        caustics = caustics
      ))
