package menger.engines

import java.util.concurrent.atomic.AtomicInteger

import scala.language.implicitConversions
import scala.util.Try

import io.github.lene.optix.InstanceId
import io.github.lene.optix.OptiXRenderer
import menger.common.CausticsConfig
import menger.common.ImageSize
import menger.common.ProfilingConfig
import menger.config.AnimationSpecificationSequence
import menger.config.CausticsSettings
import menger.config.OptiXEngineConfig
import menger.config.SceneConfig
import menger.failure.Fail
import menger.optix.OptiXRendererWrapper
import menger.spec.ObjectSpec
import org.scalamock.scalatest.MockFactory
import org.scalatest.flatspec.AnyFlatSpec
import org.scalatest.matchers.should.Matchers

/** menger#139: every engine sets again what a builder's `renderer.reinitialize` drops, through
  * the one `ReinitRestore`. The CLI animation did not at all, and the interactive window did it
  * with a list of its own. The mocked renderer's capacity grows while the scene is built, which
  * is what a builder that reinitializes leaves behind. */
class RestoreAcrossEnginesSuite extends AnyFlatSpec with Matchers with MockFactory:

  given ProfilingConfig = ProfilingConfig.disabled

  private val StartCapacity = 64
  private val GrownCapacity = 512
  private val FreeMemory = 24L * 1024 * 1024 * 1024
  private val caustics = CausticsSettings(CausticsConfig(enabled = true), intensity = 5f)
  private val sphere = List(ObjectSpec("sphere"))

  // A renderer whose first sphere grows its capacity, as a builder's reinitialize does.
  // A grow that fails leaves it dead, with capacity 0 (`OptiXRenderer.reinitialize`).
  private def renderer(
    growsWhenBuilt: Boolean, diesWhenBuilt: Boolean = false
  ): (OptiXRenderer, AtomicInteger) =
    val capacity = AtomicInteger(StartCapacity)
    val renderer = mock[OptiXRenderer]
    (() => renderer.maxInstances).expects().onCall(() => capacity.get).anyNumberOfTimes()
    (renderer.clearAllInstances _).expects().once()
    (renderer.addSphereInstance(_: Array[Float], _: menger.common.Material)).expects(*, *)
      .onCall { (_, _) =>
        if growsWhenBuilt then capacity.set(GrownCapacity)
        if diesWhenBuilt then
          capacity.set(0)
          Fail.environment("renderer could not be recreated")
        InstanceId(0)
      }.once()
    (renderer.setObjectFrame _).expects(*, *).anyNumberOfTimes()
    (() => renderer.freeGpuMemoryBytes()).expects().returning(FreeMemory).anyNumberOfTimes()
    (renderer.setDenoisingEnabled _).expects(false).anyNumberOfTimes()
    (renderer.setLight _).expects(*, *).anyNumberOfTimes()
    (renderer.setCamera _).expects(*, *, *, *).anyNumberOfTimes()
    (renderer.updateImageDimensions(_: ImageSize)).expects(*).anyNumberOfTimes()
    (renderer, capacity)

  private def wrapperAround(held: OptiXRenderer): OptiXRendererWrapper =
    new OptiXRendererWrapper(StartCapacity):
      override protected def initializeRenderer: OptiXRenderer = held

  private final class CliUnderTest(held: OptiXRenderer) extends CliAnimationEngine(
    OptiXEngineConfig.Testing.copy(
      scene = SceneConfig.multiObject(sphere), caustics = caustics),
    AnimationSpecificationSequence(List("frames=2:rot-x-w=0-10")),
    None
  ):
    override protected val rendererWrapper: OptiXRendererWrapper = wrapperAround(held)

  "CliAnimationEngine.prepareFrame" should
    "set the settings and caustics again after a builder grew the renderer" in:
    val (held, _) = renderer(growsWhenBuilt = true)
    (held.setRenderConfig _).expects(*).once()
    (held.setCausticsConfig _).expects(caustics.config).once()
    (held.setCausticsIntensity _).expects(5f).once()

    CliUnderTest(held).prepareFrame(0, ImageSize(2, 2))

  it should "leave them alone when the renderer was not reinitialized" in:
    val (held, _) = renderer(growsWhenBuilt = false)
    (held.setRenderConfig _).expects(*).never()
    (held.setCausticsConfig _).expects(*).never()
    (held.setCausticsIntensity _).expects(*).never()

    CliUnderTest(held).prepareFrame(0, ImageSize(2, 2))

  // menger#138: the renderer a failed grow left dead has nothing to set again.
  it should "set nothing on a renderer that a failed grow left dead" in:
    val (held, _) = renderer(growsWhenBuilt = false, diesWhenBuilt = true)
    (held.setRenderConfig _).expects(*).never()
    (held.setCausticsConfig _).expects(*).never()
    (held.setCausticsIntensity _).expects(*).never()

    Try(CliUnderTest(held).prepareFrame(0, ImageSize(2, 2))).failed.get.getMessage should
      include("could not be recreated")

  private final class InteractiveUnderTest(held: OptiXRenderer) extends InteractiveEngine(
    OptiXEngineConfig.Testing.copy(
      scene = SceneConfig.multiObject(sphere), caustics = caustics)):
    override protected val rendererWrapper: OptiXRendererWrapper = wrapperAround(held)

  // A live reload brings new settings: they are set though the renderer was not reinitialized.
  "InteractiveEngine.rebuildScene" should "set the settings and caustics of a reload" in:
    val (held, _) = renderer(growsWhenBuilt = false)
    (held.setRenderConfig _).expects(*).once()
    (held.setCausticsConfig _).expects(caustics.config).once()
    (held.setCausticsIntensity _).expects(5f).once()

    InteractiveUnderTest(held).rebuildScene(settingsChanged = true).isSuccess shouldBe true

  it should "set them again after a builder grew the renderer, in a rotation's rebuild too" in:
    val (held, _) = renderer(growsWhenBuilt = true)
    (held.setRenderConfig _).expects(*).once()
    (held.setCausticsConfig _).expects(caustics.config).once()
    (held.setCausticsIntensity _).expects(5f).once()

    InteractiveUnderTest(held).rebuildScene(settingsChanged = false).isSuccess shouldBe true

  it should "leave them alone in a rotation's rebuild that did not reinitialize" in:
    val (held, _) = renderer(growsWhenBuilt = false)
    (held.setRenderConfig _).expects(*).never()
    (held.setCausticsConfig _).expects(*).never()
    (held.setCausticsIntensity _).expects(*).never()

    InteractiveUnderTest(held).rebuildScene(settingsChanged = false).isSuccess shouldBe true
