package menger.optix

import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit

import scala.collection.mutable.ListBuffer
import scala.concurrent.duration._

import io.github.lene.optix.OptiXContextLostException
import io.github.lene.optix.OptiXRenderer
import menger.common.ImageSize
import menger.failure.Fail
import org.scalamock.scalatest.MockFactory
import org.scalatest.flatspec.AnyFlatSpec
import org.scalatest.matchers.should.Matchers

class OptiXWarmUpSuite extends AnyFlatSpec with Matchers with MockFactory:

  private val LongDelay = 1.hour
  private val ShortDelay = 10.millis
  private val WaitSeconds = 10L
  private val window = ImageSize(800, 600)
  private val tiny = ImageSize(1, 1)

  private def wrapperRendering(injected: OptiXRenderer): () => OptiXRendererWrapper = () =>
    new OptiXRendererWrapper:
      override protected def initializeRenderer: OptiXRenderer = injected

  private def warmUp(
    renderer: OptiXRenderer,
    notice: String => Unit = _ => (),
    denoise: Boolean = false,
    delay: FiniteDuration = LongDelay,
    registerGeometry: OptiXRenderer => Unit = _ => ()
  ): Unit =
    OptiXWarmUp.run(denoise, window, notice, wrapperRendering(renderer), delay, registerGeometry)

  "run" should "render one frame with a renderer of its own, then dispose it" in:
    val renderer = mock[OptiXRenderer]
    (renderer.render(_: ImageSize)).expects(tiny).returning(Array[Byte](1)).once()
    (renderer.dispose _).expects().once()
    warmUp(renderer)

  it should "register the 4D geometry types before it renders" in:
    val renderer = mock[OptiXRenderer]
    val steps = ListBuffer.empty[String]
    (renderer.render(_: ImageSize)).expects(*).onCall { (_: ImageSize) =>
      steps += "render"
      Array[Byte](1)
    }.once()
    (renderer.dispose _).expects().once()
    warmUp(renderer, registerGeometry = _ => steps += "register")
    steps.toList shouldBe List("register", "render")

  it should "denoise at the window's size when the window will denoise" in:
    val renderer = mock[OptiXRenderer]
    (renderer.setDenoisingEnabled _).expects(true).once()
    (renderer.render(_: ImageSize)).expects(window).returning(Array[Byte](1)).once()
    (renderer.dispose _).expects().once()
    warmUp(renderer, denoise = true)

  it should "stay quiet when the render finishes before the notice delay" in:
    val renderer = mock[OptiXRenderer]
    (renderer.render(_: ImageSize)).expects(*).returning(Array[Byte](1)).once()
    (renderer.dispose _).expects().once()
    val notices = ListBuffer.empty[String]
    warmUp(renderer, notice = notices += _)
    notices shouldBe empty

  it should "tell the user about the compile when the render outlasts the notice delay" in:
    val renderer = mock[OptiXRenderer]
    val noticed = CountDownLatch(1)
    val notices = ListBuffer.empty[String]
    (renderer.render(_: ImageSize)).expects(*).onCall { (_: ImageSize) =>
      // the render keeps running until the notice has been printed
      noticed.await(WaitSeconds, TimeUnit.SECONDS) shouldBe true
      Array[Byte](1)
    }.once()
    (renderer.dispose _).expects().once()
    warmUp(
      renderer,
      notice = line => { notices.synchronized(notices += line); noticed.countDown() },
      delay = ShortDelay
    )
    notices.toList shouldBe List(OptiXWarmUp.ColdCompileNotice)

  it should "not raise when the render yields no frame: the window's engine reports it itself" in:
    val renderer = mock[OptiXRenderer]
    (renderer.render(_: ImageSize)).expects(*).throwing(new RuntimeException("no GPU")).once()
    (renderer.dispose _).expects().once()
    noException should be thrownBy warmUp(renderer)

  // The wrapper does not swallow a lost CUDA context: it arrives at the warm-up's own handler.
  it should "not raise when the wrapper raises, and still dispose the renderer" in:
    val renderer = mock[OptiXRenderer]
    (renderer.render(_: ImageSize)).expects(*)
      .throwing(new OptiXContextLostException("illegal memory access (700)")).once()
    (renderer.dispose _).expects().once()
    noException should be thrownBy warmUp(renderer)

  it should "not raise when registering the geometry fails" in:
    val renderer = mock[OptiXRenderer]
    (renderer.dispose _).expects().once()
    noException should be thrownBy
      warmUp(renderer, registerGeometry = _ => Fail.internal("no ptx"))

  "frameSize" should "be the window's size when denoising and a single pixel otherwise" in:
    OptiXWarmUp.frameSize(denoise = true, window) shouldBe window
    OptiXWarmUp.frameSize(denoise = false, window) shouldBe tiny
