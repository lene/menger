package menger.optix

import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit

import scala.collection.mutable.ListBuffer
import scala.concurrent.duration._

import io.github.lene.optix.OptiXRenderer
import menger.common.ImageSize
import org.scalamock.scalatest.MockFactory
import org.scalatest.flatspec.AnyFlatSpec
import org.scalatest.matchers.should.Matchers

class OptiXWarmUpSuite extends AnyFlatSpec with Matchers with MockFactory:

  private val LongDelay = 1.hour
  private val ShortDelay = 10.millis
  private val WaitSeconds = 10L

  private def wrapperRendering(injected: OptiXRenderer): () => OptiXRendererWrapper = () =>
    new OptiXRendererWrapper:
      override protected def initializeRenderer: OptiXRenderer = injected

  "run" should "render one frame with a renderer of its own, then dispose it" in:
    val renderer = mock[OptiXRenderer]
    (renderer.render(_: ImageSize)).expects(*).returning(Array[Byte](1)).once()
    (renderer.dispose _).expects().once()
    OptiXWarmUp.run(_ => (), wrapperRendering(renderer), LongDelay)

  it should "stay quiet when the render finishes before the notice delay" in:
    val renderer = mock[OptiXRenderer]
    (renderer.render(_: ImageSize)).expects(*).returning(Array[Byte](1)).once()
    (renderer.dispose _).expects().once()
    val notices = ListBuffer.empty[String]
    OptiXWarmUp.run(notices += _, wrapperRendering(renderer), LongDelay)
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
    OptiXWarmUp.run(
      notice = line => { notices.synchronized(notices += line); noticed.countDown() },
      newWrapper = wrapperRendering(renderer),
      noticeDelay = ShortDelay
    )
    notices.toList shouldBe List(OptiXWarmUp.ColdCompileNotice)

  it should "not raise when the render fails: the window's engine reports it itself" in:
    val renderer = mock[OptiXRenderer]
    (renderer.render(_: ImageSize)).expects(*).throwing(new RuntimeException("no GPU")).once()
    (renderer.dispose _).expects().once()
    OptiXWarmUp.run(_ => (), wrapperRendering(renderer), LongDelay)
