package menger.optix

import java.util.concurrent.Executors
import java.util.concurrent.ThreadFactory
import java.util.concurrent.TimeUnit

import scala.concurrent.duration._
import scala.util.Try
import scala.util.Using

import com.typesafe.scalalogging.LazyLogging
import menger.common.ImageSize

/** Compiles the OptiX shaders before a window opens (menger#146).
  *
  * The pipeline is built by the first render, not by `initialize`, and a cold compile takes
  * 34-40 s (menger#133). Done on the window's GL thread it freezes the window: the desktop
  * declares it "not responding" and its dialog takes the input focus. Rendering one tiny frame
  * with a throwaway renderer first fills OptiX's disk cache -- the module's compile options
  * never change, so the PTX is compiled once for every scene -- and the window's own first
  * render then loads the module from that cache instead of compiling it.
  *
  * A warm cache makes this a matter of a second or two, so nothing is said about it; the notice
  * is printed only when the render is still running after `SlowCompileDelay`. */
object OptiXWarmUp extends LazyLogging:

  /** How long the throwaway render may run before the user is told it is a compile. */
  val SlowCompileDelay: FiniteDuration = 3.seconds

  val ColdCompileNotice: String =
    "compiling the OptiX shaders (first run with this cache, about 35 s)..."

  private val WarmUpImage = ImageSize(1, 1)

  /** Renders one frame with a renderer of its own and disposes it. A failure is logged, not
    * raised: the window's engine meets the same failure on its own renderer and reports it with
    * the engine's context. `notice` is where the slow-compile line goes (the terminal). */
  def run(
    notice: String => Unit,
    newWrapper: () => OptiXRendererWrapper = () => OptiXRendererWrapper(),
    noticeDelay: FiniteDuration = SlowCompileDelay
  ): Unit =
    val scheduler = Executors.newSingleThreadScheduledExecutor(daemonThread)
    val slowCompileNotice = scheduler.schedule(
      new Runnable { override def run(): Unit = notice(ColdCompileNotice) },
      noticeDelay.toMillis,
      TimeUnit.MILLISECONDS
    )
    try
      Try(Using.resource(newWrapper())(renderOnce)).failed.foreach: e =>
        logger.warn(s"OptiX warm-up failed, the first frame will compile instead: ${e.getMessage}")
    finally
      val _ = slowCompileNotice.cancel(false)
      val _ = scheduler.shutdownNow()

  private def renderOnce(wrapper: OptiXRendererWrapper): Unit =
    if wrapper.renderScene(WarmUpImage).isEmpty then
      logger.warn("OptiX warm-up rendered no frame, the first frame will compile instead")

  // A daemon thread: a warm-up that is abandoned must not keep the JVM alive.
  private val daemonThread: ThreadFactory = (task: Runnable) =>
    val thread = new Thread(task, "optix-warm-up-notice")
    thread.setDaemon(true)
    thread
