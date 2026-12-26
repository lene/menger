package menger.optix

import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicReference

import scala.jdk.OptionConverters._
import scala.util.Failure
import scala.util.Try

import com.typesafe.scalalogging.LazyLogging
import io.github.lene.optix._
import menger.common.ImageSize
import menger.failure.Fail
import menger.geometry.MengerRenderer

class OptiXRendererWrapper(maxInstances: Int = 64) extends LazyLogging with AutoCloseable:

  private val _rendererRef = new AtomicReference[Option[OptiXRenderer]](None)
  private val _hasRendered = new AtomicBoolean(false)

  /** Whether a frame has been rendered: the first render allocates buffers (caustics, denoiser)
    * that are not in the device's free memory before it. A renderer re-created by `reinitialize`
    * counts as rendered until its own first render, so the next check is optimistic by those
    * buffers (see `VramBudget`). */
  def hasRendered: Boolean = _hasRendered.get()

  /** The device's free memory (`cudaMemGetInfo`), None while there is no renderer yet (asking
    * would create one) or when the query fails; callers fall back to a fixed budget then. */
  def freeGpuMemoryBytes: Option[Long] =
    _rendererRef.get().flatMap { r =>
      Try(r.freeGpuMemoryBytes()).toEither.left.map(e =>
        logger.warn(s"Cannot query the free GPU memory: ${e.getMessage}")).toOption
    }

  def renderer: OptiXRenderer =
    _rendererRef.get() match
      case Some(r) => r
      case None =>
        val r = initializeRenderer
        _rendererRef.set(Some(r))
        r

  protected def initializeRenderer: OptiXRenderer =
    if !OptiXRenderer.isLibraryLoaded then
      val msg = "OptiX native library failed to load"
      logger.error(msg)
      Fail.environment(msg)
    if !MengerRenderer.isLibraryLoaded then
      val msg = "Menger native library failed to load"
      logger.error(msg)
      Fail.environment(msg)

    val r = newRenderer
    // Throws OptiXNotAvailableException on failure - caught by Main. The renderer is not stored
    // then, so nothing else would ever dispose its native state.
    Try {
      r.initialize(maxInstances)
      r.ensureAvailable()
    }.recoverWith { case failure =>
      val _ = Try(r.dispose())
      Failure(failure)
    }.get

  protected def newRenderer: OptiXRenderer = MengerRenderer()

  /** Renders a frame. `None` on failure — a failed render must not masquerade as a valid
    * (empty) frame. Robust to both the current pinned optix-jni (returns null on failure) and
    * the post-Sprint-35 optix-jni (throws): both map to `None`, and callers keep the last frame
    * / retry rather than displaying garbage. A sticky CUDA error is the exception: the context
    * is dead for the rest of the process, so retrying only repeats the failure every frame —
    * it is raised as a fatal error instead. */
  def renderScene(size: ImageSize): Option[Array[Byte]] =
    logger.debug(s"[OptiXRendererWrapper] renderScene: rendering at ${size.width}x${size.height}")
    try
      val bytes = Option(renderer.render(size)).filter(_.nonEmpty)
      if bytes.isEmpty then logger.error("OptiX rendering failed - renderer returned null/empty")
      else _hasRendered.set(true)
      bytes
    catch
      // optix-jni 0.5.0 throws this for every sticky CUDA error (optix-jni#73); menger matched
      // the error codes in the message text before.
      case e: OptiXContextLostException =>
        Fail.environment(
          s"OptiX rendering hit an unrecoverable CUDA error: ${e.getMessage}",
          "Restart the application",
          Some(e)
        )
      case e: Exception =>
        logger.error(s"OptiX rendering failed: ${e.getMessage}", e)
        None

  def renderSceneWithStats(size: ImageSize): Option[RenderResult] =
    val result = renderer.renderWithStats(size).toScala
    if result.isDefined then _hasRendered.set(true)
    result

  def dispose(): Unit =
    _rendererRef.get().foreach { r =>
      logger.debug("Disposing OptiX renderer")
      r.dispose()
    }

  override def close(): Unit = dispose()
