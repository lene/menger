package menger.engines

import java.io.File
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicReference

import scala.util.Try

import com.typesafe.scalalogging.LazyLogging
import menger.dsl.LoadedScene
import menger.scene.LoadError
import menger.scene.SceneFileWatcher
import menger.scene.SceneLoader
import menger.spec.ObjectSpec

/** The live reload both windows share (review 2026-10-14, menger#101: it existed twice and
  * the two copies already behaved differently). Watches the scene file, loads it with the total
  * loader, and checks the new scene before anything of the current one is torn down. The
  * window's life-cycle lines below are the ones the scene agent reads -- one wording for both
  * windows (the preview's "keeping the current one" never matched). */
trait LiveReload extends LazyLogging:
  self: BaseEngine =>

  private val fileWatcher = new AtomicReference[Option[SceneFileWatcher]](None)

  /** The scene file the window watches, when it was started on one: its events go next to it.
    * Known before `create()`, so a startup failure is reported too. */
  protected def eventsFor: Option[File]

  private lazy val events: Option[WindowEvents] =
    eventsFor.map(f => WindowEvents(WindowEvents.pathFor(f), WindowEvents.stdoutRequested()))

  private def emit(
    kind: WindowEvents.Kind, detail: String, sceneSha256: String = "",
    firstFrameFollows: Boolean = false
  ): Unit = events.foreach(_.emit(kind, detail, sceneSha256, firstFrameFollows))

  private val firstFrameReported = new AtomicBoolean(false)

  /** Starts watching `file`; `onLoaded` runs on the watcher's thread with the loader's result and
    * the hex SHA-256 of the source it was compiled from, which the reload's events carry. */
  protected def watchSceneFile(
    file: File
  )(onLoaded: (Either[LoadError, LoadedScene], String) => Unit): Unit =
    val watcher = new SceneFileWatcher(file)(() =>
      LiveReload.loadingSource(file)(SceneLoader.load(file.getPath)) match
        case Some((loaded, sha)) => onLoaded(loaded, sha)
        case None => logger.info(s"${file.getPath} changed while it was loaded; reloading again")
    )
    fileWatcher.set(Some(watcher))
    logger.info(s"Watching scene file for live reload: ${file.getPath} (${HeapUsage.describe()})")
    // `up` is the watcher starting, before any frame is drawn: `first_frame` follows it.
    emit(WindowEvents.Kind.Up, "", firstFrameFollows = true)

  /** The first frame is on screen (msa#64: it can take a minute, the OptiX cold start, and the
    * window says nothing in between). Reported once per window, whichever engine draws it. */
  protected def firstFrameDrawn(): Unit =
    if firstFrameReported.compareAndSet(false, true) then
      logger.info(s"First frame drawn (${HeapUsage.describe()})")
      emit(WindowEvents.Kind.FirstFrame, "")

  /** The first scene could not be built: the window exits non-zero after this. */
  protected def startupFailed(cause: Throwable): Unit =
    emit(WindowEvents.Kind.StartupFailed, SceneFailure.of(cause).describe)

  /** A frame (or a rebuild) failed to build; the window keeps showing the last good one. */
  protected def frameFailed(context: String, cause: Throwable): Unit =
    val line = FrameBuildFailure.message(context, cause)
    logger.error(line, cause)
    emit(WindowEvents.Kind.FrameFailed, line.stripPrefix(FrameBuildFailure.Marker + " "))

  protected def stopWatchingSceneFile(): Unit = fileWatcher.get().foreach(_.close())

  /** Everything that can refuse `specs` without touching the renderer: the scene budget and
    * the builders' own checks, for a scene of `accumulation` frames per image (the candidate's:
    * the engine still holds the previous scene's). A reload that fails here leaves the current
    * scene untouched. */
  protected def precheck(specs: List[ObjectSpec], accumulation: Int): Try[Unit] =
    withinBudget(specs, accumulation).flatMap { _ =>
      BuildPrecheck.problems(specs)(using profilingConfig) match
        case Nil      => scala.util.Success(())
        case problems => scala.util.Failure(IllegalArgumentException(problems.mkString("; ")))
    }

  /** The window's title note about the last reload, `None` when there is nothing to say. Called
    * on the watcher's thread or the GL thread: an implementation posts to the GL thread. */
  protected def showReloadNote(note: Option[String]): Unit

  protected def reloaded(what: String, detail: String, sceneSha256: String): Unit =
    logger.info(s"Reloaded $what from file ($detail; ${HeapUsage.describe()})")
    emit(WindowEvents.Kind.Reloaded, detail, sceneSha256)
    showReloadNote(None)

  /** A frame took long enough to look frozen (usability review 2026-10, session 5, F125). */
  protected def frameSlow(detail: String): Unit =
    logger.info(s"Slow frame: $detail")
    emit(WindowEvents.Kind.FrameSlow, detail)

  protected def reloadFailed(file: File, failure: SceneFailure, sceneSha256: String): Unit =
    logger.warn(s"Failed to reload ${file.getPath}, keeping the current scene: ${failure.describe}")
    emit(WindowEvents.Kind.ReloadFailed, failure.describe, sceneSha256)
    showReloadNote(Some(ReloadNote.failed(failure)))

  protected def kindChanged(file: File, toAnimated: Boolean, sceneSha256: String): Unit =
    val (now, window) = if toAnimated then ("an animated", "this static window")
                        else ("a static", "this animated window")
    val message = s"${file.getPath} changed to $now scene, which $window cannot show -- " +
      "restart the window to pick it up"
    logger.warn(message)
    emit(WindowEvents.Kind.KindChanged, message, sceneSha256)
    showReloadNote(Some(ReloadNote.kindChanged(toAnimated)))

object LiveReload:

  /** `load`, and the hex SHA-256 of `file` as it was read before. The hash is of the source
    * `load` compiled only if the file did not change meanwhile: if it did, nothing (the change
    * has its own reload coming), so an event never names a version the window did not show. */
  def loadingSource[A](file: File)(load: => A): Option[(A, String)] =
    val before = WindowEvents.sha256Of(file)
    val loaded = load
    Option.when(WindowEvents.sha256Of(file) == before)((loaded, before))

/** The JVM heap in the window's log: a window the kernel kills writes nothing itself (usability
  * review 2026-10, session 5, F113, menger#130), so the last line before it says how full the
  * heap was. */
object HeapUsage:
  private val BytesPerGib = 1024.0 * 1024.0 * 1024.0

  def describe(runtime: Runtime = Runtime.getRuntime): String =
    val used = (runtime.totalMemory() - runtime.freeMemory()) / BytesPerGib
    f"heap $used%.1f of ${runtime.maxMemory() / BytesPerGib}%.1f GiB"
