package menger.engines

import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger
import java.util.concurrent.atomic.AtomicReference

import scala.util.Failure
import scala.util.Try

import com.badlogic.gdx.graphics.GL20
import com.typesafe.scalalogging.LazyLogging
import menger.common.ImageSize
import menger.common.RenderConfig
import menger.config.CausticsSettings
import menger.config.TAnimationConfig
import menger.dsl.Scene
import menger.input.GdxRuntime

trait WithPreview extends RenderEngine with LazyLogging:
  self: BaseEngine =>

  protected def sceneFunction: Float => Scene
  protected def previewConfig: TAnimationConfig
  protected def renderConfig: RenderConfig
  protected def causticsSettings: CausticsSettings
  protected def firstFrameConfigs: SceneConverter.SceneConfigs
  protected def windowTitle: String = GdxRuntime.DefaultWindowTitle

  /** Real-time looping playback, for a scene that declares its `duration`: t follows the wall
    * clock through [startT, endT) and wraps around, instead of advancing one tStep per
    * rendered frame. Starts playing immediately. */
  protected def realtime: Boolean = false

  /** Every-frame looping playback (`--playback every-frame`, usability review 2026-10, session 4,
    * F95): every frame is rendered, scene time advances one `1 / EveryFrameRate` step per frame
    * but never faster than real time, and the loop restarts at the end. Starts playing. */
  protected def everyFrame: Boolean = false

  /** `--preview --loop` (menger#71, F95): the frame-by-frame playback restarts at the start
    * after the last frame instead of stopping there, and starts playing. The every-frame and
    * real-time playbacks always loop. */
  protected def loop: Boolean = false

  /** Seconds without input or reload after which a playing window pauses itself, so a window
    * left open does not hold the GPU (menger#75); 0 disables. */
  protected def idlePauseSeconds: Double = 600.0

  private def playingClockMode: Boolean = realtime || everyFrame

  private val lastActivityNanos = new java.util.concurrent.atomic.AtomicLong(System.nanoTime())
  private val idlePaused = new AtomicBoolean(false)
  private val skippedTotal = new AtomicReference[Double](0.0)

  /** Input or a reload happened: the window is not idle. */
  def noteActivity(): Unit =
    lastActivityNanos.set(System.nanoTime())

  /** The current time and whether the animation is playing, for the window state file. */
  protected def playback: (Float, Boolean) = (currentT.get().toFloat, isPlaying.get())

  /** The 4D rotation the user added in the window; applied to every frame's 4D objects. */
  protected def interactive4D: Interactive4DOffset = Interactive4DOffset.Zero

  // The playhead in Double: playing steps derive it from an integer frame index, and the
  // scene function takes it as a Float only at the call.
  private val currentT    = new AtomicReference[Double](0.0)
  private val isPlaying   = new AtomicBoolean(false)
  private val needsRender = new AtomicBoolean(true)
  private val playStartNanos = new AtomicReference[Long](0L)
  // The previous frame's 4D scene with its renderer handles, when it can be updated in place
  // (usability review 2026-09, session 2, F52: every frame used to rebuild the whole scene).
  private val tracked = TrackedStates[scene.TrackedMesh4D.State]()
  private def tracked4D = tracked.mesh
  // The same for an edge-rendered 4D scene: its cylinders move in place (menger#129).
  private def trackedEdges = tracked.edges
  // And for a 4D scene with edges on some objects only (session 6, menger#129).
  private def trackedMixed = tracked.mixed
  // Planes are instances, re-added only after a rebuild: a frame whose planes changed is rebuilt.
  private val lastPlanes = new AtomicReference[List[menger.config.PlaneConfig]](List.empty)
  // The geometry the renderer holds, after a frame that built it successfully (menger#86).
  private val lastGeometry = new AtomicReference[Option[FrameChange.Geometry]](None)
  // Frames whose scene failed to build -- the window then shows the previous frame, so say so
  // in the title (menger#54).
  private val failedFrames = new AtomicInteger(0)
  // The title's 4D view state (menger#131) and the time of a slow last frame (menger#133), so
  // the window itself says what Shift+drag changed and that it is still rendering.
  private val title4D = new AtomicReference[Option[String]](None)
  private val slowFrameNote = new AtomicReference[Option[String]](None)
  // While a frame is built and rendered: both block the window (menger#133).
  private val renderingNote = new AtomicReference[Option[String]](None)

  // A rejected live reload or a scene of the other kind, until the next good reload (menger#148).
  private val reloadNote = new AtomicReference[Option[String]](None)

  private def setTitleNote(note: AtomicReference[Option[String]], value: Option[String]): Unit =
    if note.getAndSet(value) != value then updateTitle()

  /** Shows the last reload's note in the title; GL thread only, as every title update. */
  protected def setReloadNote(note: Option[String]): Unit = setTitleNote(reloadNote, note)

  private def reportFailedFrame(t: Double, e: Throwable): Unit =
    failedFrames.incrementAndGet()
    onFrameFailed(s"t=$t", e)
    updateTitle()

  /** The first scene failed to build; a window with live reload also emits a window event. */
  protected def onStartupFailed(e: Throwable): Unit = ()

  /** Where a failed frame is reported; a window with live reload also emits a window event. */
  protected def onFrameFailed(context: String, e: Throwable): Unit =
    logger.error(FrameBuildFailure.message(context, e), e)

  /** Where a slow frame is reported; a window with live reload also emits a window event. */
  protected def onFrameSlow(detail: String): Unit = logger.info(s"Slow frame: $detail")

  // When a slow frame was last reported: a scene that is slow every frame says so every few
  // seconds, not every frame (usability review 2026-10, session 5, F125).
  private val lastSlowReportNanos = new AtomicReference[Option[Long]](None)

  private def reportIfSlow(t: Double, buildNanos: Long, renderNanos: Long): Unit =
    val now = System.nanoTime()
    if WithPreview.isSlow(buildNanos + renderNanos, lastSlowReportNanos.get(), now) then
      lastSlowReportNanos.set(Some(now))
      val seconds = (nanos: Long) => nanos / WithPreview.NanosPerSecond
      onFrameSlow(
        f"frame ${frameForT(t)}/${previewConfig.frames} (t=$t%.2f) took " +
          f"${seconds(buildNanos + renderNanos)}%.1f s: build ${seconds(buildNanos)}%.1f s, " +
          f"render ${seconds(renderNanos)}%.1f s; ${HeapUsage.describe()}"
      )

  /** `rebuild` with what a reinitialize in it drops set again (`BaseEngine.restoring`). An
    * env-map video is not played in the preview. */
  private[engines] def restoringAfter[A](
    renderer: io.github.lene.optix.OptiXRenderer,
    configs: SceneConverter.SceneConfigs
  )(rebuild: => A): A =
    restoring(renderer, ReinitRestore.Held.of(configs), frameSettingsFor(configs))(_ => ())(
      rebuild)

  private def startT: Double = previewConfig.startT.toDouble
  private def endT: Double = previewConfig.endT.toDouble

  private def tStep: Double =
    val range = endT - startT
    if previewConfig.frames > 1 then range / (previewConfig.frames - 1) else range

  def stepT(delta: Float): Unit =
    val clamped = clampT(currentT.get() + delta.toDouble)
    currentT.set(clamped)
    rebaseClock()
    updateTitle()
    needsRender.set(true)
    GdxRuntime.requestRendering()

  // The camera to render a frame with; the scene's own camera by default.
  protected def applyFrameCamera(
    renderer: io.github.lene.optix.OptiXRenderer,
    sceneCamera: menger.config.CameraConfig
  ): Unit =
    cameraState.applySceneCamera(renderer, sceneCamera)

  // Draws the current t again with whatever scene the engine now holds (a live reload).
  protected def requestRedraw(): Unit =
    needsRender.set(true)
    GdxRuntime.requestRendering()

  def jumpToStart(): Unit =
    currentT.set(startT)
    rebaseClock()
    updateTitle()
    needsRender.set(true)
    GdxRuntime.requestRendering()

  def jumpToEnd(): Unit =
    currentT.set(endT)
    rebaseClock()
    updateTitle()
    needsRender.set(true)
    GdxRuntime.requestRendering()

  def togglePlay(): Unit =
    val nowPlaying = !isPlaying.get()
    // Resuming real-time playback continues from the current t, not from the start.
    if nowPlaying && playingClockMode then
      playStartNanos.set(WithPreview.clockStartNanos(System.nanoTime(), currentT.get(), startT))
    isPlaying.set(nowPlaying)
    if nowPlaying then
      idlePaused.set(false)
      lastActivityNanos.set(System.nanoTime())
    GdxRuntime.setContinuousRendering(nowPlaying)
    if nowPlaying then GdxRuntime.requestRendering()

  // The clock modes read t off the wall clock: a t moved by a key step or a jump while playing
  // must move the clock with it, or the next tick throws it back (and counts the difference as
  // skipped scene time).
  private def rebaseClock(): Unit =
    if isPlaying.get() && playingClockMode then
      playStartNanos.set(WithPreview.clockStartNanos(System.nanoTime(), currentT.get(), startT))

  private def clampT(v: Double): Double = math.max(startT, math.min(endT, v))

  private def frameForT(t: Double): Int = WithPreview.frameIndexAt(t, startT, tStep)

  private def updateTitle(): Unit =
    val t     = currentT.get()
    val frame = frameForT(t)
    val failed = failedFrames.get()
    val failures = if failed > 0 then s" | $failed frame(s) failed to build" else ""
    val skipped = skippedTotal.get()
    val behind =
      if skipped > 0f then f" | behind real time: ${skipped}%.1f s skipped" else ""
    val idle = if idlePaused.get() then " | paused: idle (Space resumes)" else ""
    GdxRuntime.setWindowTitle(WindowTitle.preview(
      f"$windowTitle | t=$t%.3f | frame $frame/${previewConfig.frames}" + failures + behind + idle,
      reloadNote.get(), renderingNote.get(), slowFrameNote.get(), title4D.get()
    ))

  abstract override def create(): Unit =
    currentT.set(startT)
    val renderer = rendererWrapper.renderer
    sceneConfigurator.configureLights(renderer)
    sceneConfigurator.configureCamera(renderer)
    // Propagated, as in InteractiveEngine (F18): `GdxRuntime.exit()` here exited 0 and went on
    // configuring the renderer, so a scene that could not be built looked like a closed window
    // (review 2026-10-14, menger#100). Main reports it and exits non-zero.
    buildSceneFromConfigs(firstFrameConfigs, renderer).recoverWith { case e: Exception =>
      logger.error(s"Failed to create initial preview scene: ${e.getMessage}", e)
      onStartupFailed(e)
      scala.util.Failure(e)
    }.get
    renderer.setRenderConfig(renderConfig)
    CausticsSetup(renderer, firstFrameConfigs.caustics)
    configureOutputMode(renderer)
    PlaneConfigurer.configurePlanes(renderer, firstFrameConfigs.planes.toArray)
    // The sky and its lighting as the export renders them (menger#139); an env-map video is
    // not played in the preview.
    applyFirstSky(renderer, firstFrameConfigs.envMap)
    IblSetup.applySceneIBL(renderer, firstFrameConfigs)
    GdxRuntime.setContinuousRendering(false)
    updateTitle()
    if playingClockMode || loop then togglePlay()

  abstract override def render(): Unit =
    GdxRuntime.glClear(GL20.GL_COLOR_BUFFER_BIT | GL20.GL_DEPTH_BUFFER_BIT)
    val width  = GdxRuntime.width
    val height = GdxRuntime.height

    // Left alone for too long: pause like Space does, which stops the continuous rendering.
    if isPlaying.get() &&
        WithPreview.isIdle(System.nanoTime(), lastActivityNanos.get(), idlePauseSeconds)
    then
      logger.info(s"No input for ${idlePauseSeconds.toInt} s; pausing the animation")
      idlePaused.set(true)
      togglePlay()
      updateTitle()

    if isPlaying.get() && realtime then
      val elapsedSeconds = (System.nanoTime() - playStartNanos.get()) / WithPreview.NanosPerSecond
      // From the playhead, which every change of t (keys, jumps) updates: a time of its own
      // went stale after stepping and counted the jump as skipped scene time.
      val tick = WithPreview.realtimeTick(
        currentT.get(), skippedTotal.get(), elapsedSeconds, startT, endT
      )
      skippedTotal.set(tick.skippedTotal)
      currentT.set(tick.t)
      updateTitle()
      needsRender.set(true)
    else if isPlaying.get() && everyFrame then
      val elapsedSeconds = (System.nanoTime() - playStartNanos.get()) / WithPreview.NanosPerSecond
      WithPreview.nextEveryFrame(
        currentT.get(), tStep, elapsedSeconds, startT, endT
      ).foreach { (next, wrapped) =>
        currentT.set(next)
        if wrapped then playStartNanos.set(System.nanoTime())
        updateTitle()
        needsRender.set(true)
      }
    else if isPlaying.get() then
      val (next, finished) =
        WithPreview.nextStepped(currentT.get(), tStep, startT, endT, loop)
      currentT.set(next)
      if finished then togglePlay()
      updateTitle()
      needsRender.set(true)

    // A camera moved with the mouse asks the resources for a redraw, not this engine.
    val rebuildFrame = needsRender.getAndSet(false) || renderResources.needsRender
    if rebuildFrame && width > 0 && height > 0 then
      val t = currentT.get()
      setTitleNote(renderingNote,
        Some(WithPreview.renderingFrameNote(frameForT(t), previewConfig.frames)))
      val buildStart = System.nanoTime()
      // The conversion and everything that configures the renderer are in the Try with the scene
      // function: a frame that cannot be built keeps the window showing the previous one
      // (menger#138).
      val prepared = FrameRebuild.configsAt(sceneFunction, t.toFloat, causticsSettings)
        .flatMap(converted => Try(prepareFrame(converted, t, ImageSize(width, height))))
      prepared match
        case Failure(e) =>
          reportFailedFrame(t, e)
        case scala.util.Success(_) =>
          val renderStart = System.nanoTime()
          rendererWrapper.renderScene(ImageSize(width, height)) match
            case Some(rgbaBytes) => renderResources.renderToScreen(rgbaBytes, width, height)
            case None            => () // render failed (logged); skip this frame
          val renderEnd = System.nanoTime()
          reportIfSlow(t, renderStart - buildStart, renderEnd - renderStart)
          setTitleNote(slowFrameNote, WithPreview.slowFrameNote(renderEnd - buildStart))
      setTitleNote(renderingNote, None)
    // Paused or between key presses: the buffer was cleared above and nothing new was built, so
    // draw the last frame again instead of showing a black window (usability session 3, F68a).
    else if width > 0 && height > 0 then renderResources.redrawExisting(width, height)

  /** Brings the renderer to the frame `converted` describes: the rotation added in the window
    * (Shift+drag, session 4, F96) rides on every frame; the settings, the geometry, the lights
    * (a builder's reinitialize discards them, usability review 2026-09, F22, and an animated
    * scene's may move, F65), the planes, the background, the fog and the camera. */
  private[engines] def prepareFrame(
    converted: SceneConverter.SceneConfigs, t: Double, size: ImageSize
  ): Unit =
    val configs =
      if interactive4D.isZero then converted
      else converted.copy(scene = converted.scene.copy(
        objectSpecs = converted.scene.objectSpecs.map(interactive4D.applyTo)
      ))
    setTitleNote(title4D, Window4DState.describe(configs.scene.objectSpecs.getOrElse(Nil)))
    val renderer = rendererWrapper.renderer
    frameSettingsFor(configs).applyTo(renderer)
    val updated = restoringAfter(renderer, configs)(updateOrRebuild(configs, renderer, t))
    // Recorded only once the restore after the build has not thrown either (menger#138).
    updated.built.foreach(geometry => lastGeometry.set(Some(geometry)))
    val instancesCleared = updated.cleared
    sceneConfigurator.configureLights(renderer, configs.lights.toArray)
    // Planes are real IAS instances: re-add them only when the instances were cleared,
    // or one more is added every in-place frame until the table is full (F58).
    if instancesCleared then PlaneConfigurer.configurePlanes(renderer, configs.planes.toArray)
    configs.background.foreach(c => sceneConfigurator.setBackgroundColor(renderer, c))
    configs.fog.foreach(f => sceneConfigurator.setFog(renderer, f))
    applyFrameCamera(renderer, configs.camera)
    cameraState.updateCameraAspectRatio(renderer, size)

  /** A frame that differs from the previous one at most in 4D projection (and, for plain
    * meshes, fractional level and pose) is applied in place (TrackedMesh4D, TrackedEdges4D,
    * TrackedMixed4D); anything else, and any frame whose planes changed, is rebuilt, tracked
    * when the scene is 4D meshes only so the next frame can be updated in place again. A
    * frame with the same geometry as the last one built (only the view moved) touches nothing
    * (menger#86). A failure is reported as a failed frame. */
  private def updateOrRebuild(
    configs: SceneConverter.SceneConfigs,
    renderer: io.github.lene.optix.OptiXRenderer,
    t: Double
  ): WithPreview.Updated =
    val geometry = FrameChange.Geometry.of(configs)
    FrameChange.classify(lastGeometry.get, geometry) match
      case FrameChange.Unchanged => WithPreview.Updated(cleared = false, built = None)
      // `moveOrRebuild` moves what it tracks in place, and rebuilds the rest.
      case FrameChange.InPlace | FrameChange.Rebuild =>
        // Not the base for the next frame while it is being built: after a failure, the next
        // frame rebuilds even when its geometry is the same.
        lastGeometry.set(None)
        val (updated, instancesCleared) = moveOrRebuild(configs, renderer)
        updated.recover { case e: Exception => reportFailedFrame(t, e) }
        WithPreview.Updated(instancesCleared, updated.toOption.map(_ => geometry))

  private def moveOrRebuild(
    configs: SceneConverter.SceneConfigs,
    renderer: io.github.lene.optix.OptiXRenderer
  ): (Try[Unit], Boolean) =
    val specs = configs.scene.objectSpecs.getOrElse(List.empty)
    if lastPlanes.getAndSet(configs.planes) != configs.planes then
      tracked4D.set(None)
      trackedEdges.set(None)
      trackedMixed.set(None)
    val moved = movedInPlace(trackedEdges, scene.TrackedEdges4D.update(_, specs, renderer)) ||
      movedInPlace(trackedMixed, scene.TrackedMixed4D.update(_, specs, renderer))
    val (updated, instancesCleared) =
      tracked4D.get.filter(state => scene.TrackedMesh4D.canUpdateInPlace(state.specs, specs)) match
        case _ if moved => (scala.util.Success(()), false)
        // A failed move is a failed frame, and the stale state goes with it: the next frame
        // rebuilds instead of moving a half-moved scene again (menger#103).
        case Some(state) =>
          val inPlace = Try(scene.TrackedMesh4D.updateInPlace(state, specs, renderer))
          tracked4D.set(inPlace.toOption)
          (inPlace.map(_ => ()), false)
        // The budget first, before the current frame's instances go: the tracked 4D build
        // does not pass through `buildSceneFromConfigs`, which checks it (menger#80).
        case None =>
          val rebuilt = FrameRebuild.run(
            precheck = withinBudget(specs, configs.accumulationFrames),
            clear = clearSceneForgetting(renderer, tracked),
            build = building(specs, configs.accumulationFrames)(
              buildTracked(configs, specs, renderer)),
            configure = ()
          )
          (rebuilt.result, rebuilt.cleared)
    (updated, instancesCleared)

  private def buildTracked(
    configs: SceneConverter.SceneConfigs,
    specs: List[menger.spec.ObjectSpec],
    renderer: io.github.lene.optix.OptiXRenderer
  ): Try[Unit] =
    val maxInstances = computeEffectiveMaxInstances(_, specs)
    if scene.TrackedMesh4D.isTrackable(specs) then
      buildTrackedMeshes(tracked, specs, renderer)
    else if scene.TrackedEdges4D.isEdgeScene(specs) then
      scene.TrackedEdges4D.build(specs, renderer, textureDir, maxInstances)(using
        profilingConfig).map(trackedEdges.set)
    else if scene.TrackedMixed4D.isMixedScene(specs) then
      scene.TrackedMixed4D.build(specs, renderer, textureDir,
        requiredMaxInstancesFor(specs))(using profilingConfig).map(trackedMixed.set)
    else buildSceneFromConfigs(configs, renderer)

  /** Moves the tracked scene in place; false when there is none or it cannot take the frame.
    * A failed move leaves the scene half moved: the caller's rebuild replaces it. */
  private def movedInPlace[S](
    tracked: AtomicReference[Option[S]],
    move: S => Option[S]
  ): Boolean =
    val moved = tracked.get.flatMap(InPlaceMove.attempt(_)(move))
    moved.foreach(state => tracked.set(Some(state)))
    moved.isDefined

object WithPreview:
  /** What `updateOrRebuild` did: whether all instances were cleared, and the geometry the
    * renderer holds if the frame built. */
  private[engines] final case class Updated(
    cleared: Boolean, built: Option[FrameChange.Geometry]
  )

  val NanosPerSecond: Double = 1e9
  // A frame slower than this looks frozen in the window.
  val SlowFrameSeconds: Double = 1.0
  val SlowFrameReportIntervalSeconds: Double = 5.0

  /** A frame of `frameNanos` is reported at `now`: it is slow, and the last report is long
    * enough ago (or there is none). */
  def isSlow(frameNanos: Long, lastReportNanos: Option[Long], now: Long): Boolean =
    val sinceReport = (last: Long) => (now - last) / NanosPerSecond
    frameNanos / NanosPerSecond > SlowFrameSeconds &&
      lastReportNanos.forall(sinceReport(_) >= SlowFrameReportIntervalSeconds)

  /** The title note while a frame is built and rendered. The render blocks the window, so the
    * title is the only sign of it, and a first frame can take half a minute (usability review
    * 2026-10, session 6, menger#133). */
  def renderingFrameNote(frame: Int, frames: Int): String = s"rendering frame $frame/$frames…"
  val RenderingNote: String = "rendering…"

  /** The title note for a frame of `frameNanos`: its time when it was slow, else none. Rounded
    * to a second so the title does not change with every slow frame. */
  def slowFrameNote(frameNanos: Long): Option[String] =
    val seconds = frameNanos / NanosPerSecond
    Option.when(seconds > SlowFrameSeconds)(f"slow: last frame ${math.round(seconds)} s")

  /** t for real-time looping playback: `elapsedSeconds` after the start, wrapped into
    * [startT, endT). A non-positive span pins t to startT. */
  def loopedT(elapsedSeconds: Double, startT: Double, endT: Double): Double =
    val span = endT - startT
    if span <= 0.0 then startT else startT + elapsedSeconds % span

  /** The wall-clock time (nanoseconds) at which a playback now at `t` began: what the clock modes
    * measure their elapsed time from. */
  def clockStartNanos(nowNanos: Long, t: Double, startT: Double): Long =
    nowNanos - ((t - startT) * NanosPerSecond).toLong

  /** The index of the frame, on the grid of `step` from `startT`, that `t` is nearest to. */
  def frameIndexAt(t: Double, startT: Double, step: Double): Int =
    if step > 0.0 then math.round((t - startT) / step).toInt else 0

  /** The time of frame `index` on the grid of `step` from `startT`: a product, not a sum of
    * steps, so it neither drifts nor depends on how often it was stepped to. */
  def tAtFrame(index: Int, startT: Double, step: Double): Double = startT + index * step

  // The first frame index at or after `endT`; a hair of tolerance keeps a range that is an exact
  // multiple of the step from counting one frame more for floating-point noise.
  private val GridTolerance = 1e-9
  private def endIndex(startT: Double, endT: Double, step: Double): Int =
    if step > 0.0 then math.ceil((endT - startT) / step - GridTolerance).toInt else 0

  /** The next frame of the playback that stops at the end: the frame after the one `t` is
    * nearest to, and whether that is the end (then `endT`). With `loop`, the end is shown like
    * any frame, the tick after it wraps to `startT`, and the playback never finishes. */
  def nextStepped(
    t: Double, step: Double, startT: Double, endT: Double, loop: Boolean = false
  ): (Double, Boolean) =
    val next = frameIndexAt(t, startT, step) + 1
    if loop && t >= endT then (startT, false)
    else if next >= endIndex(startT, endT, step) then (endT, !loop)
    else (tAtFrame(next, startT, step), false)

  /** The playhead after a tick of the real-time playback: t, and the scene time skipped since
    * the loop began. */
  final case class RealtimeTick(t: Double, skippedTotal: Double)

  /** The tick at `elapsedSeconds`. `prevT` is the t last shown, whatever moved it (a key step, a
    * jump): the playback's own last t went stale after stepping and counted the jump as skipped
    * scene time. */
  def realtimeTick(
    prevT: Double, skippedTotal: Double, elapsedSeconds: Double, startT: Double, endT: Double
  ): RealtimeTick =
    val t = loopedT(elapsedSeconds, startT, endT)
    // The total restarts with each loop; a wrap is `t` before the last shown time.
    RealtimeTick(t, if t < prevT then 0.0 else skippedTotal + skippedSeconds(prevT, t))

  /** Frame rate of the every-frame playback (one `1 / EveryFrameRate` s step per frame). */
  val EveryFrameRate = 25

  /** A time step larger than this between two rendered frames of the real-time playback means
    * frames were dropped (the window skipped scene time, usability review 2026-10, session 4,
    * F95: a 2 s frame made the rest of the loop vanish). */
  val SkipThresholdSeconds = 0.25

  /** Seconds of scene time skipped between two consecutive rendered frames, 0 for a normal
    * step and at a loop wrap (`newT` before `prevT`). */
  def skippedSeconds(prevT: Double, newT: Double): Double =
    if newT > prevT && newT - prevT > SkipThresholdSeconds then newT - prevT else 0.0

  /** The next frame time of the every-frame playback, or `None` while it is not due: every frame
    * is rendered (a slow frame slows the playback instead of skipping scene time), but never
    * faster than real time -- `elapsedSeconds` is the wall time since `t` was in step with it.
    * Returns the new time and whether it wrapped to `startT` at the end of the loop. */
  def nextEveryFrame(
    t: Double, step: Double, elapsedSeconds: Double, startT: Double, endT: Double
  ): Option[(Double, Boolean)] =
    val next = frameIndexAt(t, startT, step) + 1
    if step <= 0.0 || tAtFrame(next, startT, step) - startT > elapsedSeconds then None
    else if next >= endIndex(startT, endT, step) then Some((startT, true))
    else Some((tAtFrame(next, startT, step), false))

  /** Whether a playing window has been left alone long enough to pause itself. */
  def isIdle(nowNanos: Long, lastActivityNanos: Long, idleSeconds: Double): Boolean =
    idleSeconds > 0.0 && (nowNanos - lastActivityNanos) / NanosPerSecond > idleSeconds
