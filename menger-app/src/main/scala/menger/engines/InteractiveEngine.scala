package menger.engines

import java.util.concurrent.atomic.AtomicReference

import scala.collection.mutable.ArrayBuffer
import scala.util.Failure
import scala.util.Success
import scala.util.Try

import com.badlogic.gdx.graphics.GL20
import com.typesafe.scalalogging.LazyLogging
import io.github.lene.optix.MeshSlot
import menger.common.ImageSize
import menger.common.ProfilingConfig
import menger.config.CameraConfig
import menger.config.CausticsSettings
import menger.config.EnvironmentConfig
import menger.config.LevelConfig
import menger.config.OptiXEngineConfig
import menger.dsl.Ambient
import menger.dsl.DenoiseMode
import menger.dsl.LoadedScene
import menger.dsl.ResourceLimits
import menger.engines.scene.InstanceCapacity
import menger.engines.scene.InstanceId
import menger.engines.scene.Instanced4DSceneBuilder
import menger.engines.scene.SceneBuilder
import menger.engines.scene.SceneCost
import menger.engines.scene.TesseractEdgeSceneBuilder
import menger.engines.scene.TrackedEdges4D
import menger.engines.scene.TriangleMeshSceneBuilder
import menger.failure.Fail
import menger.input.EventDispatcher
import menger.input.GdxRuntime
import menger.input.Observer
import menger.input.OptiXCameraHandler
import menger.input.OptiXInputMultiplexer
import menger.input.OptiXKeyHandler
import menger.input.Vector3Extensions.toGdxVector3
import menger.input.Vector3Extensions.toVector3
import menger.objects.higher_d.Projection
import menger.objects.higher_d.RotationProjectionParameters
import menger.optix.CameraState
import menger.optix.SceneConfigurator
import menger.spec.Degrees
import menger.spec.ObjectSpec
import menger.spec.ProjectionLike

class InteractiveEngine(
  config: OptiXEngineConfig,
  userSetMaxInstances: Boolean = false,
  renderT: Float = 0f,
  // F5: when set (a real `--scene <file.scala>` in an interactive window), the file is
  // watched and edits reload the scene in place -- geometry/lights/planes/render settings
  // update, camera and 4D rotation state do not. See `startWatchingSceneFile`.
  watchScenePath: Option[java.io.File] = None
)(using ProfilingConfig)
    extends BaseEngine(config.execution.maxInstances)
    with TimeoutSupport with LazyLogging with SavesScreenshots with Observer with WithStats
    with LiveReload:

  // Convenience accessors for config sections
  private val scene       = config.scene
  private val camera      = config.camera
  private val execution   = config.execution

  override protected def textureDir: String = execution.textureDir

  /** Renderer-visible scene state F5's live reload swaps without touching the camera or 4D
    * rotation state: everything `restoreRendererState` sets, plus render/denoise/accumulation
    * config and the lights baked into `SceneConfigurator`. `environment.envMap`/`envMapVideo`
    * are carried through unchanged across a reload -- re-uploading a changed environment map
    * isn't supported yet (see CHANGELOG). */
  private case class ReloadableSceneState(
    environment: EnvironmentConfig,
    renderConfig: menger.common.RenderConfig,
    caustics: CausticsSettings,
    sceneConfigurator: SceneConfigurator,
    denoiseMode: DenoiseMode,
    accumulationFrames: Int,
    ambient: Option[Ambient]
  )

  private val reloadable: AtomicReference[ReloadableSceneState] = new AtomicReference(
    ReloadableSceneState(
      environment = config.environment,
      renderConfig = config.render,
      caustics = config.caustics,
      sceneConfigurator = SceneConfigurator(
        camera.position, camera.lookAt, camera.up, config.environment.lights.toArray,
        camera.horizontalFov
      ),
      denoiseMode = config.denoiseMode,
      accumulationFrames = config.accumulationFrames,
      ambient = config.ambient
    )
  )

  private def environment: EnvironmentConfig = reloadable.get().environment

  override protected def sceneConfigurator: SceneConfigurator = reloadable.get().sceneConfigurator
  override protected def renderConfig: menger.common.RenderConfig = reloadable.get().renderConfig
  override protected def denoiseMode: DenoiseMode = reloadable.get().denoiseMode
  override protected def accumulationFrames: Int = reloadable.get().accumulationFrames
  override protected def ambient: Option[Ambient] = reloadable.get().ambient

  // Required by TimeoutSupport trait
  override def timeout: Float = execution.timeout

  // Extract object specs from config (must be provided)
  private val objectSpecs: List[ObjectSpec] = scene.objectSpecs.getOrElse {
    logger.error(
      "SceneConfig must provide objectSpecs. " +
      "Legacy single-object parameters are no longer supported."
    )
    Fail.configuration("SceneConfig must provide objectSpecs")
  }

  // Coordinate cross visibility (togglable via 'C' key)
  private val crossVisible = new java.util.concurrent.atomic.AtomicBoolean(config.cross.enabled)

  private val CrossConeLength  = 0.2f
  private val CrossConeRadius  = 0.05f
  private val CrossAxisColors  = Map(
    0 -> menger.common.Material(menger.common.Color(1, 0, 0), metallic = 1.0f, roughness = 0.3f),
    1 -> menger.common.Material(menger.common.Color(0, 1, 0), metallic = 1.0f, roughness = 0.3f),
    2 -> menger.common.Material(menger.common.Color(0, 0, 1), metallic = 1.0f, roughness = 0.3f)
  )

  // Event dispatcher for 4D rotation events
  private val eventDispatcher = EventDispatcher().withObserver(this)

  private val currentObjectSpecs =
    new AtomicReference[Option[List[ObjectSpec]]](Some(objectSpecs))

  // The rotation the user added with Shift+drag, and the projections the scene file declared
  // when it was last loaded: a reload keeps the rotation unless the file's projections changed
  // (usability review 2026-10, session 4, F96, the F64 rule for the 4D view).
  private val interactive4DOffset = new AtomicReference(Interactive4DOffset.Zero)
  private val lastFileProjections =
    new AtomicReference(Interactive4DOffset.fileProjections(objectSpecs))
  // The specs the file declared at its last successful (re)load -- what the reset key returns
  // to. It returned to the first load's specs, undoing every reload.
  private val lastFileSpecs = new AtomicReference(objectSpecs)

  // What the window holds of the 4D view, for the tests.
  private[engines] def eyeWSteps: Int = interactive4DOffset.get().eyeWSteps
  private[engines] def shownSpecs: Option[List[ObjectSpec]] = currentObjectSpecs.get()

  // Keyboard handler for 4D rotation (initialized in finalizeCreate)
  private val keyHandler = new AtomicReference[Option[OptiXKeyHandler]](None)

  // Whether the scene shown has 4D objects (projected triangle mesh OR menger4d OR sierpinski4d
  // OR hexadecachoron4d) that need a rebuild on rotation. Asked at every event, not once: a
  // reload can change it, and Shift+drag was then ignored or rebuilt per drag event (menger#108).
  private[engines] def has4DObjects: Boolean =
    currentObjectSpecs.get().exists(_.exists(spec => TypeRegistry.is4DFastPathType(spec.objectType)))

  /** Per-spec instanceId mapping for the instanced-4D (IFS) rotation fast path.
    * One state for menger4d / sierpinski4d / hexadecachoron4d — the per-type
    * distinction is add-time only (F9). */
  private case class Instanced4DState(
    specs: List[ObjectSpec],
    instancesPerSpec: Vector[Vector[InstanceId]]
  )

  /** Cached slot/instance indices for 4D-rotation fast paths.
    * Exactly one variant is active at a time; Empty when no fast path is available. */
  private enum Scene4DCache:
    case Empty
    case Gpu(state: WithAnimation.Anim4DState)
    case Instanced4D(state: Instanced4DState)
    case Edges(specs: List[ObjectSpec], tracks: IndexedSeq[TesseractEdgeSceneBuilder.EdgeTrack])
  // AtomicReference for cross-thread visibility only. All reads and writes happen on the
  // LibGDX GL thread (render() and key handlers are both dispatched there), so the
  // non-atomic get+set compound operations in tryXxx4DFastPath are safe — do not
  // add a second thread that writes this without converting to synchronized or CAS loops.
  private val scene4DCache: AtomicReference[Scene4DCache] =
    new AtomicReference(Scene4DCache.Empty)

  override protected val cameraState: CameraState =
    CameraState(camera.position, camera.lookAt, camera.up, camera.horizontalFov)

  private lazy val cameraController: OptiXCameraHandler =
    OptiXCameraHandler(rendererWrapper, cameraState, renderResources,
      camera.position.toGdxVector3, camera.lookAt.toGdxVector3, camera.up.toGdxVector3,
      eventDispatcher)

  // Handle rotation/projection events from keyboard and mouse
  override def handleEvent(event: RotationProjectionParameters): Unit =
    logger.debug(
      s"Received rotation event: rotXW=${event.rotXW}, rotYW=${event.rotYW}, rotZW=${event.rotZW}"
    )
    if has4DObjects then
      val previousSpecs = currentObjectSpecs.get()
      val updatedSpecs = previousSpecs.map(_.map { spec =>
        Interactive4DOffset.rotate(spec) { currentProj =>
          // A rotation-only event has no eyeW and leaves it unchanged.
          val newEyeW = event.eyeW.fold(currentProj.eyeW) { _ =>
            (Projection(currentProj.eyeW, currentProj.screenW) + event.projection).eyeW
          }
          val newProj = currentProj.copy(
            eyeW = newEyeW,
            rotXW = currentProj.rotXW + Degrees(event.rotXW),
            rotYW = currentProj.rotYW + Degrees(event.rotYW),
            rotZW = currentProj.rotZW + Degrees(event.rotZW)
          )
          logger.debug(
            s"Updated 4D object: rotXW=${newProj.rotXW}, rotYW=${newProj.rotYW}, " +
            s"rotZW=${newProj.rotZW}, eyeW=${newProj.eyeW}"
          )
          newProj
        }
      })
      // Nothing to move when no spec changed (every 4D object has a ProjectionSpec): not a
      // rebuild of the CPU mesh for an unchanged view.
      val fastPathTaken = updatedSpecs == previousSpecs || updatedSpecs.exists(specs =>
        tryRotation4DFastPath(specs, rendererWrapper.renderer) ||
        tryInstanced4DFastPath(specs, rendererWrapper.renderer) ||
        tryEdgeFastPath(specs, rendererWrapper.renderer)
      )
      // The view is what the renderer shows: a rotation a refused rebuild did not draw is not
      // kept (menger#138).
      if fastPathTaken || rebuildOrReport(specs = updatedSpecs).isSuccess then
        currentObjectSpecs.set(updatedSpecs)
        show4DState(updatedSpecs)
        // The whole event: a Shift+scroll notch of eye-w is part of the offset too, or a live
        // reload loses it (menger#139).
        val _ = interactive4DOffset.updateAndGet(_.plus(event))
      renderResources.markNeedsRender()
      GdxRuntime.requestRendering()
    else
      setState4D(Window4DState.NoObject)

  // The title's notes, composed by `WindowTitle.interactive`; the rendering note comes and goes
  // around every render.
  private val state4D = new AtomicReference[Option[String]](None)

  // A rejected live reload or a scene of the other kind, until the next good reload (menger#148).
  private val reloadNote = new AtomicReference[Option[String]](None)

  private def titleWith(rendering: Boolean): String =
    WindowTitle.interactive(
      GdxRuntime.DefaultWindowTitle, reloadNote.get(), state4D.get(), rendering)

  private def shownTitle: String = titleWith(rendering = false)

  private def setState4D(state: String): Unit =
    state4D.set(Some(state))
    GdxRuntime.setWindowTitle(shownTitle)

  override protected def showReloadNote(note: Option[String]): Unit =
    GdxRuntime.postRunnable { () =>
      reloadNote.set(note)
      GdxRuntime.setWindowTitle(shownTitle)
    }

  // The 4D view state in the title (usability review 2026-10, session 5, F116, menger#131).
  private def show4DState(specs: Option[List[ObjectSpec]]): Unit =
    Window4DState.describe(specs.getOrElse(Nil)).foreach(setState4D)

  /** Per-mesh GPU 4D-projection update path. Mirrors `WithAnimation.tryAnim4DFastPath`.
    * Returns true iff every spec is 4D-projected, slot mapping is cached, and the
    * change is purely a `Projection4DSpec` delta — in which case we call
    * `renderer.updateMesh4DProjection` per slot and skip the full geometry rebuild
    * (whose multi-object path hangs, per H-mixed-frac-int-interactive-hang). */
  private def tryRotation4DFastPath(
    newSpecs: List[ObjectSpec],
    renderer: io.github.lene.optix.OptiXRenderer
  ): Boolean =
    scene4DCache.get match
      case Scene4DCache.Gpu(prev) =>
        val took = RotationFastPath.tryFastPath(
          newSpecs, renderer, prev.specs, prev.slotsPerSpec, RotationFastPath.meshSlotUpdater
        )
        if took then scene4DCache.set(Scene4DCache.Gpu(prev.copy(specs = newSpecs)))
        took
      case _ => false

  /** Instanced-4D IFS fast path: update projection params on each recorded instance
    * directly. One path for menger4d / sierpinski4d / hexadecachoron4d (F9).
    * Returns true iff the instance map is populated and the change is purely
    * a Projection4DSpec delta — skipping the full geometry rebuild. */
  private def tryInstanced4DFastPath(
    newSpecs: List[ObjectSpec],
    renderer: io.github.lene.optix.OptiXRenderer
  ): Boolean =
    scene4DCache.get match
      case Scene4DCache.Instanced4D(prev) =>
        val took = RotationFastPath.tryFastPath(
          newSpecs, renderer, prev.specs, prev.instancesPerSpec,
          RotationFastPath.instanced4DUpdater
        )
        if took then scene4DCache.set(Scene4DCache.Instanced4D(prev.copy(specs = newSpecs)))
        took
      case _ => false

  /** Edge-rendered 4D objects: moves their edge cylinders and GPU-projected faces in place
    * (usability review 2026-09, F22 -- every rotation step used to rebuild the whole scene).
    * False when the change isn't projection-only or the eye_w clip set changed; see
    * `TesseractEdgeSceneBuilder.updateProjection`. */
  private def tryEdgeFastPath(
    newSpecs: List[ObjectSpec],
    renderer: io.github.lene.optix.OptiXRenderer
  ): Boolean =
    scene4DCache.get match
      case Scene4DCache.Edges(prevSpecs, tracks) =>
        val took = TesseractEdgeSceneBuilder.updateProjection(prevSpecs, newSpecs, tracks, renderer)
        if took then scene4DCache.set(Scene4DCache.Edges(newSpecs, tracks))
        took
      case _ => false

  // Level ceilings are ResourceLimits' single source (usability review 2026-09, T1#3); only
  // the triangle-count estimator (this engine's own slowness-warning heuristic) stays local.
  private val levelConfigs: Map[String, LevelConfig] = Map(
    "sponge"             -> LevelConfig(
      ResourceLimits.spongeLevel.warnAt, ResourceLimits.spongeLevel.max,
      menger.objects.SpongeMesh.triangleCount),
    "tesseract-sponge"   -> LevelConfig(
      ResourceLimits.tesseractSpongeLevel.warnAt, ResourceLimits.tesseractSpongeLevel.max,
      SceneCost.tesseractSpongeTriangles),
  )

  private def warnIfHighLevel(spec: ObjectSpec): Unit =
    spec.level.foreach { level =>
      val intLevel = level.toInt
      levelConfigs.get(spec.objectType).foreach { cfg =>
        val triangles = cfg.estimateTriangles(intLevel)
        if intLevel >= cfg.warnLevel then
          logger.warn(s"${spec.objectType} level $intLevel may be slow (~${triangles / 1000}K triangles)")
        // Compared as a float: 5.5 truncated to 5 passed a maximum of 5 and built level 6
        // (review 2026-10-14, menger#107).
        require(level <= cfg.maxLevel,
          s"${spec.objectType} level $level exceeds hard maximum ${cfg.maxLevel} " +
          s"(~${triangles / 1000}K triangles). Lower the level."
        )
      }
    }

  // Override BaseEngine default: auto-adjust maxInstances when user did not set it explicitly
  override protected def computeEffectiveMaxInstances(
    builder: SceneBuilder,
    specs: List[ObjectSpec]
  ): Int =
    autoAdjustedMaxInstances(builder, specs, userSetMaxInstances)

  override def create(): Unit =
    logger.info(s"Creating InteractiveEngine with ${objectSpecs.length} objects")
    objectSpecs.foreach(warnIfHighLevel)
    show4DState(currentObjectSpecs.get())
    val renderer = rendererWrapper.renderer
    // Resize the native instance buffer up-front when auto-adjust says we need
    // more than the constructor-time budget — otherwise large mixed
    // scenes silently drop instances past the cap. Only for a scene within budget: counting
    // edge tubes builds the mesh, and the build below refuses an over-budget scene anyway (a
    // level-5 sponge with edges took 9 GB to be refused, menger#132).
    val requiredMax =
      if withinBudget(objectSpecs, accumulationFrames).isSuccess
      then requiredMaxInstancesFor(objectSpecs)
      else execution.maxInstances
    val capacityBefore = renderer.maxInstances
    val sized = Try:
      if requiredMax > execution.maxInstances then InstanceCapacity.grow(renderer, requiredMax)
    // Lights/planes/camera are configured AFTER the scene builds, not before. Some builders
    // (TesseractEdgeSceneBuilder, for edge-heavy 4D objects) call renderer.reinitialize()
    // themselves when their own instance-count check exceeds 64 — reinitialize disposes and
    // recreates the native handle, dropping any state set on it. Configuring planes/lights
    // before that ran left the ground plane silently missing whenever a scene like
    // `type=24-cell:edge-radius=...` needed more than 64 edge cylinders, even though
    // `--plane` was on the command line (Sprint 36 H2.1). Ordering after the build means
    // whichever reinitialize actually runs last — this one or a builder's — is always
    // followed by the plane/light/camera setup that has to survive it.
    sized
      .flatMap(_ => buildScene4DTrackedOrFallback(objectSpecs, renderer))
      .flatMap { _ =>
        Try {
          PlaneConfigurer.configurePlanes(renderer, environment.planes.toArray)
          sceneConfigurator.configureCamera(renderer)
          restoreRendererState(renderer, capacityBefore, settingsChanged = true)
          if crossVisible.get then addCrossGeometry(renderer)
          finalizeCreate()
        }
      }
      // Propagated, not recovered into GdxRuntime.exit(): that exited with status 0 after a
      // window that flashed and vanished, so nothing downstream -- the scene agent's crash
      // report in particular -- could tell a failure from a clean close (usability review
      // 2026-09, F18). Main now reports it and exits 1.
      .recoverWith { case e: Exception =>
        logger.error(s"Failed to create OptiX scene: ${e.getMessage}", e)
        startupFailed(e)
        Failure(e)
      }.get

  override protected def eventsFor: Option[java.io.File] = watchScenePath

  /** What a build leaves the renderer without or with stale values of: set by the one restore
    * every engine uses ([[ReinitRestore]]) after the initial build and after every rebuild -- a
    * rebuild that skipped it lost the lights, so interactive 4D rotation of edge-rendered
    * objects turned the scene dark (usability review 2026-09, F22), and the sky of a live reload
    * (menger#139). `settingsChanged` is a reload, which brings new values of the settings, the
    * caustics and the lighting; otherwise they are set only if a builder's `reinitialize` (see
    * `capacityBefore`) dropped them. The lights, background and fog are cheap and always set:
    * the lights are the window's `SceneConfigurator`'s, which a reload replaces. */
  private def restoreRendererState(
    renderer: io.github.lene.optix.OptiXRenderer, capacityBefore: Int, settingsChanged: Boolean
  ): Unit =
    val firstSky = skyApplied.isEmpty
    restoreAfterBuild(
      renderer, ReinitRestore.Held.of(environment, reloadable.get().caustics),
      engineFrameSettings, capacityBefore, force = settingsChanged
    ) { reinitialized =>
      // The video's texture is gone with the renderer that was recreated.
      if reinitialized || firstSky then
        IblSetup.uploadEnvMapVideo(renderer, textureDir, environment.envMapVideo, renderT)
    }
    sceneConfigurator.configureLights(renderer)
    environment.background.foreach(sceneConfigurator.setBackgroundColor(renderer, _))
    environment.fog.foreach(sceneConfigurator.setFog(renderer, _))

  private def addCrossGeometry(renderer: io.github.lene.optix.OptiXRenderer): Unit =
    val length    = config.cross.length
    val thickness = config.cross.thickness
    val baseMat   = config.cross.material.getOrElse(
      menger.common.Material(menger.common.Color(1f, 1f, 1f), roughness = 0.3f, metallic = 1.0f)
    )
    val axes = List(
      (menger.common.Vector[3](-length, 0f, 0f), menger.common.Vector[3](+length, 0f, 0f), 0),
      (menger.common.Vector[3](0f, -length, 0f), menger.common.Vector[3](0f, +length, 0f), 1),
      (menger.common.Vector[3](0f, 0f, -length), menger.common.Vector[3](0f, 0f, +length), 2)
    )
    axes.foreach { case (p0, p1, axisIdx) =>
      val mat = baseMat.copy(
        color = CrossAxisColors(axisIdx).color,
        ior   = 1.0f
      )
      val _ = renderer.addCylinderInstance(p0, p1, thickness, mat)
      val coneApex = menger.common.Vector[3](
        if axisIdx == 0 then length + CrossConeLength else p1(0),
        if axisIdx == 1 then length + CrossConeLength else p1(1),
        if axisIdx == 2 then length + CrossConeLength else p1(2)
      )
      val _ = renderer.addConeInstance(coneApex, p1, CrossConeRadius, mat)
    }

  private[engines] def crossShown: Boolean = crossVisible.get

  private[engines] def toggleCross(): Unit =
    val toggled = !crossVisible.get
    if rebuildOrReport(cross = toggled).isSuccess then crossVisible.set(toggled)
    renderResources.markNeedsRender()
    GdxRuntime.requestRendering()

  private def resetTo4DDefaults(): Unit =
    logger.debug("Resetting 4D view to initial state")
    val defaults = Some(lastFileSpecs.get())
    if rebuildOrReport(specs = defaults).isSuccess then
      currentObjectSpecs.set(defaults)
      show4DState(defaults)
      interactive4DOffset.set(Interactive4DOffset.Zero)
    renderResources.markNeedsRender()
    GdxRuntime.requestRendering()

  private def finalizeCreate(): Unit =
    val handler = OptiXKeyHandler(
      eventDispatcher,
      onReset = () => resetTo4DDefaults(),
      onToggleCross = () => toggleCross()
    )
    keyHandler.set(Some(handler))
    GdxRuntime.setInputProcessor(OptiXInputMultiplexer(cameraController, handler))
    GdxRuntime.setContinuousRendering(false)
    GdxRuntime.requestRendering()
    if execution.timeout > 0 then startExitTimer(execution.timeout)
    watchScenePath.foreach(startWatchingSceneFile)

  /** F5: reload the scene from disk whenever the watched file changes, keeping the camera
    * and 4D rotation state untouched. Runs on `SceneFileWatcher`'s own background thread;
    * the actual renderer mutation in `reloadScene` is posted to the GL thread. A bad edit is
    * logged and the current scene keeps running -- it must never kill the window. */
  private def startWatchingSceneFile(file: java.io.File): Unit =
    watchSceneFile(file) {
      case (Right(LoadedScene.Static(newScene)), sha) =>
        GdxRuntime.postRunnable(() => reloadScene(file, newScene, sha))
      case (Right(LoadedScene.Animated(_)), sha) => kindChanged(file, toAnimated = true, sha)
      case (Left(error), sha) => reloadFailed(file, SceneFailure.Load(error), sha)
    }

  /** Everything a reload replaces, so a failed rebuild can put the previous scene back. */
  private case class ReloadPoint(
    reloadable: ReloadableSceneState,
    specs: Option[List[ObjectSpec]],
    fileSpecs: List[ObjectSpec],
    fileProjections: List[Option[ProjectionLike]],
    offset: Interactive4DOffset
  )

  private def reloadPoint: ReloadPoint = ReloadPoint(
    reloadable.get(), currentObjectSpecs.get(), lastFileSpecs.get(), lastFileProjections.get(),
    interactive4DOffset.get()
  )

  private def restore(point: ReloadPoint): Unit =
    reloadable.set(point.reloadable)
    currentObjectSpecs.set(point.specs)
    show4DState(point.specs)
    lastFileSpecs.set(point.fileSpecs)
    lastFileProjections.set(point.fileProjections)
    interactive4DOffset.set(point.offset)

  /** A reload converts the scene as a fresh start would: a scene without `Caustics` gets what the
    * command line says, not what the scene loaded before had. */
  private[engines] def convertForReload(dslScene: menger.dsl.Scene): SceneConverter.SceneConfigs =
    SceneConverter.convert(dslScene, config.fallbackCaustics)

  /** Applies a freshly reloaded static scene: geometry, lights, planes, background, fog, IBL
    * and render/denoise/accumulation settings all update. The camera stays unless the file moved
    * it, and the 4D rotation added in the window is applied to the new specs again unless the
    * file changed its own projections (`Interactive4DOffset`). Must run on the GL
    * thread (called via `GdxRuntime.postRunnable` from the watcher's own thread).
    *
    * Transactional (review 2026-10-14, menger#101): the new scene is checked first (budget,
    * builders) and the current one is torn down only if that passes; if the build still fails,
    * the previous state is restored and rebuilt. It used to clear the instances first, so a
    * failed build left a black window whose state claimed the new scene. */
  private def reloadScene(file: java.io.File, dslScene: menger.dsl.Scene, sha: String): Unit =
    val converted = Try(convertForReload(dslScene))
    val checked = converted.flatMap { configs =>
      precheck(sceneSpecs(configs.scene.objectSpecs.getOrElse(List.empty)),
        configs.accumulationFrames).map(_ => configs)
    }
    checked match
      case Failure(e) => reloadFailed(file, SceneFailure.of(e), sha)
      case Success(configs) =>
        val previous = reloadPoint
        applyReloaded(configs)
        rebuildScene(settingsChanged = true) match
          case Success(_) =>
            applyFileCameraIfChanged(configs.camera)
            reloaded(
              "scene", s"${configs.scene.objectSpecs.map(_.size).getOrElse(0)} object(s)", sha)
          case Failure(e) =>
            restore(previous)
            rebuildScene(settingsChanged = true).failed.foreach(again =>
              frameFailed("restoring the previous scene", again))
            reloadFailed(file, SceneFailure.of(e).prefixed("the new scene did not build"), sha)
        renderResources.markNeedsRender()
        GdxRuntime.requestRendering()

  /** The specs a file's `fileSpecs` render as: the window's 4D rotation applied, unless the file
    * changed its own projections. */
  private def sceneSpecs(fileSpecs: List[ObjectSpec]): List[ObjectSpec] =
    val projectionsChanged =
      lastFileProjections.get() != Interactive4DOffset.fileProjections(fileSpecs)
    val offset = if projectionsChanged then Interactive4DOffset.Zero else interactive4DOffset.get()
    offset.applyTo(fileSpecs)

  private[engines] def applyReloaded(configs: SceneConverter.SceneConfigs): Unit =
    val prevEnvironment = reloadable.get().environment
    reloadable.set(ReloadableSceneState(
      environment = EnvironmentConfig(
        planes = configs.planes,
        lights = configs.lights,
        background = configs.background,
        fog = configs.fog,
        envMap = prevEnvironment.envMap,
        envMapVideo = prevEnvironment.envMapVideo,
        iblEnabled = configs.iblEnabled,
        iblStrength = configs.iblStrength,
        iblSamples = configs.iblSamples,
        iblSunExclusion = configs.iblSunExclusion
      ),
      renderConfig = configs.render.getOrElse(reloadable.get().renderConfig),
      caustics = configs.caustics,
      sceneConfigurator = SceneConfigurator(
        camera.position, camera.lookAt, camera.up, configs.lights.toArray,
        configs.camera.horizontalFov
      ),
      denoiseMode = configs.denoiseMode,
      accumulationFrames = configs.accumulationFrames,
      ambient = configs.ambient
    ))
    val fileSpecs = configs.scene.objectSpecs.getOrElse(List.empty)
    val specs = sceneSpecs(fileSpecs)
    if lastFileProjections.getAndSet(Interactive4DOffset.fileProjections(fileSpecs)) !=
        Interactive4DOffset.fileProjections(fileSpecs)
    then
      logger.info("Scene file changed its 4D projection; resetting the interactive rotation")
      interactive4DOffset.set(Interactive4DOffset.Zero)
    lastFileSpecs.set(fileSpecs)
    currentObjectSpecs.set(Some(specs))
    show4DState(Some(specs))

  // The camera the previously loaded file declared. A reload leaves the mouse view alone unless
  // the file's own camera changed; then the edit wins, otherwise a camera edit made through the
  // scene agent never showed (usability session 3, F64).
  private val lastFileCamera = new AtomicReference[CameraConfig](camera)

  private def applyFileCameraIfChanged(fileCamera: CameraConfig): Unit =
    if lastFileCamera.getAndSet(fileCamera) != fileCamera then
      logger.info("Scene file moved the camera; applying it")
      // The angle goes in before the view: `cameraController.setCamera` ends in an update that
      // uses the state's current angle (`CameraState.adoptFileCamera`).
      cameraState.adoptFileCamera(fileCamera)((eye, lookAt, up) =>
        cameraController.setCamera(eye.toGdxVector3, lookAt.toGdxVector3, up.toGdxVector3)
      )

  /** Build the initial scene with builder from [[GeometryRegistry.builderFor]] — the single
    * source of truth for type → builder dispatch. Captures per-spec instance/slot indices
    * for 4D-rotation fast paths where applicable. */
  private def buildScene4DTrackedOrFallback(
    specs: List[ObjectSpec],
    renderer: io.github.lene.optix.OptiXRenderer
  ): Try[Unit] =
    // This engine builds through its own 4D-tracking builders, not `buildSceneFromSpecs`, so
    // the scene budget is checked here too: an over-budget first scene opened the window and
    // ran it out of memory (found by the WP-F startup check, review 2026-10-14, menger#80).
    building(specs, accumulationFrames)(buildTrackedOrFallback(specs, renderer))

  private def buildTrackedOrFallback(
    specs: List[ObjectSpec],
    renderer: io.github.lene.optix.OptiXRenderer
  ): Try[Unit] =
    val builderOpt = GeometryRegistry.builderFor(specs, textureDir)
    builderOpt match
      case Some(builder) =>
        builder match
          case _: TriangleMeshSceneBuilder =>
            buildTriangleMesh4DTracked(specs, renderer)
          case ib: Instanced4DSceneBuilder =>
            build4DTracked(specs, renderer, (recorder: (Int, InstanceId) => Unit) =>
              new Instanced4DSceneBuilder(ib.ifsType, textureDir, recorder),
              (specs, ids) => Scene4DCache.Instanced4D(Instanced4DState(specs, ids)))
          case _: TesseractEdgeSceneBuilder =>
            buildEdgesTracked(specs, renderer)
          case _ =>
            scene4DCache.set(Scene4DCache.Empty)
            builder.validateAndBuild(
              specs, renderer, computeEffectiveMaxInstances(builder, specs))
      case None =>
        scene4DCache.set(Scene4DCache.Empty)
        buildSceneFromSpecs(specs, renderer)

  private def buildTriangleMesh4DTracked(
    specs: List[ObjectSpec],
    renderer: io.github.lene.optix.OptiXRenderer
  ): Try[Unit] =
    val slotsBuf: scala.collection.mutable.Map[Int, ArrayBuffer[MeshSlot]] =
      scala.collection.mutable.Map.empty
    val builder = TriangleMeshSceneBuilder(
      textureDir,
      mesh4DRecorder = (specIdx: Int, slot: MeshSlot) =>
        slotsBuf.getOrElseUpdate(specIdx, ArrayBuffer.empty[MeshSlot]) += slot
    )(using profilingConfig)
    val maxInst = computeEffectiveMaxInstances(builder, specs)
    val result = builder.validateAndBuild(specs, renderer, maxInst)
    result.foreach { _ =>
      if slotsBuf.size == specs.size then
        val slotsPerSpec = specs.indices.map(i =>
          slotsBuf.getOrElse(i, ArrayBuffer.empty[MeshSlot]).toVector
        ).toVector
        scene4DCache.set(Scene4DCache.Gpu(WithAnimation.Anim4DState(specs, slotsPerSpec)))
      else scene4DCache.set(Scene4DCache.Empty)
    }
    result.recover { case _ => scene4DCache.set(Scene4DCache.Empty) }
    result

  private def build4DTracked(
    specs: List[ObjectSpec],
    renderer: io.github.lene.optix.OptiXRenderer,
    makeBuilder: ((Int, InstanceId) => Unit) => SceneBuilder,
    makeCache: (List[ObjectSpec], Vector[Vector[InstanceId]]) => Scene4DCache
  ): Try[Unit] =
    val instancesBuf: scala.collection.mutable.Map[Int, ArrayBuffer[InstanceId]] =
      scala.collection.mutable.Map.empty
    val recorder: (Int, InstanceId) => Unit =
      (specIdx, instanceId) =>
        instancesBuf.getOrElseUpdate(specIdx, ArrayBuffer.empty[InstanceId]) += instanceId
    val builder = makeBuilder(recorder)
    val maxInst = computeEffectiveMaxInstances(builder, specs)
    val result = builder.validateAndBuild(specs, renderer, maxInst)
    result.foreach { _ =>
      if instancesBuf.size == specs.size then
        val ids = specs.indices.map(i =>
          instancesBuf.getOrElse(i, ArrayBuffer.empty[InstanceId]).toVector
        ).toVector
        scene4DCache.set(makeCache(specs, ids))
      else scene4DCache.set(Scene4DCache.Empty)
    }
    result.recover { case _ => scene4DCache.set(Scene4DCache.Empty) }
    result

  private def buildEdgesTracked(
    specs: List[ObjectSpec],
    renderer: io.github.lene.optix.OptiXRenderer
  ): Try[Unit] =
    val result = TrackedEdges4D.build(
      specs, renderer, textureDir, computeEffectiveMaxInstances(_, specs)
    )(using profilingConfig)
    scene4DCache.set(
      result.toOption.flatten.fold(Scene4DCache.Empty)(s => Scene4DCache.Edges(s.specs, s.tracks))
    )
    result.map(_ => ())

  private def rebuildOrReport(
    specs: Option[List[ObjectSpec]] = currentObjectSpecs.get(), cross: Boolean = crossVisible.get
  ): Try[Unit] =
    val rebuilt = rebuildScene(specs = specs, cross = cross)
    rebuilt.failed.foreach(e => frameFailed("rebuild after 4D rotation", e))
    rebuilt

  /** Rebuilds the scene from the current specs, as one transaction (menger#138): the budget is
    * asked before anything is cleared, so a scene it refuses leaves the one on the screen (and
    * its fast-path cache) as it was, and the configuring after the build is in the `Try` too.
    * Only the budget: a rotation or the cross changes no spec the builders refused before, and
    * their own check counts the edges, which is slow (the reload runs it, [[precheck]]). */
  private[engines] def rebuildScene(
    settingsChanged: Boolean = false,
    specs: Option[List[ObjectSpec]] = currentObjectSpecs.get(),
    cross: Boolean = crossVisible.get
  ): Try[Unit] =
    specs match
      case Some(specs) =>
        val renderer    = rendererWrapper.renderer
        val capacityBefore = renderer.maxInstances
        val savedEye    = cameraController.currentEye
        val savedLookAt = cameraController.currentLookAt
        val savedUp     = cameraController.currentUp
        logger.debug(
          s"Rebuilding scene with updated rotation; camera: eye=$savedEye, lookAt=$savedLookAt"
        )
        val rebuilt = FrameRebuild.run(
          precheck = withinBudget(specs, accumulationFrames),
          clear = clearScene(renderer),
          build = buildScene4DTrackedOrFallback(specs, renderer),
          configure = {
            // Planes are now real IAS instances (Sprint 36 H3.1) — clearAllInstances above
            // wiped them too, so they must be re-added on every rebuild, not just at create().
            PlaneConfigurer.configurePlanes(renderer, environment.planes.toArray)
            restoreRendererState(renderer, capacityBefore, settingsChanged)
            if cross then addCrossGeometry(renderer)
            cameraState.updateCamera(
              renderer, savedEye.toVector3, savedLookAt.toVector3, savedUp.toVector3)
            logger.debug("Scene rebuild complete")
          }
        )
        // What the cache tracked is gone with the scene that was cleared.
        if rebuilt.cleared && rebuilt.result.isFailure then
          scene4DCache.set(Scene4DCache.Empty)
        rebuilt.result
      case None =>
        logger.warn("Cannot rebuild single-object scene interactively")
        Success(())

  private val stateFile = watchScenePath.map(f => WindowStateFile(WindowStateFile.pathFor(f)))

  override def render(): Unit =
    stateFile.foreach(_.update(WindowStateFile.of(
      cameraController.currentEye.toVector3, cameraController.currentLookAt.toVector3,
      cameraController.currentUp.toVector3, interactive4DOffset.get(), None, None
    )))
    GdxRuntime.glClear(GL20.GL_COLOR_BUFFER_BIT | GL20.GL_DEPTH_BUFFER_BIT)
    keyHandler.get().foreach(_.update(GdxRuntime.deltaTime))
    val width  = GdxRuntime.width
    val height = GdxRuntime.height
    if width > 0 && height > 0 then
      if renderResources.currentDimensions.isEmpty then
        cameraState.updateCameraAspectRatio(rendererWrapper.renderer, ImageSize(width, height))
        renderResources.markNeedsRender()
      if renderResources.needsRender then
        val size = ImageSize(width, height)
        // The render blocks the window; a first frame or caustics can take minutes (menger#133).
        GdxRuntime.setWindowTitle(titleWith(rendering = true))
        val maybeBytes = maybeRenderWithStats(width, height)
        GdxRuntime.setWindowTitle(shownTitle)
        maybeBytes match
          case Some(rgbaBytes) =>
            renderResources.renderToScreen(rgbaBytes, width, height)
            firstFrameDrawn()
          case None => () // render failed (logged); keep needsRender=true → retry next frame
      else
        renderResources.redrawExisting(width, height)
      saveImage()
    if shouldExitAfterSave then
      renderResources.markSaved()
      GdxRuntime.exit()

  private def shouldExitAfterSave: Boolean =
    execution.saveName.isDefined && !renderResources.hasSaved && execution.timeout == 0

  override protected def currentSaveName: Option[String] = execution.saveName
  override protected def allowUniformRender: Boolean = execution.allowUniformRender

  // WithStats
  override protected def enableStats: Boolean = execution.enableStats
  override protected def statsJsonPath: Option[String] = execution.statsJsonPath

  override def resize(width: Int, height: Int): Unit = {}

  override def dispose(): Unit =
    logger.debug("Disposing InteractiveEngine")
    stopWatchingSceneFile()
    disposeStats()
    super.dispose()
