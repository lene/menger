package menger.engines

import java.util.concurrent.atomic.AtomicInteger
import java.util.concurrent.atomic.AtomicReference

import scala.util.Failure
import scala.util.Success
import scala.util.Try

import com.badlogic.gdx.graphics.GL20
import com.typesafe.scalalogging.LazyLogging
import menger.common.ImageSize
import menger.common.ProfilingConfig
import menger.common.RenderConfig
import menger.config.AnimationSpecificationSequence
import menger.config.OptiXEngineConfig
import menger.dsl.Ambient
import menger.dsl.DenoiseMode
import menger.engines.scene.TrackedMesh4D
import menger.input.GdxRuntime
import menger.optix.CameraState
import menger.optix.SceneConfigurator

object CliAnimationEngine:
  def formatSaveName(savePattern: Option[String], frame: Int): Option[String] =
    savePattern.map(p => String.format(p, Integer.valueOf(frame)))

class CliAnimationEngine(
  config: OptiXEngineConfig,
  animSpec: AnimationSpecificationSequence,
  savePattern: Option[String]
)(using ProfilingConfig)
    extends BaseEngine(config.execution.maxInstances)
    with SavesScreenshots with LazyLogging:

  private val execution   = config.execution
  private val camera      = config.camera
  private val environment = config.environment

  private val baseSpecs   = config.scene.objectSpecs.getOrElse(List.empty)
  private val totalFrames = animSpec.numFrames
  private val frameCounter = new AtomicInteger(0)
  // The geometry the renderer holds, after a frame that built it successfully (menger#86).
  private val lastGeometry = new AtomicReference[Option[FrameChange.Geometry]](None)
  // The meshes the renderer holds with their handles, for the frames that only change a level's
  // fraction, a material, a pose or a 4D view (menger#191).
  private val tracked = TrackedStates[TrackedMesh4D.State]()

  override protected def textureDir: String       = execution.textureDir
  override protected def renderConfig: RenderConfig = config.render
  override protected def denoiseMode: DenoiseMode = config.denoiseMode
  override protected def accumulationFrames: Int  = config.accumulationFrames
  override protected def ambient: Option[Ambient] = config.ambient

  override protected val sceneConfigurator: SceneConfigurator = SceneConfigurator(
    camera.position, camera.lookAt, camera.up,
    environment.lights.toArray,
    camera.horizontalFov
  )

  override protected val cameraState: CameraState =
    CameraState(camera.position, camera.lookAt, camera.up, camera.horizontalFov)

  override protected def currentSaveName: Option[String] =
    CliAnimationEngine.formatSaveName(savePattern, frameCounter.get())

  override def create(): Unit =
    logger.info(s"CliAnimationEngine: $totalFrames frames, ${baseSpecs.length} objects")
    val renderer = rendererWrapper.renderer
    val firstSpecs = baseSpecs.map(spec => animSpec.applyToSpec(spec, 0))
    // Build before configuring lights/planes/camera, not after: a scene builder (e.g.
    // TesseractEdgeSceneBuilder, for edge-heavy 4D objects) may call renderer.reinitialize()
    // when its own instance-count check exceeds the constructor-time budget, and
    // reinitialize disposes and recreates the native handle — dropping any plane/light state
    // set on it beforehand (Sprint 36 H2.1, same fix as InteractiveEngine.create()).
    // Propagated (F18; review 2026-10-14, menger#100): `GdxRuntime.exit()` exited 0.
    buildSceneFromSpecs(firstSpecs, renderer).recoverWith { case e =>
      logger.error(s"Failed to create initial frame: ${e.getMessage}", e)
      scala.util.Failure(e)
    }.get
    sceneConfigurator.configureLights(renderer)
    PlaneConfigurer.configurePlanes(renderer, environment.planes.toArray)
    sceneConfigurator.configureCamera(renderer)
    renderer.setRenderConfig(renderConfig)
    CausticsSetup(renderer, config.caustics)
    configureOutputMode(renderer)
    environment.background.foreach(c => sceneConfigurator.setBackgroundColor(renderer, c))
    environment.fog.foreach(f => sceneConfigurator.setFog(renderer, f))
    // --env-map, as the single frame sets it (menger#139); the command line has no IBL option.
    applyFirstSky(renderer, environment.envMap)
    GdxRuntime.setContinuousRendering(true)

  // The command line has no IBL option: only the caustics and the env map are to be restored.
  private val heldAfterReinitialize =
    ReinitRestore.Held(config.caustics, environment.envMap, IblSetup.Lighting.Off)

  // The clear wiped the planes too (real IAS instances, Sprint 36 H3.1), so they are re-added
  // after every rebuild, not just at create(); a builder's reinitialize drops the lights.
  private def configureAfterRebuild(renderer: io.github.lene.optix.OptiXRenderer): Unit =
    PlaneConfigurer.configurePlanes(renderer, environment.planes.toArray)
    sceneConfigurator.configureLights(renderer)
    environment.background.foreach(c => sceneConfigurator.setBackgroundColor(renderer, c))
    environment.fog.foreach(f => sceneConfigurator.setFog(renderer, f))

  /** Brings the renderer to the frame. A frame whose objects did not change (an animation that
    * holds still for a while) touches no instance (menger#86); a frame that failed to build is
    * never that base. A frame that cannot be built fails (the render loop skips it). */
  private[engines] def prepareFrame(frame: Int, size: ImageSize): Unit =
    val animatedSpecs = baseSpecs.map(spec => animSpec.applyToSpec(spec, frame))
    val renderer = rendererWrapper.renderer
    configureOutputMode(renderer)
    val geometry = FrameChange.Geometry(animatedSpecs, environment.planes, None,
      animatedTextures = animatedSpecs.exists(_.videoTexture.nonEmpty))
    val change = FrameChange.classify(lastGeometry.get, geometry, WithAnimation.frameReuse)
    if change != FrameChange.Unchanged then
      // Not the base for the next frame until it is built and its state restored (menger#138).
      lastGeometry.set(None)
      // One that was to be moved in place and cannot be is built as any other (menger#191).
      if !(change == FrameChange.InPlace && moveTrackedMeshes(tracked, animatedSpecs, renderer))
      then rebuildFrame(animatedSpecs, renderer)
      lastGeometry.set(Some(geometry))
    cameraState.updateCameraAspectRatio(renderer, size)

  private def rebuildFrame(
    animatedSpecs: List[menger.spec.ObjectSpec], renderer: io.github.lene.optix.OptiXRenderer
  ): Unit =
    // A builder that grows the renderer drops what create() set: it is set again (menger#139).
    val rebuilt = restoring(renderer, heldAfterReinitialize, engineFrameSettings)(_ => ()):
      FrameRebuild.run(
        precheck = withinBudget(animatedSpecs, accumulationFrames),
        clear = clearSceneForgetting(renderer, tracked),
        build = building(animatedSpecs, accumulationFrames)(
          buildTrackedOrWhole(animatedSpecs, renderer)),
        configure = configureAfterRebuild(renderer)
      )
    // A frame that cannot be built is a failed frame, not one saved with the previous
    // frame's geometry: render() reports and skips it.
    rebuilt.result.get

  // A scene of meshes is built with its handles recorded, so that the next frame can move it.
  private def buildTrackedOrWhole(
    animatedSpecs: List[menger.spec.ObjectSpec], renderer: io.github.lene.optix.OptiXRenderer
  ): Try[Unit] =
    if TrackedMesh4D.isTrackable(animatedSpecs) then
      buildTrackedMeshes(tracked, animatedSpecs, renderer)
    else buildSceneFromSpecs(animatedSpecs, renderer)

  override def render(): Unit =
    GdxRuntime.glClear(GL20.GL_COLOR_BUFFER_BIT | GL20.GL_DEPTH_BUFFER_BIT)
    val width  = GdxRuntime.width
    val height = GdxRuntime.height
    val frame  = frameCounter.get()

    if width > 0 && height > 0 && frame < totalFrames then
      logger.info(s"Rendering frame ${frame + 1}/$totalFrames")
      // Whatever configures the renderer is in the one Try: a frame that cannot be built is
      // reported and skipped, it does not end the export (menger#138).
      Try(prepareFrame(frame, ImageSize(width, height))) match
        case Failure(e) => logger.error(FrameBuildFailure.message(s"frame $frame", e), e)
        case Success(_) =>
          rendererWrapper.renderScene(ImageSize(width, height)) match
            case Some(rgbaBytes) => renderResources.renderToScreen(rgbaBytes, width, height)
            case None            => () // render failed (logged); skip this frame
          saveImage()
      frameCounter.incrementAndGet()
      ()
    else if frame >= totalFrames then
      logger.info(s"Animation complete: $totalFrames frames rendered")
      GdxRuntime.exit()
