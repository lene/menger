package menger.engines

import java.util.concurrent.atomic.AtomicInteger
import java.util.concurrent.atomic.AtomicReference

import com.badlogic.gdx.graphics.GL20
import com.typesafe.scalalogging.LazyLogging
import menger.common.ImageSize
import menger.common.ProfilingConfig
import menger.common.RenderConfig
import menger.config.AnimationSpecificationSequence
import menger.config.OptiXEngineConfig
import menger.dsl.Ambient
import menger.dsl.DenoiseMode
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
    CausticsSetup(renderer, config.caustics, config.causticsIntensity)
    configureOutputMode(renderer)
    environment.background.foreach(c => sceneConfigurator.setBackgroundColor(renderer, c))
    environment.fog.foreach(f => sceneConfigurator.setFog(renderer, f))
    // --env-map, as the single frame sets it (menger#139); the command line has no IBL option.
    IblSetup.uploadEnvMap(renderer, textureDir, environment.envMap)
    GdxRuntime.setContinuousRendering(true)

  override def render(): Unit =
    GdxRuntime.glClear(GL20.GL_COLOR_BUFFER_BIT | GL20.GL_DEPTH_BUFFER_BIT)
    val width  = GdxRuntime.width
    val height = GdxRuntime.height
    val frame  = frameCounter.get()

    if width > 0 && height > 0 && frame < totalFrames then
      logger.info(s"Rendering frame ${frame + 1}/$totalFrames")
      val animatedSpecs = baseSpecs.map(spec => animSpec.applyToSpec(spec, frame))
      val renderer = rendererWrapper.renderer
      configureOutputMode(renderer)
      // A frame whose objects did not change (an animation that holds still for a while)
      // touches no instance (menger#86); a frame that failed to build is never that base.
      val geometry = FrameChange.Geometry(animatedSpecs, environment.planes, None,
        animatedTextures = animatedSpecs.exists(_.videoTexture.nonEmpty))
      if FrameChange.classify(lastGeometry.get, geometry) == FrameChange.Rebuild then
        clearScene(renderer)
        val built = buildSceneFromSpecs(animatedSpecs, renderer)
        built.failed.foreach(e => logger.error(FrameBuildFailure.message(s"frame $frame", e), e))
        lastGeometry.set(Option.when(built.isSuccess)(geometry))
        // Planes are real IAS instances (Sprint 36 H3.1) — clearAllInstances above wiped
        // them too, so they must be re-added after every rebuild, not just at create().
        PlaneConfigurer.configurePlanes(renderer, environment.planes.toArray)
      cameraState.updateCameraAspectRatio(renderer, ImageSize(width, height))
      rendererWrapper.renderScene(ImageSize(width, height)) match
        case Some(rgbaBytes) => renderResources.renderToScreen(rgbaBytes, width, height)
        case None            => () // render failed (logged); skip this frame
      saveImage()
      frameCounter.incrementAndGet()
      ()
    else if frame >= totalFrames then
      logger.info(s"Animation complete: $totalFrames frames rendered")
      GdxRuntime.exit()
