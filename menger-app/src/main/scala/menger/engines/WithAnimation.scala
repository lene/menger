package menger.engines

import java.nio.file.Path
import java.util.concurrent.atomic.AtomicInteger
import java.util.concurrent.atomic.AtomicReference

import scala.collection.mutable.ArrayBuffer
import scala.util.Failure
import scala.util.Success
import scala.util.Try

import com.badlogic.gdx.graphics.GL20
import com.typesafe.scalalogging.LazyLogging
import io.github.lene.optix.MeshSlot
import io.github.lene.optix.OptiXRenderer
import io.github.lene.optix.TextureIndex
import menger.assets.AssetPaths
import menger.common.ImageSize
import menger.common.RenderConfig
import menger.config.CausticsSettings
import menger.config.PlaneConfig
import menger.config.TAnimationConfig
import menger.dsl.Scene
import menger.engines.scene.TextureManager
import menger.engines.scene.TrackedEdges4D
import menger.engines.scene.TrackedMixed4D
import menger.engines.scene.TriangleMeshSceneBuilder
import menger.geometry.VideoLoader
import menger.input.GdxRuntime
import menger.spec.ObjectSpec
import menger.spec.ObjectType
import menger.video.AnimationTimeRange
import menger.video.EnvMapVideo
import menger.video.VideoPlayback
import menger.video.VideoPlaybackTime
import menger.video.VideoTexture

trait WithAnimation extends RenderEngine with SavesScreenshots with LazyLogging:
  self: BaseEngine =>

  protected def sceneFunction: Float => Scene
  protected def animConfig: TAnimationConfig
  protected def renderConfig: RenderConfig
  protected def causticsSettings: CausticsSettings
  protected def firstFrameConfigs: SceneConverter.SceneConfigs

  protected val frameCounter: AtomicInteger = new AtomicInteger(0)

  /** Cached state for the GPU 4D-projection animation fast path: when the only
    * frame-to-frame change is `Projection4DSpec` on 4D-projected specs, we
    * call `renderer.updateMesh4DProjection` instead of clearAllInstances+rebuild.
    * Set only when the scene is purely 4D-projected triangle meshes. */
  private val anim4DState: AtomicReference[Option[WithAnimation.Anim4DState]] =
    new AtomicReference(None)
  // The same for an edge-rendered 4D scene: its cylinders move in place (menger#129).
  private val animEdgesState: AtomicReference[Option[TrackedEdges4D.State]] =
    new AtomicReference(None)
  // And for a 4D scene with edges on some objects only (session 6, menger#129).
  private val animMixedState: AtomicReference[Option[TrackedMixed4D.State]] =
    new AtomicReference(None)
  // Planes are instances, re-added only after a rebuild: a frame whose planes changed is rebuilt.
  private val lastPlanes: AtomicReference[List[PlaneConfig]] = new AtomicReference(List.empty)
  // The geometry the renderer holds, after a frame that built it successfully (menger#86).
  private val lastGeometry: AtomicReference[Option[FrameChange.Geometry]] =
    new AtomicReference(None)
  // The sky the renderer holds: set again only when a builder's reinitialize dropped it or the
  // scene's env map changed, not on every rebuild (an HDR is re-read from disk), menger#198.
  private val appliedSky: AtomicReference[Option[IblSetup.Sky]] = new AtomicReference(None)
  private val videoTextureState: AtomicReference[Option[WithAnimation.VideoTextureState]] =
    new AtomicReference(None)
  private val envMapVideoState: AtomicReference[Option[WithAnimation.EnvMapVideoState]] =
    new AtomicReference(None)
  // Environment-map videos that failed to open: not retried on every frame, which opened a new
  // decoder and uploaded a new texture per frame (review 2026-10-14, menger#105).
  private val failedEnvMapVideos: AtomicReference[Set[String]] = new AtomicReference(Set.empty)

  abstract override def create(): Unit =
    val renderer = rendererWrapper.renderer
    sceneConfigurator.configureLights(renderer)
    sceneConfigurator.configureCamera(renderer)
    val firstSpecs = firstFrameConfigs.scene.objectSpecs.getOrElse(List.empty)
    buildSceneTrackingVideoTextures(firstFrameConfigs, firstSpecs, renderer)
      .flatMap(_ => updateTrackedVideoTexturesForFrame(renderer, animConfig.tForFrame(0)))
      // Propagated (F18; review 2026-10-14, menger#100): `GdxRuntime.exit()` exited 0 and the
      // animation went on configuring a renderer that held no scene.
      .recoverWith { case e: Exception =>
        logger.error(s"Failed to create initial scene: ${e.getMessage}", e)
        Failure(e)
    }.get
    renderer.setRenderConfig(renderConfig)
    CausticsSetup(renderer, firstFrameConfigs.caustics)
    configureOutputMode(renderer)
    PlaneConfigurer.configurePlanes(renderer, firstFrameConfigs.planes.toArray)
    // The static map first: an env-map video, set next, replaces it as the background.
    appliedSky.set(IblSetup.applySky(
      renderer, textureDir, firstFrameConfigs.envMap, None, 0f, appliedSky.get
    ))
    configureEnvMapVideoForFrame(
      firstFrameConfigs,
      firstSpecs,
      renderer,
      animConfig.tForFrame(0)
    ).recover { case e: Exception =>
      logger.error(s"Failed to load environment-map video: ${e.getMessage}", e)
    }
    IblSetup.applySceneIBL(renderer, firstFrameConfigs)
    GdxRuntime.setContinuousRendering(true)

  abstract override def render(): Unit =
    GdxRuntime.glClear(GL20.GL_COLOR_BUFFER_BIT | GL20.GL_DEPTH_BUFFER_BIT)
    val width  = GdxRuntime.width
    val height = GdxRuntime.height
    val frame  = frameCounter.get()

    if width > 0 && height > 0 && frame < animConfig.frames then
      val t = animConfig.tForFrame(frame)
      logger.info(s"Rendering frame ${frame + 1}/${animConfig.frames} (t=$t)")
      // The conversion and everything that configures the renderer are in the Try with the scene
      // function: a scene that is invalid only at this t skips the frame, it does not end the
      // export (menger#138).
      val prepared = FrameRebuild.configsAt(sceneFunction, t, causticsSettings).flatMap(configs =>
        Try(prepareFrame(configs, t, frame, ImageSize(width, height))))
      prepared match
        case Failure(e) =>
          logger.error(
            FrameBuildFailure.message(s"frame ${frame + 1}/${animConfig.frames} (t=$t)", e), e
          )
          frameCounter.incrementAndGet()
        case Success(_) =>
          rendererWrapper.renderScene(ImageSize(width, height)) match
            case Some(rgbaBytes) => renderResources.renderToScreen(rgbaBytes, width, height)
            case None            => () // render failed (logged); skip this frame
          saveImage()
          frameCounter.incrementAndGet()
          ()
    else if frame >= animConfig.frames then
      logger.info(s"Animation complete: ${animConfig.frames} frames rendered")
      onAnimationComplete()
      GdxRuntime.exit()

  abstract override def dispose(): Unit =
    replaceVideoTextureState(None)
    replaceEnvMapVideoState(None)
    super.dispose()

  /** Brings the renderer to the frame: its settings, its geometry unless that is the last one
    * built (menger#86; a frame that failed to build is never that base), its lights, background,
    * fog and camera. */
  private def prepareFrame(
    configs: SceneConverter.SceneConfigs, t: Float, frame: Int, size: ImageSize
  ): Unit =
    val renderer = rendererWrapper.renderer
    frameSettingsFor(configs).applyTo(renderer)
    val geometry = FrameChange.Geometry.of(configs)
    if FrameChange.classify(lastGeometry.get, geometry) == FrameChange.Rebuild then
      val built = updateFrameGeometry(configs, geometry.specs, renderer, t, frame)
      lastGeometry.set(Option.when(built)(geometry))
    sceneConfigurator.configureLights(renderer, configs.lights.toArray)
    configs.background.foreach(c => sceneConfigurator.setBackgroundColor(renderer, c))
    configs.fog.foreach(f => sceneConfigurator.setFog(renderer, f))
    cameraState.applySceneCamera(renderer, configs.camera)
    cameraState.updateCameraAspectRatio(renderer, size)

  private def frameSettingsFor(
    configs: SceneConverter.SceneConfigs
  ): ReinitRestore.FrameSettings =
    ReinitRestore.FrameSettings(
      configs.render.getOrElse(renderConfig),
      denoiseModeFor(configs),
      configs.accumulationFrames,
      ambientFor(configs)
    )

  /** Runs `rebuild`, a build that may reinitialize the renderer (which drops the frame's
    * settings, the caustics, the env map and the lighting, menger#198), then sets again what
    * the reinitialize dropped. The capacity is read before the build: it is how the
    * reinitialize is recognised. */
  private[engines] def restoringAfter[A](
    renderer: OptiXRenderer,
    configs: SceneConverter.SceneConfigs,
    newSpecs: List[ObjectSpec],
    t: Float
  )(rebuild: => A): A =
    val capacityBefore = renderer.maxInstances
    val result = rebuild
    appliedSky.set(ReinitRestore.restore(
      renderer, textureDir, configs, frameSettingsFor(configs), capacityBefore, appliedSky.get
    ) { reinitialized =>
      // The video's texture index belongs to the renderer that was recreated.
      replaceEnvMapVideoState(
        WithAnimation.envMapVideoStateAfter(envMapVideoState.get, reinitialized)
      )
      configureEnvMapVideoForFrame(configs, newSpecs, renderer, t).recover {
        case e: Exception =>
          logger.error(s"Failed to update environment-map video for t=$t: ${e.getMessage}", e)
      }
    })
    result

  private def tryVideoFastPath(
    configs: SceneConverter.SceneConfigs,
    newSpecs: List[ObjectSpec],
    renderer: OptiXRenderer,
    t: Float
  ): Boolean =
    val needsVideoTextures = newSpecs.exists(_.videoTexture.nonEmpty)
    val needsEnvMapVideo = configs.envMapVideo.nonEmpty
    if !needsVideoTextures && !needsEnvMapVideo then false
    else
      val reusableVideoTextureState = videoTextureState.get.filter { state =>
        WithAnimation.specsCanReuseVideoTextureSlots(state.specs, newSpecs)
      }
      val reusableEnvMapVideoState = configs.envMapVideo.flatMap { envMapVideo =>
        envMapVideoState.get.filter { state =>
          WithAnimation.configsCanReuseEnvMapVideoSlot(
            state.specs,
            newSpecs,
            state.envMapVideo,
            envMapVideo
          )
        }
      }
      val videoTexturesReady = !needsVideoTextures || reusableVideoTextureState.nonEmpty
      val envMapVideoReady = !needsEnvMapVideo || reusableEnvMapVideoState.nonEmpty
      if !videoTexturesReady || !envMapVideoReady then false
      else
        val textureUpdate = reusableVideoTextureState
          .filter(_ => needsVideoTextures)
          .map(state => updateVideoTextureSlots(state.slots, renderer, t))
          .getOrElse(Success(()))
        val envMapUpdate = reusableEnvMapVideoState
          .filter(_ => needsEnvMapVideo)
          .map(state => updateEnvMapVideoSlot(state, configs, renderer, t))
          .getOrElse(Success(()))
        (textureUpdate, envMapUpdate) match
          case (Success(_), Success(_)) =>
            reusableVideoTextureState
              .filter(_ => needsVideoTextures)
              .foreach(state => videoTextureState.set(Some(state.copy(specs = newSpecs))))
            reusableEnvMapVideoState
              .filter(_ => needsEnvMapVideo)
              .foreach(state => envMapVideoState.set(Some(state.copy(specs = newSpecs))))
            true
          case (Failure(e), _) =>
            logger.error(s"Failed to update video texture frame for t=$t: ${e.getMessage}", e)
            false
          case (_, Failure(e)) =>
            logger.error(s"Failed to update environment-map video for t=$t: ${e.getMessage}", e)
            false

  private def updateVideoTextureSlots(
    slots: Vector[WithAnimation.VideoTextureSlot],
    renderer: OptiXRenderer,
    t: Float
  ): Try[Unit] = Try:
    val animationRange = AnimationTimeRange(animConfig.startT, animConfig.endT)
    slots.foreach { slot =>
      val frameData = slot.source.frameAt(t, animationRange)
      slot.textureIndices.foreach { textureIndex =>
        renderer.updateTexture(textureIndex, frameData, slot.source.width, slot.source.height)
      }
    }

  private def updateTrackedVideoTexturesForFrame(
    renderer: OptiXRenderer,
    t: Float
  ): Try[Unit] =
    videoTextureState.get match
      case Some(state) => updateVideoTextureSlots(state.slots, renderer, t)
      case None        => Success(())

  private def resolveVideoPath(path: String): Path =
    AssetPaths.resolveOrThrow(textureDir, path)

  private def configureEnvMapVideoForFrame(
    configs: SceneConverter.SceneConfigs,
    newSpecs: List[ObjectSpec],
    renderer: OptiXRenderer,
    t: Float
  ): Try[Unit] =
    configs.envMapVideo match
      case None =>
        replaceEnvMapVideoState(None)
        Success(())
      case Some(envMapVideo) if failedEnvMapVideos.get.contains(envMapVideo.textureKey) =>
        Success(()) // reported once when it failed
      case Some(envMapVideo) =>
        val existingState = envMapVideoState.get.filter { state =>
          state.envMapVideo.textureKey == envMapVideo.textureKey
        }
        val state = existingState
          .map(existing => Success(existing.copy(specs = newSpecs, envMapVideo = envMapVideo)))
          .getOrElse(createEnvMapVideoState(envMapVideo, newSpecs, renderer))
        val updated = state.flatMap { activeState =>
          updateEnvMapVideoSlot(activeState, configs, renderer, t) match
            case Success(_) => Success(replaceEnvMapVideoState(Some(activeState)))
            case Failure(e) =>
              // A state made for this frame is not kept, so its decoder must not outlive it.
              if existingState.isEmpty then activeState.source.close()
              Failure(e)
        }
        updated.failed.foreach(_ =>
          failedEnvMapVideos.updateAndGet(_ + envMapVideo.textureKey))
        updated

  private def uploadEnvMapVideoSlot(
    envMapVideo: EnvMapVideo,
    renderer: OptiXRenderer
  ): Try[TextureIndex] =
    TextureManager.loadInitialEnvMapVideo(envMapVideo, renderer, textureDir) match
      case Some(textureIndex) =>
        renderer.setEnvironmentMap(textureIndex)
        Success(textureIndex)
      case None =>
        Failure(IllegalStateException(
          s"Failed to upload environment-map video '${envMapVideo.path}'"
        ))

  private def createEnvMapVideoState(
    envMapVideo: EnvMapVideo,
    newSpecs: List[ObjectSpec],
    renderer: OptiXRenderer
  ): Try[WithAnimation.EnvMapVideoState] =
    // The decoder first and checked before anything is uploaded; closed if a later step fails
    // (it leaked when the 2:1 check or the upload failed after it was opened, menger#105).
    createVideoFrameSource(envMapVideo.path, envMapVideo.playback).flatMap { source =>
      val state = Try(TextureManager.validateEquirectangularDimensions(
        source.width, source.height, envMapVideo.path
      )).flatMap(_ => uploadEnvMapVideoSlot(envMapVideo, renderer)).map(textureIndex =>
        WithAnimation.EnvMapVideoState(newSpecs, envMapVideo, textureIndex, source))
      if state.isFailure then source.close()
      state
    }

  private def updateEnvMapVideoSlot(
    state: WithAnimation.EnvMapVideoState,
    configs: SceneConverter.SceneConfigs,
    renderer: OptiXRenderer,
    t: Float
  ): Try[Unit] = Try:
    val frameData = state.source.frameAt(t, AnimationTimeRange(animConfig.startT, animConfig.endT))
    renderer.updateTexture(state.textureIndex, frameData, state.source.width, state.source.height)
    renderer.setEnvironmentMap(state.textureIndex)
    IblSetup.applySceneIBL(renderer, configs)

  private def buildSceneTrackingVideoTextures(
    configs: SceneConverter.SceneConfigs,
    newSpecs: List[ObjectSpec],
    renderer: OptiXRenderer
  ): Try[Unit] =
    buildWithVideoTextureTracking(newSpecs):
      buildSceneFromConfigs(configs, renderer)

  private def buildWithVideoTextureTracking(
    newSpecs: List[ObjectSpec]
  )(body: => Try[Unit]): Try[Unit] =
    val reusableSlots = videoTextureState.get
      .map(_.slots.map(slot => slot.videoTexture.textureKey -> slot).toMap)
      .getOrElse(Map.empty)
    val observedSlots =
      scala.collection.mutable.LinkedHashMap.empty[String, (VideoTexture, ArrayBuffer[TextureIndex])]
    val result = TextureManager.withVideoTextureSlotObserver { (videoTexture, textureIndex) =>
      recordObservedVideoTextureSlot(observedSlots, videoTexture, textureIndex)
    } {
      TextureManager.withVideoTextureSlotProvider { videoTexture =>
        observedSlots
          .get(videoTexture.textureKey)
          .flatMap(_._2.headOption)
          .orElse(reusableSlots.get(videoTexture.textureKey).flatMap(_.textureIndices.headOption))
      } {
        body
      }
    }
    val trackedResult = result.flatMap { _ =>
      videoTextureSlotsFor(observedSlots, reusableSlots).map { slots =>
        replaceVideoTextureState(
          if slots.nonEmpty then Some(WithAnimation.VideoTextureState(newSpecs, slots)) else None
        )
      }
    }
    if trackedResult.isFailure then replaceVideoTextureState(None)
    trackedResult

  private def recordObservedVideoTextureSlot(
    observedSlots: scala.collection.mutable.LinkedHashMap[
      String,
      (VideoTexture, ArrayBuffer[TextureIndex])
    ],
    videoTexture: VideoTexture,
    textureIndex: TextureIndex
  ): Unit =
    observedSlots.get(videoTexture.textureKey) match
      case Some((_, textureIndices)) =>
        if !textureIndices.contains(textureIndex) then textureIndices += textureIndex
      case None =>
        observedSlots.update(videoTexture.textureKey, videoTexture -> ArrayBuffer(textureIndex))

  private def videoTextureSlotsFor(
    observedSlots: scala.collection.mutable.LinkedHashMap[
      String,
      (VideoTexture, ArrayBuffer[TextureIndex])
    ],
    reusableSlots: Map[String, WithAnimation.VideoTextureSlot]
  ): Try[Vector[WithAnimation.VideoTextureSlot]] =
    val slotTries = observedSlots.valuesIterator.map { case (videoTexture, textureIndices) =>
      reusableSlots.get(videoTexture.textureKey) match
        case Some(reusableSlot) =>
          Success(reusableSlot.copy(
            videoTexture = videoTexture,
            textureIndices = textureIndices.toVector
          ))
        case None =>
          createVideoFrameSource(videoTexture.path, videoTexture.playback).map { source =>
            WithAnimation.VideoTextureSlot(videoTexture, textureIndices.toVector, source)
          }
    }.toVector
    val none: Try[Vector[WithAnimation.VideoTextureSlot]] = Success(Vector.empty)
    val slots = slotTries.foldLeft(none) {
      case (Success(slots), Success(slot)) => Success(slots :+ slot)
      case (Failure(e), _)                 => Failure(e)
      case (_, Failure(e))                 => Failure(e)
    }
    // One source failing dropped the others this call had opened, unclosed (menger#105).
    if slots.isFailure then
      val reused = reusableSlots.values.map(_.source).toSet
      slotTries.foreach {
        case Success(slot) if !reused.contains(slot.source) => slot.source.close()
        case _ => ()
      }
    slots

  private def createVideoFrameSource(
    path: String,
    playback: VideoPlayback
  ): Try[WithAnimation.VideoFrameSource] = Try:
    WithAnimation.VideoFrameSource(
      resolveVideoPath(path),
      playback,
      VideoFrameCache.DefaultMaxFrames
    )

  private def replaceVideoTextureState(next: Option[WithAnimation.VideoTextureState]): Unit =
    val previous = videoTextureState.getAndSet(next)
    previous.foreach { state =>
      state.slots.foreach { slot =>
        val retained = next.exists(_.slots.exists(_.source eq slot.source))
        if !retained then slot.source.close()
      }
    }

  /** Moves the scene to this frame in place when it can, rebuilds it otherwise. True when the
    * renderer then holds this frame's geometry. */
  private[engines] def updateFrameGeometry(
    configs: SceneConverter.SceneConfigs,
    newSpecs: List[ObjectSpec],
    renderer: OptiXRenderer,
    t: Float,
    frame: Int
  ): Boolean =
    val videoSourcesPresent = WithAnimation.hasVideoSources(configs, newSpecs)
    val planesChanged = lastPlanes.getAndSet(configs.planes) != configs.planes
    val videoFastPathTaken =
      !planesChanged && tryVideoFastPath(configs, newSpecs, renderer, t)
    val geometryFastPathTaken =
      if planesChanged || (videoSourcesPresent && !videoFastPathTaken) then false
      else tryAnim4DFastPath(newSpecs, renderer)
    if videoFastPathTaken || geometryFastPathTaken then true
    else
      // The budget is asked before the scene is cleared: a frame over it leaves the scene, and
      // the states tracking it, as they were (menger#138).
      val rebuilt = restoringAfter(renderer, configs, newSpecs, t):
        FrameRebuild.run(
          precheck = withinBudget(newSpecs, configs.accumulationFrames),
          clear = clearSceneAndTracking(renderer),
          build = buildAnim4DTrackedOrFallback(configs, newSpecs, renderer)
            .flatMap(_ => updateTrackedVideoTexturesForFrame(renderer, t)),
          // Planes are real IAS instances (Sprint 36 H3.1): re-added only when the instances
          // were cleared; the fast paths leave the existing ones (planes too) untouched.
          configure = _ => PlaneConfigurer.configurePlanes(renderer, configs.planes.toArray)
        )
      rebuilt.result.failed.foreach(e =>
        logger.error(FrameBuildFailure.message(s"frame $frame (t=$t)", e), e))
      rebuilt.result.isSuccess

  private def clearSceneAndTracking(renderer: OptiXRenderer): Unit =
    clearScene(renderer)
    anim4DState.set(None)
    animEdgesState.set(None)
    animMixedState.set(None)

  private def replaceEnvMapVideoState(next: Option[WithAnimation.EnvMapVideoState]): Unit =
    val previous = envMapVideoState.getAndSet(next)
    previous.foreach { state =>
      val retained = next.exists(_.source eq state.source)
      if !retained then state.source.close()
    }

  /** If conditions are met, drive frame N from frame N−1 via per-mesh
    * `updateMesh4DProjection` calls and return true. Otherwise return false
    * and let the caller take the rebuild path, which also resets the tracked states. A move
    * that throws takes the rebuild path too: it used to escape `render()` and end the
    * animation (menger#103). */
  private def tryAnim4DFastPath(newSpecs: List[ObjectSpec], renderer: OptiXRenderer): Boolean =
    anim4DState.get match
      case None =>
        val edgesMoved = animEdgesState.get.flatMap(
          InPlaceMove.attempt(_)(TrackedEdges4D.update(_, newSpecs, renderer))
        )
        edgesMoved.foreach(state => animEdgesState.set(Some(state)))
        // At most one of the two is tracked: each build clears the other.
        val mixedMoved = animMixedState.get.flatMap(
          InPlaceMove.attempt(_)(TrackedMixed4D.update(_, newSpecs, renderer))
        )
        mixedMoved.foreach(state => animMixedState.set(Some(state)))
        edgesMoved.isDefined || mixedMoved.isDefined
      case Some(prev) =>
        val moved = InPlaceMove.attempt(prev) { state =>
          Option.when(RotationFastPath.tryFastPath(
            newSpecs, renderer, state.specs, state.slotsPerSpec, RotationFastPath.meshSlotUpdater
          ))(state.copy(specs = newSpecs))
        }
        moved.foreach(state => anim4DState.set(Some(state)))
        moved.isDefined

  /** Rebuild path: when the scene is 4D-only triangle-mesh, build via a
    * recorder-equipped TriangleMeshSceneBuilder so subsequent frames can attempt
    * the fast path. Otherwise fall back to the generic `buildSceneFromConfigs`
    * path and clear any cached fast-path state. */
  private def buildAnim4DTrackedOrFallback(
    configs: SceneConverter.SceneConfigs,
    newSpecs: List[ObjectSpec],
    renderer: OptiXRenderer
  ): Try[Unit] =
    // The tracked 4D build does not pass through `buildSceneFromConfigs`, which checks the
    // budget, so it is checked here (menger#80).
    building(newSpecs, configs.accumulationFrames)(
      buildAnim4DWithinBudget(configs, newSpecs, renderer))

  private def buildAnim4DWithinBudget(
    configs: SceneConverter.SceneConfigs,
    newSpecs: List[ObjectSpec],
    renderer: OptiXRenderer
  ): Try[Unit] =
    if WithAnimation.is4DOnlyTriangleMeshScene(newSpecs) then
      val slotsBuf: scala.collection.mutable.Map[Int, ArrayBuffer[MeshSlot]] =
        scala.collection.mutable.Map.empty
      val builder = TriangleMeshSceneBuilder(
        textureDir,
        mesh4DRecorder = (specIdx: Int, slot: MeshSlot) =>
          slotsBuf.getOrElseUpdate(specIdx, ArrayBuffer.empty[MeshSlot]) += slot
      )(using profilingConfig)
      val effectiveMaxInstances = computeEffectiveMaxInstances(builder, newSpecs)
      val result = buildWithVideoTextureTracking(newSpecs):
        builder.validateAndBuild(newSpecs, renderer, effectiveMaxInstances)
      result.foreach { _ =>
        if slotsBuf.size == newSpecs.size then
          val slotsPerSpec = newSpecs.indices.map(i =>
            slotsBuf.getOrElse(i, ArrayBuffer.empty[MeshSlot]).toVector
          ).toVector
          anim4DState.set(Some(WithAnimation.Anim4DState(newSpecs, slotsPerSpec)))
        else
          anim4DState.set(None)
      }
      val recovered = result.recover { case _ => anim4DState.set(None) }
      recovered
    else if TrackedEdges4D.isEdgeScene(newSpecs) then
      buildWithVideoTextureTracking(newSpecs):
        TrackedEdges4D.build(newSpecs, renderer, textureDir,
          computeEffectiveMaxInstances(_, newSpecs))(using profilingConfig).map(animEdgesState.set)
    else if TrackedMixed4D.isMixedScene(newSpecs) then
      buildWithVideoTextureTracking(newSpecs):
        TrackedMixed4D.build(newSpecs, renderer, textureDir,
          requiredMaxInstancesFor(newSpecs))(using profilingConfig).map(animMixedState.set)
    else buildSceneTrackingVideoTextures(configs, newSpecs, renderer)

object WithAnimation:
  /** Per-mesh-slot bookkeeping for the GPU 4D projection animation fast path.
    * `slotsPerSpec(i)` lists the renderer slot indices that belong to spec i —
    * usually a single slot, but two for fractional 4D sponges (level n + level n+1). */
  final case class Anim4DState(specs: List[ObjectSpec], slotsPerSpec: Vector[Vector[MeshSlot]])
  final case class VideoTextureSlot(
    videoTexture: VideoTexture,
    textureIndices: Vector[TextureIndex],
    source: VideoFrameSource
  )
  final case class VideoTextureState(specs: List[ObjectSpec], slots: Vector[VideoTextureSlot])
  final case class EnvMapVideoState(
    specs: List[ObjectSpec],
    envMapVideo: EnvMapVideo,
    textureIndex: TextureIndex,
    source: VideoFrameSource
  )

  private[engines] final class VideoFrameSource(
    path: Path,
    playback: VideoPlayback,
    maxCachedFrames: Int
  ) extends AutoCloseable:
    private val loader = new VideoLoader(path.toString)
    private val cache = VideoFrameCache(maxCachedFrames)

    val width: Int = loader.width
    val height: Int = loader.height
    val durationSeconds: Double = loader.durationSeconds

    def frameAt(renderT: Float, animationRange: AnimationTimeRange): Array[Byte] =
      val timestamp = VideoPlaybackTime.sampleTime(
        playback,
        renderT,
        animationRange,
        durationSeconds
      )
      cache.getOrDecode(timestamp):
        loader.frameAt(timestamp)

    override def close(): Unit = loader.close()

  /** Eligibility: every spec is a 4D-projected type (tesseract, tesseract-sponge).
    * Recursive-IAS sponges and non-4D meshes block the
    * fast path because their slot mapping isn't 1:1. */
  def is4DOnlyTriangleMeshScene(specs: List[ObjectSpec]): Boolean =
    specs.nonEmpty && specs.forall(s =>
      // Edge tubes are not part of the in-place mesh path (TriangleMeshSceneBuilder ignores
      // them): an edged scene takes the full build, which has them (session 4, F97).
      ObjectType.isProjected4D(s.objectType) && !s.hasEdgeRendering
    )

  /** True iff the two spec lists have the same length and differ at most in
    * `Projection4DSpec`. Identical lists are true: a frame that changed nothing (the hold phase
    * of an animation) has nothing to update; it was rebuilt, 1.1 s for an edged sponge (session
    * 6, menger#129). A `ProjectionSpec` has no in-place update: a changed one is a rebuild
    * (menger#162). */
  def specsDifferAtMostIn4DProjection(prev: List[ObjectSpec], next: List[ObjectSpec]): Boolean =
    // A scale change is a different mesh, not a re-projection (menger#65, #164).
    prev.length == next.length &&
      prev.lazyZip(next).forall((a, b) =>
        a == b || (a.isLegacyView && b.isLegacyView && a.withoutView == b.withoutView)
      )

  /** The env-map video's state after a frame's build: a reinitialize recreated the renderer, so
    * the texture index the state holds names nothing, and the state is dropped, which uploads
    * the video again into a live slot (menger#198). */
  def envMapVideoStateAfter[S](state: Option[S], reinitialized: Boolean): Option[S] =
    if reinitialized then None else state

  def specsCanReuseVideoTextureSlots(prev: List[ObjectSpec], next: List[ObjectSpec]): Boolean =
    prev == next && prev.exists(_.videoTexture.nonEmpty)

  def configsCanReuseEnvMapVideoSlot(
    prevSpecs: List[ObjectSpec],
    nextSpecs: List[ObjectSpec],
    prevEnvMapVideo: EnvMapVideo,
    nextEnvMapVideo: EnvMapVideo
  ): Boolean =
    prevSpecs == nextSpecs && prevEnvMapVideo.textureKey == nextEnvMapVideo.textureKey

  def hasVideoSources(
    configs: SceneConverter.SceneConfigs,
    specs: List[ObjectSpec]
  ): Boolean =
    specs.exists(_.videoTexture.nonEmpty) || configs.envMapVideo.nonEmpty
