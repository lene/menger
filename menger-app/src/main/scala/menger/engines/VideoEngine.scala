package menger.engines

import menger.common.CausticsConfig
import menger.common.ProfilingConfig
import menger.common.RenderConfig
import menger.config.ExecutionConfig
import menger.config.TAnimationConfig
import menger.dsl.Ambient
import menger.dsl.Caustics
import menger.dsl.DenoiseMode
import menger.dsl.Scene
import menger.engines.scene.SceneBuilder
import menger.optix.CameraState
import menger.optix.SceneConfigurator
import menger.spec.ObjectSpec

class VideoEngine(
  val sceneFunction: Float => Scene,
  val animConfig: TAnimationConfig,
  executionConfig: ExecutionConfig,
  override val renderConfig: RenderConfig,
  val causticsConfig: CausticsConfig,
  override val causticsIntensity: Float = Caustics.DefaultIntensity,
  val videoOutputPath: String,
  val videoQuality: Int,
  val keepFrames: Boolean,
  denoiseModeOverride: Option[DenoiseMode] = None,
  ambientOverride: Option[Ambient] = None,
  userSetMaxInstances: Boolean = false
)(using ProfilingConfig)
    extends BaseEngine(executionConfig.maxInstances)
    with WithAnimation with WithVideoExport with SavesScreenshots:

  VideoEncoder.checkAvailable(videoOutputPath)

  // As AnimationEngine (msa#56).
  override protected def computeEffectiveMaxInstances(
    builder: SceneBuilder,
    specs: List[ObjectSpec]
  ): Int = autoAdjustedMaxInstances(builder, specs, userSetMaxInstances)

  override protected def textureDir: String = executionConfig.textureDir

  private val _firstScene = sceneFunction(animConfig.tForFrame(0))

  override protected val firstFrameConfigs: SceneConverter.SceneConfigs =
    SceneConverter.convert(
      _firstScene, causticsConfig, fallbackCausticsIntensity = causticsIntensity)

  // The command line's --denoise/--no-denoise wins over the scene's, for every frame.
  override protected def denoiseModeFor(configs: SceneConverter.SceneConfigs): DenoiseMode =
    denoiseModeOverride.getOrElse(configs.denoiseMode)

  override protected def denoiseMode: DenoiseMode = denoiseModeFor(firstFrameConfigs)

  override protected def accumulationFrames: Int = firstFrameConfigs.accumulationFrames

  // The command line's --ambient wins over the scene's, for every frame.
  override protected def ambientFor(configs: SceneConverter.SceneConfigs): Option[Ambient] =
    ambientOverride.orElse(configs.ambient)

  override protected def ambient: Option[Ambient] = ambientFor(firstFrameConfigs)

  override protected val sceneConfigurator: SceneConfigurator = SceneConfigurator(
    firstFrameConfigs.camera.position,
    firstFrameConfigs.camera.lookAt,
    firstFrameConfigs.camera.up,
    firstFrameConfigs.lights.toArray,
    firstFrameConfigs.camera.horizontalFov
  )

  override protected val cameraState: CameraState = CameraState(
    firstFrameConfigs.camera.position,
    firstFrameConfigs.camera.lookAt,
    firstFrameConfigs.camera.up,
    firstFrameConfigs.camera.horizontalFov
  )

  override protected def currentSaveName: Option[String] =
    Some(String.format(animConfig.savePattern, Integer.valueOf(frameCounter.get())))

  override protected def allowUniformRender: Boolean = executionConfig.allowUniformRender
