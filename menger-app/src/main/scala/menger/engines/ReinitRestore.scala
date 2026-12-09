package menger.engines

import io.github.lene.optix.OptiXRenderer
import menger.common.RenderConfig
import menger.config.CausticsSettings
import menger.config.EnvironmentConfig
import menger.dsl.Ambient
import menger.dsl.DenoiseMode

/** What a builder's `renderer.reinitialize` discards (it recreates the native renderer when a
  * frame needs more instances than the renderer holds), set again after the frame's build: the
  * animation went on without its env map and image-based lighting from the first such frame to
  * the end of the process (menger#198). The one place every engine restores it: the animation,
  * the preview, the CLI animation and the interactive window (menger#139). The reinitialize is
  * recognised by the changed capacity. */
object ReinitRestore:

  /** The settings a frame sets before its build; the build's reinitialize drops them. */
  final case class FrameSettings(
    render: RenderConfig,
    denoise: DenoiseMode,
    accumulationFrames: Int,
    ambient: Option[Ambient]
  ):
    def applyTo(renderer: OptiXRenderer): Unit =
      renderer.setRenderConfig(render)
      renderer.setDenoisingEnabled(denoise == DenoiseMode.Final)
      if accumulationFrames > 1 then renderer.setAccumulationFrames(accumulationFrames)
      ambient.foreach(a => renderer.setAmbient(AmbientMapping.toModel(a)))

  /** The part of a scene's configuration a reinitialize drops besides the frame's settings,
    * whichever configuration the engine holds: the caustics, the env map and the lighting. */
  final case class Held(
    caustics: CausticsSettings, envMap: Option[String], lighting: IblSetup.Lighting
  )

  object Held:
    def of(configs: SceneConverter.SceneConfigs): Held =
      Held(configs.caustics, configs.envMap, IblSetup.Lighting.of(configs))

    def of(environment: EnvironmentConfig, caustics: CausticsSettings): Held =
      Held(caustics, environment.envMap, IblSetup.Lighting.of(environment))

  /** Sets what the renderer lost, or got a new value of, in a frame built with
    * `capacityBefore` instances: after a reinitialize the frame's settings, the caustics and the
    * sky; the static env map (re-read only then, or when it changed) first, then
    * `configureEnvMapVideo`, which replaces it as the background (told whether the renderer was
    * reinitialized: the video's texture is gone then), and the lighting last, since it samples
    * the map the renderer holds. Returns the sky the renderer holds now. */
  def restore(
    renderer: OptiXRenderer,
    textureDir: String,
    configs: SceneConverter.SceneConfigs,
    settings: FrameSettings,
    capacityBefore: Int,
    appliedSky: Option[IblSetup.Sky]
  )(configureEnvMapVideo: Boolean => Unit): Option[IblSetup.Sky] =
    restore(
      renderer, textureDir, Held.of(configs), settings, capacityBefore, appliedSky, force = false
    )(configureEnvMapVideo)

  /** As above, for any configuration. `force` sets the settings, the caustics and the lighting
    * whether or not the renderer was reinitialized: the first scene, and a live reload, which
    * brings new values of them. */
  def restore(
    renderer: OptiXRenderer,
    textureDir: String,
    held: Held,
    settings: FrameSettings,
    capacityBefore: Int,
    appliedSky: Option[IblSetup.Sky],
    force: Boolean
  )(configureEnvMapVideo: Boolean => Unit): Option[IblSetup.Sky] =
    val reinitialized = renderer.maxInstances != capacityBefore
    if reinitialized || force then
      settings.applyTo(renderer)
      CausticsSetup(renderer, held.caustics)
    val sky = IblSetup.applySky(
      renderer, textureDir, held.envMap, None, 0f, appliedSky
    )
    configureEnvMapVideo(reinitialized)
    if reinitialized || force || sky != appliedSky then held.lighting.applyTo(renderer)
    sky
