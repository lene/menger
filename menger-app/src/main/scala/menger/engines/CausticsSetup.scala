package menger.engines

import io.github.lene.optix.OptiXRenderer
import menger.config.CausticsSettings

/** The only place that sets the renderer's caustics (ArchitectureSpec): a reinitialize drops the
  * config and the intensity alike, so whoever restores one must restore both. It is not a method
  * of `CausticsSettings` because `menger.config` may not depend on the renderer. */
object CausticsSetup:

  def apply(renderer: OptiXRenderer, settings: CausticsSettings): Unit =
    renderer.setCausticsConfig(settings.config)
    renderer.setCausticsIntensity(settings.intensity)
