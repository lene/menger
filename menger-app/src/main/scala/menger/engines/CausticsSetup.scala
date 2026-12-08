package menger.engines

import io.github.lene.optix.OptiXRenderer
import menger.common.CausticsConfig

/** The renderer's whole caustics state, set in one place: a reinitialize drops the config and the
  * intensity alike, so every caller that restores one must restore both. */
object CausticsSetup:

  def apply(renderer: OptiXRenderer, config: CausticsConfig, intensity: Float): Unit =
    renderer.setCausticsConfig(config)
    renderer.setCausticsIntensity(intensity)
