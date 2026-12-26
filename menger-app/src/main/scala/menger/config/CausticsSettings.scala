package menger.config

import menger.common.CausticsConfig
import menger.dsl.Caustics

/** What a scene or the command line says about caustics: the library's `CausticsConfig` and the
  * intensity that has no field there. They are set on a renderer together (`CausticsSetup`). */
final case class CausticsSettings(
  config: CausticsConfig,
  intensity: Float = Caustics.DefaultIntensity
)

object CausticsSettings:
  val Disabled: CausticsSettings = CausticsSettings(CausticsConfig.Disabled)
