package menger.dsl

import menger.common.{CausticsConfig => OptiXCausticsConfig}

/** Caustics rendering configuration for photon mapping effects.
  *
  * @param enabled Whether caustics rendering is enabled
  * @param photonsPerIteration Number of photons to trace per iteration
  * @param iterations Number of photon tracing iterations
  * @param initialRadius Initial photon-gather radius; `None` auto-derives it from scene
  *                      geometry (optix-jni >= 0.1.13), `Some(r)` is an explicit override
  * @param radiusReduction Factor by which the photon-gather radius shrinks between iterations
  *                        (0.0-1.0, exclusive); not a colour alpha. Named `alpha` before
  *                        manifest 2.0.0 (menger#95).
  * @param intensity Factor the caustic radiance is multiplied by before tone mapping, in
  *                  (0, 100]; 1.0 is the unscaled look. The display clamps after the tone map,
  *                  so the shown brightness does not scale with it. More photons or iterations
  *                  only lower the noise, they do not brighten the caustics (usability review
  *                  F69).
  */
case class Caustics(
  enabled: Boolean = true,
  photonsPerIteration: Int = 100000,
  iterations: Int = 10,
  initialRadius: Option[Float] = None,
  radiusReduction: Float = 0.7f,
  intensity: Float = Caustics.DefaultIntensity
):
  // Delegate validation to CausticsConfig — single source of constraint definitions.
  toCausticsConfig
  require(
    Caustics.isValidIntensity(intensity),
    s"Caustics.intensity must be in (0, ${Caustics.MaxIntensity.toInt}], got $intensity")

  def toCausticsConfig: OptiXCausticsConfig =
    OptiXCausticsConfig(
      enabled, photonsPerIteration, iterations,
      initialRadius.getOrElse(OptiXCausticsConfig.AutoRadius), radiusReduction)

object Caustics:
  val DefaultIntensity: Float = 1.0f

  /** The renderer's own limit (`OptiXRenderer.MaxCausticsIntensity`, not visible from here);
    * CausticsSuite fails if the two drift apart. */
  val MaxIntensity: Float = 100f

  def isValidIntensity(intensity: Float): Boolean =
    intensity >= java.lang.Float.MIN_NORMAL && intensity <= MaxIntensity

  /** Disabled caustics (no photon mapping) */
  val Disabled: Caustics = Caustics(enabled = false)

  /** Default caustics configuration (explicit gather radius; bare `Caustics()` auto-derives) */
  val Default: Caustics = Caustics(initialRadius = Some(1.0f))

  /** High quality caustics with more photons and iterations */
  val HighQuality: Caustics = Caustics(
    photonsPerIteration = 500000,
    iterations = 20,
    initialRadius = Some(1.0f),
    radiusReduction = 0.8f
  )
