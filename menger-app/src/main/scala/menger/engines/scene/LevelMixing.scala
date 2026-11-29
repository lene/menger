package menger.engines.scene

import io.github.lene.optix.OptiXRenderer
import menger.common.Material
import menger.geometry.LevelMix
import menger.geometry.MengerRenderer

/** Which sponge objects are drawn as alternatives that the renderer mixes ([[LevelMix]]).
  *
  * Fractional-level objects in a refractive material are drawn as their two whole levels,
  * instead of fading level n's hole caps over level n+1 in one render: a glass cap shows level
  * n+1's new tunnels behind it at any strength, so the level jumped at the integer (usability
  * review 2026-10, session 4, F85). An opaque cap hides what lies behind it, so fading it already
  * mixes the two levels in one render (measured pixel for pixel, 2026-10-14).
  *
  * A material whose IOR crosses the refractive switch, as a breath from metal to glass does,
  * would jump there: the shader takes another path and the level hand-over changes. So within
  * a band of IOR round the switch the object is drawn both ways, its plain side (no refraction,
  * caps fading) and its refractive side (two whole levels), and the renderer mixes the two with
  * a weight that rises smoothly through the band (lene/optix-jni#137). Outside the band an object
  * is drawn as before.
  *
  * Only a [[MengerRenderer]] can mix; with a plain renderer the caps stay. */
object LevelMixing:

  // A face refracts above this IOR -- the threshold the triangle shader (is_refractive) and the
  // caustics photon targets use.
  val RefractiveIor = 1.05f

  // The band of IOR in which an object is drawn on both sides of the switch. In the ladder's
  // linear breath (IOR = 1 + bell / 2) it is bell 0.05 to 0.2, with the switch at 0.1.
  val BlendFromIor = 1.025f
  val BlendToIor = 1.10f

  private val SmoothstepSlope = 2f
  private val SmoothstepCurve = 3f

  def isRefractive(material: Material): Boolean = material.ior > RefractiveIor

  /** The weight of the refractive side: 0 up to `BlendFromIor`, 1 from `BlendToIor`, between
    * them a smoothstep of the IOR. */
  def refractiveShare(material: Material): Float =
    val x = ((material.ior - BlendFromIor) / (BlendToIor - BlendFromIor)).max(0f).min(1f)
    x * x * (SmoothstepCurve - SmoothstepSlope * x)

  /** Whether the material is inside the band, so that an object in it is drawn on both sides. */
  def blends(material: Material): Boolean =
    val share = refractiveShare(material)
    share > 0f && share < 1f

  /** The material as drawn without refraction: the IOR capped at the switch. */
  def plainSide(material: Material): Material =
    material.copy(ior = material.ior.min(RefractiveIor))

  /** The material as drawn with refraction: the IOR raised just above the switch. */
  def refractiveSide(material: Material): Material =
    material.copy(ior = material.ior.max(Math.nextUp(RefractiveIor)))

  /** Whether an object at `level` in `material` is drawn as two levels. */
  def appliesTo(level: Option[Float], material: Material): Boolean =
    level.exists(l => l != l.floor) && isRefractive(material)

  /** How many alternatives the renderer mixes for an object at `level` in `material`: none, its
    * two levels, or (inside the band) its plain side and its refractive side, the latter as two
    * levels if the level is fractional. */
  def alternativeCount(level: Option[Float], material: Material): Int =
    val fractional = level.exists(l => l != l.floor)
    if level.isEmpty then 0
    else if blends(material) then (if fractional then 3 else 2)
    else if appliesTo(level, material) then 2
    else 0

  /** The renderer to register mixed objects with, if it can mix. */
  def mixer(renderer: OptiXRenderer): Option[MengerRenderer] = renderer match
    case menger: MengerRenderer => Some(menger)
    case _ => None

  /** Registers an object at fractional `level` whose level n is drawn by the instances `lower`
    * and whose level n+1 by `upper`. */
  def register(mixer: MengerRenderer, lower: Seq[InstanceId], upper: Seq[InstanceId], level: Float): Unit =
    mixer.addLevelMix(LevelMix(lower.toVector, upper.toVector, level - level.floor))

  /** Registers an object in the band: its plain side by `plain`, its refractive side by `lower`
    * and `upper` (a whole level has only `upper`), and the weight of the refractive side. */
  def registerBlended(
    mixer: MengerRenderer, plain: Seq[InstanceId], lower: Seq[InstanceId], upper: Seq[InstanceId],
    level: Float, share: Float
  ): Unit =
    val fraction = if lower.isEmpty then 1f else level - level.floor
    mixer.addLevelMix(
      LevelMix(lower.toVector, upper.toVector, fraction, plain.toVector, share))
