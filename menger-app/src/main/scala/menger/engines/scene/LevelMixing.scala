package menger.engines.scene

import io.github.lene.optix.OptiXRenderer
import menger.common.Material
import menger.geometry.LevelMix
import menger.geometry.MengerRenderer
import menger.spec.ObjectSpec
import menger.spec.ObjectType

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
  * The cost of the band: a fractional object in it is three renders per accumulation frame (plain,
  * lower, upper), where just outside it it is one below the switch and two above, and the renders
  * of several objects multiply (`LevelMix.worldCount`). The triangles held double. A scene that
  * fits the budgets outside the band can therefore be refused inside it: two fractional objects
  * in the band at accumulation 16 are 9 x 16 = 144 renders against a budget of 128. An animation
  * that takes an IOR through the band must be judged at its worst frame.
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

  def isFractional(level: Float): Boolean = level != level.floor

  /** The weight of the refractive side: 0 up to `BlendFromIor`, 1 from `BlendToIor`, between
    * them a smoothstep of the IOR. */
  def refractiveShare(material: Material): Float =
    val x = ((material.ior - BlendFromIor) / (BlendToIor - BlendFromIor)).max(0f).min(1f)
    x * x * (SmoothstepCurve - SmoothstepSlope * x)

  /** Whether both sides of the material weigh something, so that an object in it is drawn on
    * both: a share of less than `LevelMix.NegligibleWeight` is the plain side, a share of more
    * than 1 minus that the refractive one. */
  def blends(material: Material): Boolean =
    val share = refractiveShare(material)
    share >= LevelMix.NegligibleWeight && share <= 1.0 - LevelMix.NegligibleWeight

  /** The material as drawn without refraction: the IOR capped at the switch. */
  def plainSide(material: Material): Material =
    material.copy(ior = material.ior.min(RefractiveIor))

  /** The material as drawn with refraction: the IOR raised just above the switch. */
  def refractiveSide(material: Material): Material =
    material.copy(ior = material.ior.max(Math.nextUp(RefractiveIor)))

  /** Whether an object at `level` in `material` is drawn as two levels. */
  def appliesTo(level: Option[Float], material: Material): Boolean =
    level.exists(isFractional) && isRefractive(material)

  /** The sponges that cross the switch as a blend: the triangle-mesh ones, with a level. The
    * recursive-IAS sponge and the instanced 4D fractals keep the sharp switch. */
  def isBlendable(spec: ObjectSpec): Boolean =
    spec.level.isDefined && !ObjectType.isRecursiveIASSponge(spec.objectType) &&
      !ObjectType.isIFS4D(spec.objectType) &&
      (ObjectType.isSponge(spec.objectType) || ObjectType.is4DSponge(spec.objectType) ||
        ObjectType.isNdSponge(spec.objectType))

  /** Whether the object is drawn on both sides of the switch: a blendable one whose material
    * is inside the band. */
  def blendsAcrossSwitch(spec: ObjectSpec): Boolean =
    isBlendable(spec) && blends(MaterialExtractor.extract(spec))

  /** How an object's alternatives are laid out, which is what a change of material can change:
    * `Unmixed` is drawn as it is (a fractional level as level n+1 and the caps of level n),
    * `Refractive` as its two whole levels, `Blended` as its plain and its refractive side. A
    * frame that keeps an object's class keeps its instances; a frame that changes it rebuilds
    * them (the switch of the fractional method, menger#191). */
  enum MixClass:
    case Unmixed, Refractive, Blended

  def mixClassOf(spec: ObjectSpec): MixClass =
    if blendsAcrossSwitch(spec) then MixClass.Blended
    else if appliesTo(spec.level, MaterialExtractor.extract(spec)) then MixClass.Refractive
    else MixClass.Unmixed

  // The refractive side's weight, if the object is mixed at all.
  private def shareOf(spec: ObjectSpec): Option[Float] =
    val material = MaterialExtractor.extract(spec)
    if blendsAcrossSwitch(spec) then Some(refractiveShare(material))
    else Option.when(appliesTo(spec.level, material))(1f)

  /** The mix of the object, `None` if it is drawn unmixed; `plain` is the instances of its plain
    * side, `lower` and `upper` those of level n and n + 1 of its refractive side (a whole level
    * is `lower`). */
  def mixOf(
    spec: ObjectSpec, plain: Seq[InstanceId], lower: Seq[InstanceId], upper: Seq[InstanceId]
  ): Option[LevelMix] =
    for
      level <- spec.level
      share <- shareOf(spec)
    yield LevelMix(lower.toVector, upper.toVector, level - level.floor, plain.toVector, share)

  /** How many alternatives the renderer renders for the object: none if it is drawn unmixed,
    * else its two levels, or (inside the band) its plain side and its refractive side, the latter
    * as two levels if the level is fractional. */
  def alternativeCount(spec: ObjectSpec): Int =
    mixOf(spec, Nil, Nil, Nil).fold(0)(_.alternatives.size)

  /** The renderer to register mixed objects with, if it can mix. */
  def mixer(renderer: OptiXRenderer): Option[MengerRenderer] = renderer match
    case menger: MengerRenderer => Some(menger)
    case _ => None

  /** Registers the mix of the object, if it has one. */
  def register(
    mixer: MengerRenderer, spec: ObjectSpec,
    plain: Seq[InstanceId], lower: Seq[InstanceId], upper: Seq[InstanceId]
  ): Unit =
    mixOf(spec, plain, lower, upper).foreach(mixer.addLevelMix)
