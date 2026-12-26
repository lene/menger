package menger.dsl

import menger.common.CausticsConfig
import menger.common.RenderLimits
import menger.objects.higher_d.NdSponge
import menger.spec.ProjectionSpec

/** Every bound a DSL field has, declared once (review 2026-10-14, menger#114, msa#28): the DSL
  * constructors' `require`s check against it and `ManifestGenerator` exports it, so the agent
  * sees every cap the renderer enforces. Before, the bounds lived in `require`s and again, by
  * hand, in string-keyed tables in `DslSemantics` -- and caps such as `IBL.samples` (1-8) or
  * `RenderSettings.aaMaxDepth` (1-4) were in the `require`s only, invisible to the agent.
  * The numbers themselves stay in `ResourceLimits` and the renderer's own config types. */
object FieldConstraints:

  /** A field's bounds: values outside [min, max] are rejected, `warnAt` and above is slow. */
  final case class Bounds(min: Option[Double], max: Option[Double], warnAt: Option[Double] = None):
    /** NaN is in no range: every comparison with it is false, which is how it used to slip past
      * the `>` guards of the level caps and the scene cost (menger#142). Infinity is in a range
      * that has no bound on its side (`Occlusion.radius` means unlimited by it). */
    def admits(value: Double): Boolean =
      !value.isNaN && min.forall(value >= _) && max.forall(value <= _)

    /** What the value must be, for the message of a rejection (`Size must be positive, got 0`). */
    def expectation: String = (min, max) match
      case (Some(lo), Some(hi)) => s"in [${Bounds.shown(lo)}, ${Bounds.shown(hi)}]"
      case (Some(lo), None) if lo == Bounds.PositiveMin => "positive"
      case (Some(lo), None) if lo == 0d => "non-negative"
      case (Some(lo), None) => s">= ${Bounds.shown(lo)}"
      case (None, Some(hi)) => s"<= ${Bounds.shown(hi)}"
      case (None, None) => "a number"

    /** [[expectation]] for a value that must also be finite: infinity is a bound's miss, which
      * only a range without a bound on its side would let through. */
    def finiteExpectation: String = (min, max) match
      case (None, None)       => "finite"
      case (Some(_), Some(_)) => expectation
      case _                  => s"$expectation and finite"

  object Bounds:
    /** Exclusive zero, as the smallest normal float: `admits` is closed on both sides. */
    val PositiveMin: Double = java.lang.Float.MIN_NORMAL.toString.toDouble
    val Positive: Bounds = Bounds(Some(PositiveMin), None)
    val NonNegative: Bounds = Bounds(Some(0d), None)
    val Unit: Bounds = Bounds(Some(0d), Some(1d))
    /** Any number, but NaN: the bound of a field that has none, which the CLI still requires to
      * be finite. */
    val Any: Bounds = Bounds(None, None)

    def between(min: Double, max: Double): Bounds = Bounds(Some(min), Some(max))
    def level(limit: ResourceLimits.LevelLimit): Bounds =
      Bounds(Some(0d), Some(limit.max.toDouble), Some(limit.warnAt.toDouble))

    private[FieldConstraints] def shown(v: Double): String =
      if v == math.rint(v) then v.toLong.toString else v.toString

  /** The bounds the scene objects and materials have in common, which the DSL constructors and
    * the CLI's `ObjectSpecParser` both take, so that one cannot admit what the other refuses
    * (menger#142). Not in [[fields]]: they are not exported to the manifest, only enforced. */
  object Shared:
    val size: Bounds = Bounds.Positive
    val ior: Bounds = Bounds.NonNegative
    val roughness: Bounds = Bounds.Unit
    val metallic: Bounds = Bounds.Unit
    val specular: Bounds = Bounds.Unit
    val emission: Bounds = Bounds.NonNegative
    val filmThickness: Bounds = Bounds.NonNegative
    val dispersion: Bounds = Bounds.NonNegative
    /** The radius of a cone's base, a cylinder, a curve's tube. */
    val radius: Bounds = Bounds.Positive
    /** An L-system's turtle angle, in degrees. */
    val angle: Bounds = Bounds.Positive

  /** The `require` of a [[Shared]] bound: "`label` must be `expectation`, got `value`". */
  def requireShared(label: String, bounds: Bounds, value: Float): Unit =
    require(bounds.admits(value.toDouble), s"$label must be ${bounds.expectation}, got $value")

  /** [[requireShared]] for a field that must also be finite (infinity is past a bound that has
    * no upper end): "`label` must be positive and finite, got `value`". */
  def requireSharedFinite(label: String, bounds: Bounds, value: Float): Unit =
    require(
      value.isFinite && bounds.admits(value.toDouble),
      s"$label must be ${bounds.finiteExpectation}, got $value"
    )

  /** Bounds that depend on another field's value (`Sponge.level` on `spongeType`). */
  final case class BySubtype(field: String, values: Map[String, Bounds])

  /** A cap on the product of several fields of one type (`uSteps * vSteps`), which no per-field
    * bound can express. */
  final case class ProductCap(typeName: String, fields: List[String], max: Double)

  private val L = ResourceLimits

  /** The highest level any dimension allows: the bound the manifest shows. The constructor
    * checks the dimension's own maximum. */
  private def loosestNdSpongeLevel: ResourceLimits.LevelLimit =
    val limits = (NdSponge.MinDimension to NdSponge.MaxDimension).map(L.ndSpongeLevel)
    ResourceLimits.LevelLimit(limits.map(_.warnAt).max, limits.map(_.max).max)

  /** Per-variant level bounds, for the manifest's `limitsBy`; the field-level bound below is the
    * Mesh sponge's, the default variant. */
  val bySubtype: Map[(String, String), BySubtype] = Map(
    ("Sponge", "level") -> BySubtype("spongeType", Map(
      "Mesh"             -> Bounds.level(L.spongeLevel),
      "RecursiveIAS"     ->
        Bounds(Some(L.recursiveIasMinLevel.toDouble), Some(L.recursiveIasMaxLevel.toDouble))
    ))
  )

  val fields: Map[(String, String), Bounds] = Map(
    ("Sponge", "level") -> Bounds.level(L.spongeLevel),
    ("TesseractSponge", "level") -> Bounds.level(L.tesseractSpongeLevel),
    ("HypercubeSponge", "level") ->
      Bounds(Some(0d), Some(loosestNdSpongeLevel.max.toDouble)),
    ("HypercubeSponge", "dimension") ->
      Bounds.between(NdSponge.MinDimension.toDouble, NdSponge.MaxDimension.toDouble),
    ("HypercubeSponge", "maxCentreCoordinates") ->
      Bounds.between(1d, (NdSponge.MaxDimension - 1).toDouble),
    ("PentachoronGasket", "level") -> Bounds.between(0d, L.ifs4dMaxLevel.toDouble),
    ("Menger4D", "level") -> Bounds.between(0d, L.ifs4dMaxLevel.toDouble),
    ("HexadecachoronGasket", "level") -> Bounds.between(0d, L.ifs4dMaxLevel.toDouble),
    ("ProjectionSpec", "dimension") ->
      Bounds.between(ProjectionSpec.MinDimension.toDouble, ProjectionSpec.MaxDimension.toDouble),
    ("Hypercube", "dimension") ->
      Bounds.between(ProjectionSpec.MinDimension.toDouble, ProjectionSpec.MaxDimension.toDouble),
    ("LSystem", "iterations") -> Bounds.between(0d, L.lsystemMaxIterations.toDouble),
    ("ParametricSurface", "uSteps") -> Bounds.between(1d, L.parametricSurfaceMaxSamples.toDouble),
    ("ParametricSurface", "vSteps") -> Bounds.between(1d, L.parametricSurfaceMaxSamples.toDouble),
    ("RenderSettings", "accumulation") -> Bounds.between(1d, L.renderAccumulationMax.toDouble),
    ("Camera", "fov") -> Bounds.between(1d, 179d),
    ("Occlusion", "samples") -> Bounds.between(1d, L.ambientSamplesMax.toDouble),
    ("Occlusion", "radius") -> Bounds(Some(L.ambientRadiusMin.toString.toDouble), None),
    ("RenderSettings", "aaMaxDepth") -> Bounds.between(1d, 4d),
    ("RenderSettings", "aaThreshold") -> Bounds.between(0d, 1d),
    ("RenderSettings", "maxRayDepth") -> Bounds.between(1d, RenderLimits.MaxRayDepth.toDouble),
    ("IBL", "samples") -> Bounds.between(1d, 8d),
    ("AreaLight", "shadowSamples") -> Bounds.between(1d, 16d),
    ("Sun", "diameterDegrees") -> Bounds(None, Some(Sun.MaxDiameterDegrees.toDouble)),
    ("Caustics", "photonsPerIteration") ->
      Bounds.between(1d, CausticsConfig.MaxPhotonsPerIteration.toDouble),
    ("Caustics", "iterations") -> Bounds.between(1d, CausticsConfig.MaxIterations.toDouble),
    ("Caustics", "intensity") -> Bounds.between(Bounds.PositiveMin, Caustics.MaxIntensity.toDouble)
  )

  val products: List[ProductCap] = List(
    ProductCap("ParametricSurface", List("uSteps", "vSteps"), L.parametricSurfaceMaxSamples.toDouble)
  )

  /** Rejects `value` if it is outside `typeName.field`'s bounds -- the `require` a constructor
    * calls, with one message format for every field. */
  def check(typeName: String, field: String, value: Double): Unit =
    fields.get((typeName, field)).foreach { b =>
      require(b.admits(value), s"$typeName.$field must be ${describe(b)}, got ${shown(value)}")
    }

  /** A Float is judged by the decimal it was written as: 0.01f is not below 0.01. */
  def checkFloat(typeName: String, field: String, value: Float): Unit =
    check(typeName, field, value.toString.toDouble)

  private def describe(b: Bounds): String = (b.min, b.max) match
    case (Some(lo), Some(hi)) => s"${shown(lo)}-${shown(hi)}"
    case (Some(lo), None)     => s">= ${shown(lo)}"
    case (None, Some(hi))     => s"<= ${shown(hi)}"
    case _                    => "any value"

  private def shown(v: Double): String = Bounds.shown(v)
