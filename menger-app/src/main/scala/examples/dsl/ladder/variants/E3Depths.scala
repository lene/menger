package examples.dsl.ladder.variants

import examples.dsl.ladder.Choreography
import examples.dsl.ladder.Choreography.Kind
import examples.dsl.ladder.DimensionLadder
import examples.dsl.ladder.Look
import menger.dsl.ResourceLimits
import menger.dsl.Scene
import menger.dsl.SpongeType
import menger.objects.higher_d.NdSpongeVariant

/** How deep every breath goes (menger#167): the ladder with other breath depths, at the default
  * top (6), on its own natural cycle and with a rest depth measured over it. A sheet shows the
  * `moments` of the variant by column: `--scene examples.dsl.ladder.variants.E3D4 --at 0,1,2,3`. */
final case class DepthVariant(depths: Map[Int, Int], moments: Vector[Moment],
    sponge3D: SpongeType = SpongeType.VolumeFilling):
  val top: Int = DimensionLadder.topDimension

  val cycle: Float = Choreography.naturalCycle(top, depths)

  val timeline: Choreography = Choreography(cycle, top, depths)

  val look: Look =
    Look.default.copy(depths = depths, sponge3D = sponge3D).withMeasuredRestDepth(top)

  def scene(t: Float): Scene =
    DimensionLadder.sceneAt(Moment.ofColumn(timeline, moments)(t), cycle, top, look)

object DepthVariant:
  /** The 3D sheet: the 3D breath at u = 0.1, 0.25, 0.4 and 0.5. */
  val breath3D: Vector[Moment] = Vector(0.1f, 0.25f, 0.4f, 0.5f).map(Moment(Kind.Breath, 3, _))

  /** The nD sheet: the 4D, 5D and 6D breath at u = 0.25 and 0.5, two columns each. */
  val breathN: Vector[Moment] =
    for n <- Vector(4, 5, 6); u <- Vector(0.25f, 0.5f) yield Moment(Kind.Breath, n, u)

  /** Today's 3D depth (5) with the given depths of the 4D, 5D and 6D breath. */
  def nd(four: Int, five: Int, six: Int): Map[Int, Int] =
    Look.defaultDepths ++ Map(4 -> four, 5 -> five, 6 -> six)

  /** Each dimension at the most `ResourceLimits` admits for its surface sponge now. */
  def limit: Map[Int, Int] =
    Look.defaultDepths ++
      (4 to 6).map(n => n -> ResourceLimits.ndSpongeLevel(NdSpongeVariant.Surface, n).max)

  private def today: Map[Int, Int] = Look.defaultDepths

  // The rows of the two sheets, in order. Each is built on demand: a variant measures its rest
  // depth over its whole cycle, which a render process of one row should not do for the others.
  private val rows: List[(String, () => DepthVariant)] = List(
    "E3D5" -> (() => DepthVariant(today, breath3D)),
    "E3D4" -> (() => DepthVariant(today + (3 -> 4), breath3D)),
    "E3D3" -> (() => DepthVariant(today + (3 -> 3), breath3D)),
    "E3Ias7" -> (() => DepthVariant(today + (3 -> 7), breath3D, SpongeType.RecursiveIAS)),
    // E3D3's pose and levels drawn by the instanced builder: whether the type itself shows
    "E3Ias3" -> (() => DepthVariant(today + (3 -> 3), breath3D, SpongeType.RecursiveIAS)),
    "E3Shallow" -> (() => DepthVariant(nd(2, 1, 1), breathN)),
    "E3Mid" -> (() => DepthVariant(nd(3, 2, 1), breathN)),
    "E3Today" -> (() => DepthVariant(nd(4, 3, 2), breathN)),
    "E3Limit" -> (() => DepthVariant(limit, breathN))
  )

  val names: List[String] = rows.map(_._1)

  def named(name: String): DepthVariant = rows.toMap.apply(name)()

object E3D5:
  private val variant = DepthVariant.named("E3D5")
  def scene(t: Float): Scene = variant.scene(t)

object E3D4:
  private val variant = DepthVariant.named("E3D4")
  def scene(t: Float): Scene = variant.scene(t)

object E3D3:
  private val variant = DepthVariant.named("E3D3")
  def scene(t: Float): Scene = variant.scene(t)

object E3Ias7:
  private val variant = DepthVariant.named("E3Ias7")
  def scene(t: Float): Scene = variant.scene(t)

object E3Shallow:
  private val variant = DepthVariant.named("E3Shallow")
  def scene(t: Float): Scene = variant.scene(t)

object E3Mid:
  private val variant = DepthVariant.named("E3Mid")
  def scene(t: Float): Scene = variant.scene(t)

object E3Today:
  private val variant = DepthVariant.named("E3Today")
  def scene(t: Float): Scene = variant.scene(t)

object E3Limit:
  private val variant = DepthVariant.named("E3Limit")
  def scene(t: Float): Scene = variant.scene(t)

object E3Ias3:
  private val variant = DepthVariant.named("E3Ias3")
  def scene(t: Float): Scene = variant.scene(t)
