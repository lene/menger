package menger.geometry

import io.github.lene.optix.InstanceId

/** An object drawn as up to three alternatives that [[MengerRenderer]] renders separately and
  * mixes.
  *
  * The two whole levels of a fractional-level object: `lower` (the instance ids of level n)
  * with weight 1 - fraction, `upper` (level n+1) with weight fraction. Each render shows one
  * level of every such object, so no light path meets both levels of one object. Fading one
  * level in the same render as the other cannot work for glass: a refractive surface shows what
  * lies behind it at any strength (usability review 2026-10, session 4, F85; decided by user
  * 2026-10-14: linear mix, rendering twice). A whole level is `lower` at fraction 0.
  *
  * Near the refractive switch (IOR 1.05) the object has a third alternative, `plain`: its
  * drawing without refraction, of weight 1 - `share`, so that `lower` and `upper` share the
  * weight `share` between them. This lets a material cross the switch as a fade of two images
  * instead of a jump (lene/optix-jni#137). A `share` of 1 has no plain drawing.
  *
  * A group may be empty (a mesh clipped to nothing draws nothing): its alternative then shows
  * nothing of the object, as before. An alternative whose weight is below `NegligibleWeight`
  * is not rendered, and the others' weights are scaled to sum to 1; its instances stay in
  * `instances`, hidden in every render. */
final case class LevelMix(
  lower: Vector[InstanceId],
  upper: Vector[InstanceId],
  fraction: Float,
  plain: Vector[InstanceId] = Vector.empty,
  share: Float = 1f
):
  require(
    fraction >= 0f && fraction <= 1f, s"a level mix needs a fraction in [0, 1], got $fraction")
  require(share > 0f && share <= 1f, s"a level mix needs a share in (0, 1], got $share")

  private def groups: Vector[Vector[InstanceId]] = Vector(plain, lower, upper)

  // Indices into `groups` of the alternatives that are rendered.
  private def rendered: Vector[Int] =
    LevelMix.renderedAlternatives(LevelMix.groupWeights(fraction, share))

  /** The rendered alternatives, with their weights, which sum to 1. */
  def alternatives: Vector[(Vector[InstanceId], Double)] =
    rendered.zip(LevelMix.weightsOf(fraction, share)).map((index, weight) =>
      (groups(index), weight))

  /** Every instance of the object: the renderer hides each in the renders that do not show its
    * alternative. */
  def instances: Vector[InstanceId] = groups.flatten

  /** Which of `instances` a render shows when it shows rendered alternative `chosen`. */
  def visibility(chosen: Int): Vector[Boolean] =
    groups.zipWithIndex.flatMap((group, index) => group.map(_ => index == rendered(chosen)))

  def contains(instanceId: InstanceId): Boolean = instances.contains(instanceId)

  def withFraction(newFraction: Float): LevelMix = copy(fraction = newFraction)

object LevelMix:

  /** Up to this many mixed objects of two alternatives each, every combination is rendered:
    * 2^k renders, exact. Beyond, the first-order sum (k + 1 renders), exact where no light path
    * meets two of the objects. */
  val MaxExactMixes = 4

  /** An alternative lighter than this is left out: it changes no pixel by more than a
    * thousandth, and counting it would cost a render at the edge of a band. */
  val NegligibleWeight = 1e-3

  private val MaxExactWorlds = 1L << MaxExactMixes
  private val ByteMask = 0xff
  private val MaxChannel = 255L

  // Weights of the groups (plain, lower, upper), before the negligible ones are left out.
  private def groupWeights(fraction: Float, share: Float): Vector[Double] =
    Vector(1.0 - share, share.toDouble * (1.0 - fraction), share.toDouble * fraction)

  private def renderedAlternatives(weights: Vector[Double]): Vector[Int] =
    weights.indices.filter(weights(_) >= NegligibleWeight).toVector

  /** The weights of the rendered alternatives of an object at this level fraction and share
    * (`LevelMix.alternatives`), scaled to sum to 1. */
  def weightsOf(fraction: Float, share: Float): Vector[Double] =
    val weights = groupWeights(fraction, share)
    val kept = renderedAlternatives(weights).map(weights)
    kept.map(_ / kept.sum)

  // Saturating, so that a scene of any number of objects is judged and never overflows.
  private def isExact(alternativeCounts: Seq[Int]): Boolean =
    alternativeCounts.foldLeft(1L)((product, n) => math.min(product * n, MaxExactWorlds + 1L)) <=
      MaxExactWorlds

  /** The number of renders a frame needs for objects with these numbers of alternatives. */
  def worldCount(alternativeCounts: Seq[Int]): Long =
    if isExact(alternativeCounts) then alternativeCounts.map(_.toLong).product
    else 1L + alternativeCounts.map(n => (n - 1).toLong).sum

  /** The renders one frame needs for objects whose alternatives have these weights: per render,
    * which alternative each object shows, and the render's weight. Every combination while
    * their number is at most 2^`MaxExactMixes`; beyond, the first-order sum. */
  def alternativeWorlds(weights: Vector[Vector[Double]]): Vector[(Vector[Int], Double)] =
    if isExact(weights.map(_.size)) then
      weights.foldLeft(Vector((Vector.empty[Int], 1.0))) { (partial, objectWeights) =>
        for
          (choice, weight) <- partial
          (w, alternative) <- objectWeights.zipWithIndex
        yield (choice :+ alternative, weight * w)
      }
    else
      // Every object in its heaviest alternative (its base), plus one render per other
      // alternative with only that object changed:
      // (1 - sum w) * base + sum w_ia * (only i in a) = base + sum w_ia * (difference).
      val bases = weights.map(w => w.indexOf(w.max))
      val others = for
        (objectWeights, i) <- weights.zipWithIndex
        (w, alternative)   <- objectWeights.zipWithIndex if alternative != bases(i)
      yield (bases.updated(i, alternative), w)
      (bases, 1.0 - others.map(_._2).sum) +: others

  /** The weighted sum of same-size RGBA images, rounded and clamped to 0..255 (the first-order
    * sum can weight a render negatively). optix-jni's `renderMix` mixes the same way on the
    * native side; this is the oracle its result is tested against. */
  def mix(images: Seq[(Array[Byte], Double)]): Array[Byte] =
    val length = images.head._1.length
    require(images.forall(_._1.length == length), "all images of a level mix must have one size")
    val sum = new Array[Double](length)
    images.foreach { (image, weight) =>
      (0 until length).foreach(i => sum(i) += (image(i) & ByteMask) * weight)
    }
    sum.map(v => math.max(0L, math.min(MaxChannel, math.round(v))).toByte)
