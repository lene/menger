package menger.geometry

import io.github.lene.optix.InstanceId

/** An object drawn as several alternatives that [[MengerRenderer]] renders separately and mixes.
  *
  * The two whole levels of a fractional-level object: `lower` (the instance ids of level n)
  * with weight 1 - fraction, `upper` (level n+1) with weight fraction. Each render shows one
  * level of every such object, so no light path meets both levels of one object. Fading one
  * level in the same render as the other cannot work for glass: a refractive surface shows what
  * lies behind it at any strength (usability review 2026-10, session 4, F85; decided by user
  * 2026-10-14: linear mix, rendering twice).
  *
  * Near the refractive switch (IOR 1.05) the object has a third alternative, `plain`: its
  * drawing without refraction, of weight 1 - `share`, so that `lower` and `upper` share the
  * weight `share` between them. This lets a material cross the switch as a fade of two images
  * instead of a jump (lene/optix-jni#137). A `share` of 1 has no plain drawing. An object
  * without levels has one whole refractive drawing as `upper`, at `fraction` 1. */
final case class LevelMix(
  lower: Vector[InstanceId],
  upper: Vector[InstanceId],
  fraction: Float,
  plain: Vector[InstanceId] = Vector.empty,
  share: Float = 1f
):
  require(
    fraction >= 0f && fraction <= 1f && lower.nonEmpty == (fraction < 1f) &&
      upper.nonEmpty == (fraction > 0f),
    s"a level mix needs a fraction in (0, 1) with both levels, or 0 or 1 with one, got $fraction"
  )
  require(share > 0f && share <= 1f, s"a level mix needs a share in (0, 1], got $share")
  require(plain.nonEmpty == (share < 1f), "a level mix has a plain drawing exactly when share < 1")

  /** The drawings that are alternatives of each other, with their weights, which sum to 1. */
  def alternatives: Vector[(Vector[InstanceId], Double)] =
    Vector(
      (plain, 1.0 - share),
      (lower, share.toDouble * (1.0 - fraction)),
      (upper, share.toDouble * fraction)
    ).filter(_._1.nonEmpty)

  /** The instances of all alternatives, in the order of `alternatives`. */
  def instances: Vector[InstanceId] = alternatives.flatMap(_._1)

  /** Which of `instances` a render shows when it shows alternative `chosen`. */
  def visibility(chosen: Int): Vector[Boolean] =
    alternatives.zipWithIndex.flatMap((alternative, index) =>
      alternative._1.map(_ => index == chosen))

  def contains(instanceId: InstanceId): Boolean = instances.contains(instanceId)

  def withFraction(newFraction: Float): LevelMix =
    if lower.nonEmpty && upper.nonEmpty then copy(fraction = newFraction) else this

object LevelMix:

  /** Up to this many mixed objects of two alternatives each, every combination is rendered:
    * 2^k renders, exact. Beyond, the first-order sum (k + 1 renders), exact where no light path
    * meets two of the objects. */
  val MaxExactMixes = 4

  private val MaxExactWorlds = 1 << MaxExactMixes
  private val ByteMask = 0xff
  private val MaxChannel = 255L

  /** The renders one frame needs for objects with these fractions: per render, which objects
    * show their upper level, and the render's weight. */
  def worlds(fractions: Vector[Float]): Vector[(Vector[Boolean], Double)] =
    alternativeWorlds(fractions.map(f => Vector(1.0 - f, f.toDouble))).map((choice, weight) =>
      (choice.map(_ == 1), weight))

  /** The renders one frame needs for objects whose alternatives have these weights: per render,
    * which alternative each object shows, and the render's weight. Every combination while
    * their number is at most 2^`MaxExactMixes`; beyond, the first-order sum. */
  def alternativeWorlds(weights: Vector[Vector[Double]]): Vector[(Vector[Int], Double)] =
    if weights.map(_.size).product <= MaxExactWorlds then
      weights.foldLeft(Vector((Vector.empty[Int], 1.0))) { (partial, objectWeights) =>
        for
          (choice, weight) <- partial
          (w, alternative) <- objectWeights.zipWithIndex
        yield (choice :+ alternative, weight * w)
      }
    else
      // All first alternatives, plus one render per other alternative with only that object
      // changed: (1 - sum w) * base + sum w_ia * (only i in a) = base + sum w_ia * (difference).
      val others = for
        (objectWeights, i) <- weights.zipWithIndex
        (w, alternative)   <- objectWeights.zipWithIndex.tail
      yield (Vector.tabulate(weights.size)(j => if j == i then alternative else 0), w)
      (Vector.fill(weights.size)(0), 1.0 - others.map(_._2).sum) +: others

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
