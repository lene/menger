package menger.spec

import menger.common.Color

/** A user-defined colour for every vertex of a projected nD object (menger#192), multiplying the
  * material's colour and alpha (alpha 0 = transparent, 1 = opaque). It is a function of the
  * vertex's way through its view, in units of the object's `size` like the view's eye and screen
  * (menger#66), so the same colouring suits an object of any size.
  *
  * The function is not comparable: two colourings are equal only if they are the same instance. */
sealed trait ColouringSpec:
  /** How the scene snapshot names the kind of colouring. */
  def kind: String

  /** The colour of a vertex whose coordinates (as the first projection stage receives them,
    * after the view's turns) and eye distances (one per stage, the first stage first) are given
    * in absolute units, for an object of this `size`. */
  def colourOf(coordinates: IndexedSeq[Float], eyeDistances: IndexedSeq[Float], size: Float): Color

object ColouringSpec:
  val CoordinatesKind = "coordinates"
  val EyeDistancesKind = "eyeDistances"

  /** `colour` of the vertex's coordinates before projection: `x, y, z, w, ...`. */
  final case class Coordinates(colour: IndexedSeq[Float] => Color) extends ColouringSpec:
    val kind: String = CoordinatesKind

    def colourOf(
      coordinates: IndexedSeq[Float], eyeDistances: IndexedSeq[Float], size: Float
    ): Color = colour(unitsOfSize(coordinates, size))

  /** `colour` of the vertex's eye distance at each down-projection, `d(0)` the first stage. */
  final case class EyeDistances(colour: IndexedSeq[Float] => Color) extends ColouringSpec:
    val kind: String = EyeDistancesKind

    def colourOf(
      coordinates: IndexedSeq[Float], eyeDistances: IndexedSeq[Float], size: Float
    ): Color = colour(unitsOfSize(eyeDistances, size))

  // A size that is not positive and finite (only a CLI spec can have one) leaves the values as
  // they are, as ObjectSpec.effectiveProjection4D leaves the view.
  private def unitsOfSize(values: IndexedSeq[Float], size: Float): IndexedSeq[Float] =
    if size > 0f && size.isFinite then values.map(_ / size) else values
