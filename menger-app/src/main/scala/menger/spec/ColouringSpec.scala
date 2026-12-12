package menger.spec

import menger.common.Color

/** What a vertex looks like on its way down through its view, in absolute units (menger#192):
  * the vertex in the object's own frame (after its per-axis scale, before the view's turns),
  * as the first projection stage receives it (after the turns, one per dimension of the view)
  * and its eye distance at each stage, the first stage applied first. */
final case class VertexValues(
  objectCoordinates: IndexedSeq[Float],
  viewCoordinates: IndexedSeq[Float],
  eyeDistances: IndexedSeq[Float]
)

/** A user-defined colour for every vertex of a projected nD object (menger#192), multiplying the
  * material's colour and alpha (alpha 0 = transparent, 1 = opaque). It is a function of one
  * of the three things in [[VertexValues]], in units of the object's `size` like the view's eye
  * and screen (menger#66), so the same colouring suits an object of any size.
  *
  * The function is not comparable: two colourings are equal only if they hold the same function
  * instance. */
sealed trait ColouringSpec:
  /** How the scene snapshot and error messages name the kind of colouring. */
  def kind: String

  /** The name the DSL's function gives its argument: `p` for coordinates, `d` for distances. */
  def argumentName: String

  def colour: IndexedSeq[Float] => Color

  /** The values the function is given for a vertex of an object of this `size`. */
  def argumentOf(values: VertexValues, size: Float): IndexedSeq[Float]

  def colourOf(values: VertexValues, size: Float): Color = colour(argumentOf(values, size))

object ColouringSpec:
  val ObjectCoordinatesKind = "objectCoordinates"
  val ViewCoordinatesKind = "viewCoordinates"
  val EyeDistancesKind = "eyeDistances"

  private val CoordinatesArgument = "p"
  private val DistancesArgument = "d"

  /** `colour` of the vertex in the object's own frame: the colours turn with the object. */
  final case class ObjectCoordinates(colour: IndexedSeq[Float] => Color) extends ColouringSpec:
    val kind: String = ObjectCoordinatesKind
    val argumentName: String = CoordinatesArgument

    def argumentOf(values: VertexValues, size: Float): IndexedSeq[Float] =
      unitsOfSize(values.objectCoordinates, size)

  /** `colour` of the vertex as the first projection stage receives it: the colours stay fixed
    * in space as the view turns. */
  final case class ViewCoordinates(colour: IndexedSeq[Float] => Color) extends ColouringSpec:
    val kind: String = ViewCoordinatesKind
    val argumentName: String = CoordinatesArgument

    def argumentOf(values: VertexValues, size: Float): IndexedSeq[Float] =
      unitsOfSize(values.viewCoordinates, size)

  /** `colour` of the vertex's eye distance at each down-projection, `d(0)` the first stage. */
  final case class EyeDistances(colour: IndexedSeq[Float] => Color) extends ColouringSpec:
    val kind: String = EyeDistancesKind
    val argumentName: String = DistancesArgument

    def argumentOf(values: VertexValues, size: Float): IndexedSeq[Float] =
      unitsOfSize(values.eyeDistances, size)

  // A size that is not positive and finite (only a CLI spec can have one) leaves the values as
  // they are, as ObjectSpec.effectiveProjection4D leaves the view.
  private def unitsOfSize(values: IndexedSeq[Float], size: Float): IndexedSeq[Float] =
    if size > 0f && size.isFinite then values.map(_ / size) else values
