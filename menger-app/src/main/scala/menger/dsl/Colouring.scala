package menger.dsl

import menger.spec.ColouringSpec

/** A per-vertex colour for a projected nD object (menger#192): `colouring = Some(...)` on the
  * objects that take one. The colour multiplies the object's material colour and alpha, per
  * vertex and interpolated across each face; alpha 0 is transparent, 1 opaque. Every component
  * of the returned `Color` must be in [0, 1], as for any `Color`.
  *
  * Both constructors take a function of a vertex's way through the projection, in units of the
  * object's `size` (like the view's eye and screen, so an object of any size is coloured the
  * same):
  *  - [[Colouring.coordinates]]: the vertex's coordinates `p` before projection, `p(0)` x,
  *    `p(1)` y, `p(2)` z, `p(3)` w, `p(4)` v, ... They are the coordinates the first projection
  *    stage receives, after the view's rotations, so they change as the view turns. There is one
  *    per dimension of the view: the object's dimension for the default view, the
  *    `ProjectionSpec`'s dimension when it lifts the object into a higher one.
  *  - [[Colouring.eyeDistances]]: the vertex's eye distance `d` at each down-projection,
  *    `d(0)` at the first projection applied (from the highest dimension) to `d.last` at the
  *    4D to 3D projection. The eye distance at a stage is the stage's eye minus the coordinate
  *    the stage drops (`eye - w` for 4D to 3D); it is the perspective denominator, so it is
  *    small for a vertex near the eye, which a stage magnifies, and large for one far away.
  *    A vertex at or behind a stage's eye is not drawn, so every `d` is positive.
  *
  * A colouring needs the CPU projection, and an object with one is rebuilt whenever its view
  * changes (every frame of an animation that turns it). */
sealed trait Colouring:
  def toSpec: ColouringSpec

object Colouring:

  private final case class OfCoordinates(colour: IndexedSeq[Float] => Color) extends Colouring:
    def toSpec: ColouringSpec = ColouringSpec.Coordinates(p => colour(p).toCommonColor)

  private final case class OfEyeDistances(colour: IndexedSeq[Float] => Color) extends Colouring:
    def toSpec: ColouringSpec = ColouringSpec.EyeDistances(d => colour(d).toCommonColor)

  /** The colour of a vertex as a function of its coordinates `p` before projection. */
  def coordinates(colour: IndexedSeq[Float] => Color): Colouring = OfCoordinates(colour)

  /** The colour of a vertex as a function of its eye distances `d`, one per down-projection. */
  def eyeDistances(colour: IndexedSeq[Float] => Color): Colouring = OfEyeDistances(colour)
