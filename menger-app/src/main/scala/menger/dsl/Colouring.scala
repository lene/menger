package menger.dsl

import menger.spec.ColouringSpec

/** A per-vertex colour for a projected nD object (menger#192): `colouring = Some(...)` on the
  * objects that take one. The colour multiplies the object's material colour and alpha, per
  * vertex and interpolated across each face; alpha 0 is transparent, 1 opaque. Every component
  * of the returned `Color` must be in [0, 1], as for any `Color`: a function that computes
  * outside it fails when the mesh is built, naming the object and the argument.
  *
  * The constructors take a function of a vertex's way through the projection, in units of the
  * object's `size` (like the view's eye and screen, so an object of any size is coloured the
  * same):
  *  - [[Colouring.objectCoordinates]]: the vertex's coordinates `p` in the object's own frame,
  *    `p(0)` x, `p(1)` y, `p(2)` z, `p(3)` w, `p(4)` v, ...: after the object's per-axis
  *    `scale`, before the view's rotations, one per dimension of the object (4 for a tesseract
  *    whatever view it is lifted into). The colours are painted on the object and turn with it.
  *  - [[Colouring.viewCoordinates]]: the vertex's coordinates `p` as the first projection stage
  *    receives them, after the view's rotations, one per dimension of the view (the object's
  *    dimension for the default view, a `ProjectionSpec`'s dimension when it lifts the object
  *    into a higher one). The colours stay fixed in space as the object turns through them.
  *  - [[Colouring.eyeDistances]]: the vertex's eye distance `d` at each down-projection,
  *    `d(0)` at the first projection applied (from the highest dimension) to `d.last` at the
  *    4D to 3D projection. The eye distance at a stage is the stage's eye minus the coordinate
  *    the stage drops (`eye - w` for 4D to 3D); it is the perspective denominator, so it is
  *    small for a vertex near the eye, which a stage magnifies, and large for one far away.
  *    A vertex at or behind a stage's eye is not drawn, so every `d` is positive.
  *
  * The function runs once per face corner on the 4D polytopes, `TesseractSponge` and
  * `Hypercube` (once per vertex on `HypercubeSponge`, whose faces share their vertices) and
  * must be pure. A colouring needs the CPU projection, and an object with one is rebuilt
  * whenever its view changes (every frame of an animation that turns it, its colours with it).
  * An animation that leaves the object alone (a camera flight) does not rebuild it if the
  * colouring is the same instance every frame: define it once, outside the scene function
  * (`val colouring = Colouring.eyeDistances(...)`), because one created inside it is a new
  * function every frame, which counts as a change. */
sealed trait Colouring:
  def toSpec: ColouringSpec

object Colouring:

  // The spec is made once: a colouring used by every frame is then the same spec every frame,
  // which a frame's change detection can compare (FrameChange.classify)
  private final case class OfObjectCoordinates(colour: IndexedSeq[Float] => Color)
      extends Colouring:
    private val spec = ColouringSpec.ObjectCoordinates(p => colour(p).toCommonColor)
    def toSpec: ColouringSpec = spec

  private final case class OfViewCoordinates(colour: IndexedSeq[Float] => Color)
      extends Colouring:
    private val spec = ColouringSpec.ViewCoordinates(p => colour(p).toCommonColor)
    def toSpec: ColouringSpec = spec

  private final case class OfEyeDistances(colour: IndexedSeq[Float] => Color) extends Colouring:
    private val spec = ColouringSpec.EyeDistances(d => colour(d).toCommonColor)
    def toSpec: ColouringSpec = spec

  /** The colour of a vertex as a function of its coordinates `p` in the object's own frame. */
  def objectCoordinates(colour: IndexedSeq[Float] => Color): Colouring =
    OfObjectCoordinates(colour)

  /** The colour of a vertex as a function of its coordinates `p` as the first projection stage
    * receives them, after the view's rotations. */
  def viewCoordinates(colour: IndexedSeq[Float] => Color): Colouring = OfViewCoordinates(colour)

  /** The colour of a vertex as a function of its eye distances `d`, one per down-projection. */
  def eyeDistances(colour: IndexedSeq[Float] => Color): Colouring = OfEyeDistances(colour)
