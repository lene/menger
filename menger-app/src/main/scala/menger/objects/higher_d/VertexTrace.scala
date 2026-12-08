package menger.objects.higher_d

import menger.common.Vector

/** A vertex's way down through a perspective chain (menger#192): what a user-defined colouring
  * sees. All values are in the units of the projection (a view's eye and screen are scaled by the
  * object's `size`, so these are too).
  *
  * @param position     the 3D point the vertex projects to
  * @param coordinates  the vertex as the first stage receives it: after the view's turns, before
  *                     any projection (`x, y, z, w, ...`)
  * @param eyeDistances per stage, the first one applied first (from the highest dimension): the
  *                     stage's eye minus the coordinate it drops, `eyeW - w` in `Projection`
  */
final case class VertexTrace(
  position: Vector[3],
  coordinates: IndexedSeq[Float],
  eyeDistances: IndexedSeq[Float]
)
