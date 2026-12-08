package menger.objects.higher_d

import menger.common.Vector

/** A vertex's way down through a perspective chain (menger#192): what a user-defined colouring
  * sees. All values are in the units of the projection (a view's eye and screen are scaled by the
  * object's `size`, so these are too).
  *
  * @param position          the 3D point the vertex projects to
  * @param objectCoordinates the vertex in the object's own frame: after its per-axis `scale`,
  *                          before the view's turns and lifting, so the object's own dimension
  *                          many (`x, y, z, w` of a tesseract, however high the view lifts it)
  * @param viewCoordinates   the vertex as the first stage receives it: after the view's turns,
  *                          before any projection, one per dimension of the view
  * @param eyeDistances      per stage, the first one applied first (from the highest dimension):
  *                          the stage's eye minus the coordinate it drops, `eyeW - w` in
  *                          `Projection`
  */
final case class VertexTrace(
  position: Vector[3],
  objectCoordinates: IndexedSeq[Float],
  viewCoordinates: IndexedSeq[Float],
  eyeDistances: IndexedSeq[Float]
)
