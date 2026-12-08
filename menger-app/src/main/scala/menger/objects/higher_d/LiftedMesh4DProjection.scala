package menger.objects.higher_d

import menger.common.Vector

/** A 4D mesh lifted into higher dimensions, turned there and projected to 3D by `view`
  * (menger#162): [[Mesh4DProjection]] with the per-vertex step of a [[LiftedProjection]]. A face
  * with a vertex at or behind a stage's eye is left out (menger#176). */
final case class LiftedMesh4DProjection(
  mesh4D: Mesh4D,
  view: LiftedProjection,
  center: Vector[3] = Vector[3](0f, 0f, 0f)
) extends ProjectedMesh4D:

  override protected def projectVertex(vertex: Vector[4]): Vector[3] = view(vertex)

  override protected def isClipped(vertex: Vector[4]): Boolean = view.project(vertex).isEmpty

  override protected def traceVertex(vertex: Vector[4]): Option[VertexTrace] =
    view.trace(vertex.toIndexedSeq)
