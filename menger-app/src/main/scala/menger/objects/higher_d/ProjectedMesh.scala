package menger.objects.higher_d

import menger.common.Color
import menger.common.TriangleMeshData
import menger.common.TriangleMeshSource
import menger.common.Vector

/** A mesh of any dimension drawn as a 3D triangle mesh: each vertex goes through
  * `projectVertex`, the faces are triangulated and the result is moved to `center`. A face with
  * a clipped vertex (`isClipped`) is left out. */
trait ProjectedMesh[N <: Int & Singleton] extends TriangleMeshSource:
  def sourceMesh: Mesh[N]
  def center: Vector[3]

  protected def projectVertex(vertex: Vector[N]): Vector[3]

  /** True for a vertex that has no valid projection (at or behind a stage's eye). */
  protected def isClipped(vertex: Vector[N]): Boolean = false

  /** The vertex's way through the view (menger#192), `None` where it is clipped: the same
    * position as `projectVertex` and the same clip as `isClipped`. */
  protected def traceVertex(vertex: Vector[N]): Option[VertexTrace]

  private def projectedCorners(face: Polygon[N, ?]): IndexedSeq[Vector[3]] =
    IndexedSeq.tabulate(face.vertsPerFace)(corner => projectVertex(face(corner)))

  /** The triangles of all faces written straight into two arrays sized beforehand, each face
    * projected as it is written: no mesh per face, no projected copy of all faces held at
    * once. The same arrays as a mesh per face merged by `TriangleMeshData.merge`. A face is
    * whatever `cornersOf` turns into its projected corners, `cornerCount` of them. */
  private def triangulated[F](
    faces: Seq[F], cornerCount: F => Int, cornersOf: F => IndexedSeq[Vector[3]]
  ): TriangleMeshData =
    val cornerStarts = faces.map(cornerCount).scanLeft(0)(_ + _).toIndexedSeq
    val indexStarts = faces
      .map(face => (cornerCount(face) - 2) * FaceTriangles.IndicesPerTriangle)
      .scanLeft(0)(_ + _).toIndexedSeq
    require(
      cornerStarts.last.toLong * FaceTriangles.VertexStride <= Int.MaxValue,
      s"too many faces for one triangle mesh: ${faces.size}"
    )
    val vertices = new Array[Float](cornerStarts.last * FaceTriangles.VertexStride)
    val indices = new Array[Int](indexStarts.last)
    faces.zipWithIndex.foreach { (face, slot) =>
      FaceTriangles.writeFace(
        cornersOf(face),
        vertices, cornerStarts(slot) * FaceTriangles.VertexStride,
        indices, indexStarts(slot),
        cornerStarts(slot)
      )
    }
    TriangleMeshData(vertices, indices, FaceTriangles.VertexStride)

  private def withoutFaces: TriangleMeshData =
    TriangleMeshData(Array.emptyFloatArray, Array.emptyIntArray, FaceTriangles.VertexStride)

  override def toTriangleMesh: TriangleMeshData =
    if sourceMesh.vertsPerFace < 3 then withoutFaces
    else
      val faces = sourceMesh.faces.filterNot(face => face.vertices.exists(isClipped))
      if faces.isEmpty then TriangleMeshData.empty
      else FaceTriangles.translateMesh(
        triangulated[Polygon[N, ?]](faces, _.vertsPerFace, projectedCorners), center
      )

  /** The same triangles with a colour per vertex from `colourOf` (menger#192): a stride-12
    * mesh, every corner of every face coloured by the trace of its own vertex. */
  def toColouredTriangleMesh(colourOf: VertexTrace => Color): TriangleMeshData =
    if sourceMesh.vertsPerFace < 3 then withoutFaces
    else
      val traced = sourceMesh.faces
        .map(face => IndexedSeq.tabulate(face.vertsPerFace)(corner => traceVertex(face(corner))))
        .filter(_.forall(_.isDefined))
        .map(_.flatten)
      if traced.isEmpty then TriangleMeshData.empty
      else
        val mesh = triangulated[IndexedSeq[VertexTrace]](
          traced, _.size, _.map(_.position)
        )
        val colours = traced.flatMap(_.flatMap(corner => colourOf(corner).toRGBAArray))
        TriangleMeshData.withColours(FaceTriangles.translateMesh(mesh, center), colours.toArray)
