package menger.objects.higher_d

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

  private def projectedCorners(face: Polygon[N, ?]): IndexedSeq[Vector[3]] =
    IndexedSeq.tabulate(face.vertsPerFace)(corner => projectVertex(face(corner)))

  /** The triangles of all faces written straight into two arrays sized beforehand, each face
    * projected as it is written: no mesh per face, no projected copy of all faces held at
    * once. The same arrays as a mesh per face merged by `TriangleMeshData.merge`. */
  private def triangulated(faces: Seq[Polygon[N, ?]]): TriangleMeshData =
    val cornerStarts = faces.map(_.vertsPerFace).scanLeft(0)(_ + _).toIndexedSeq
    val indexStarts = faces
      .map(face => (face.vertsPerFace - 2) * FaceTriangles.IndicesPerTriangle)
      .scanLeft(0)(_ + _).toIndexedSeq
    require(
      cornerStarts.last.toLong * FaceTriangles.VertexStride <= Int.MaxValue,
      s"too many faces for one triangle mesh: ${faces.size}"
    )
    val vertices = new Array[Float](cornerStarts.last * FaceTriangles.VertexStride)
    val indices = new Array[Int](indexStarts.last)
    faces.zipWithIndex.foreach { (face, slot) =>
      FaceTriangles.writeFace(
        projectedCorners(face),
        vertices, cornerStarts(slot) * FaceTriangles.VertexStride,
        indices, indexStarts(slot),
        cornerStarts(slot)
      )
    }
    TriangleMeshData(vertices, indices, FaceTriangles.VertexStride)

  override def toTriangleMesh: TriangleMeshData =
    if sourceMesh.vertsPerFace < 3 then
      TriangleMeshData(Array.emptyFloatArray, Array.emptyIntArray, FaceTriangles.VertexStride)
    else
      val faces = sourceMesh.faces.filterNot(face => face.vertices.exists(isClipped))
      if faces.isEmpty then TriangleMeshData.empty
      else FaceTriangles.translateMesh(triangulated(faces), center)
