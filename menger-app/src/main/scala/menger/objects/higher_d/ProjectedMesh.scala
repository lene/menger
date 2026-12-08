package menger.objects.higher_d

import menger.common.Color
import menger.common.TriangleMeshData
import menger.common.TriangleMeshSource
import menger.common.Vector
import menger.failure.Fail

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
    * once. The same arrays as a mesh per face merged by `TriangleMeshData.merge`. `cornersOf`
    * gives a face's projected corners and is told the index of the face's first vertex in the
    * mesh, for a caller that keeps something per vertex. */
  private def triangulated(
    faces: Seq[Polygon[N, ?]], cornersOf: (Polygon[N, ?], Int) => IndexedSeq[Vector[3]]
  ): TriangleMeshData =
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
        cornersOf(face, cornerStarts(slot)),
        vertices, cornerStarts(slot) * FaceTriangles.VertexStride,
        indices, indexStarts(slot),
        cornerStarts(slot)
      )
    }
    TriangleMeshData(vertices, indices, FaceTriangles.VertexStride)

  private def withoutFaces: TriangleMeshData =
    TriangleMeshData(Array.emptyFloatArray, Array.emptyIntArray, FaceTriangles.VertexStride)

  private def keptFaces: Seq[Polygon[N, ?]] =
    sourceMesh.faces.filterNot(face => face.vertices.exists(isClipped))

  override def toTriangleMesh: TriangleMeshData =
    if sourceMesh.vertsPerFace < 3 then withoutFaces
    else
      val faces = keptFaces
      if faces.isEmpty then TriangleMeshData.empty
      else FaceTriangles.translateMesh(
        triangulated(faces, (face, _) => projectedCorners(face)), center
      )

  /** The same triangles with a colour per vertex from `colourOf` (menger#192): a stride-12
    * mesh, every corner of every face coloured by the trace of its own vertex. The colours are
    * written into one array sized beforehand as each face is traced, so nothing is kept per
    * face; `colourOf` runs once per face corner. */
  def toColouredTriangleMesh(colourOf: VertexTrace => Color): TriangleMeshData =
    if sourceMesh.vertsPerFace < 3 then withoutFaces
    else
      val faces = keptFaces
      if faces.isEmpty then TriangleMeshData.empty
      else
        val components = TriangleMeshData.ColourComponents
        val colours = new Array[Float](faces.map(_.vertsPerFace).sum * components)
        val mesh = triangulated(faces, (face, firstVertex) =>
          val traces = IndexedSeq.tabulate(face.vertsPerFace)(corner => traceVertex(face(corner)))
          if traces.exists(_.isEmpty) then
            Fail.internal("a face kept by isClipped has a vertex whose trace is clipped")
          traces.flatten.zipWithIndex.map { (trace, corner) =>
            val _ = colourOf(trace).toRGBAArray.copyToArray(
              colours, (firstVertex + corner) * components
            )
            trace.position
          }
        )
        TriangleMeshData.withColours(FaceTriangles.translateMesh(mesh, center), colours)
