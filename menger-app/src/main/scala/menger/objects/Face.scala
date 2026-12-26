package menger.objects

import menger.common.TriangleMeshData
import menger.common.TriangleMeshSource
import menger.common.Vec3
import menger.objects.Direction.X
import menger.objects.Direction.Y
import menger.objects.Direction.Z

case class Face(xCen: Float, yCen: Float, zCen: Float, scale: Float, normal: Direction)
    extends TriangleMeshSource:

  def toTriangleMesh: TriangleMeshData =
    val verts = new Array[Float](Face.FloatsPerFace)
    writeVertices(verts, 0)
    TriangleMeshData(verts, Face.QuadIndices.clone(), Face.VertexStride)

  /** Writes this face's 4 vertices (position, normal, uv: `Face.FloatsPerFace` floats) into
    * `dst` from `offset`, so a mesh of many faces fills one array instead of merging one small
    * mesh per face (usability review 2026-10, session 4, F86). */
  def writeVertices(dst: Array[Float], offset: Int): Unit =
    Face.writeQuad(dst, offset, xCen, yCen, zCen, scale, normal)

object Face:
  /** position(3) + normal(3) + uv(2) */
  val VertexStride = 8
  val VerticesPerFace = 4
  val FloatsPerFace: Int = VertexStride * VerticesPerFace
  /** Two triangles over the quad's corners 0-1-2-3. */
  val QuadIndices: Array[Int] = Array(0, 1, 2, 0, 2, 3)
  /** UV coordinates for quad corners: (0,0), (1,0), (1,1), (0,1) */
  val QuadUVs: Seq[(Float, Float)] = Seq((0f, 0f), (1f, 0f), (1f, 1f), (0f, 1f))

  private val QuadU: Array[Float] = QuadUVs.map(_._1).toArray
  private val QuadV: Array[Float] = QuadUVs.map(_._2).toArray

  // The quad's corners as signs (-1 or 1) of half the edge, along the two axes of the face's
  // plane: (y, z) for X faces, (x, z) for Y faces, (x, y) for Z faces.
  private val SignsAcrossX = (Array(-1f, -1f, 1f, 1f), Array(-1f, 1f, 1f, -1f))
  private val SignsAcrossYZ = (Array(-1f, 1f, 1f, -1f), Array(-1f, -1f, 1f, 1f))

  def apply(xyzCen: Vec3[Float], scale: Float, normal: Direction): Face =
    Face(xyzCen.x, xyzCen.y, xyzCen.z, scale, normal)

  /** Writes the 4 vertices of the square of edge `scale` centred at `(xCen, yCen, zCen)` and
    * perpendicular to `normal`, into `dst` from `offset`. Allocates nothing: it is called once
    * per face of meshes with millions of them. */
  def writeQuad(
    dst: Array[Float], offset: Int, xCen: Float, yCen: Float, zCen: Float, scale: Float,
    normal: Direction
  ): Unit =
    val half = scale / 2
    val (alongA, alongB) = normal match
      case X | Direction.negX => SignsAcrossX
      case _ => SignsAcrossYZ
    for corner <- 0 until VerticesPerFace do
      val a = alongA(corner) * half
      val b = alongB(corner) * half
      val base = offset + corner * VertexStride
      normal match
        case X | Direction.negX =>
          dst(base) = xCen + 0f
          dst(base + 1) = yCen + a
          dst(base + 2) = zCen + b
        case Y | Direction.negY =>
          dst(base) = xCen + a
          dst(base + 1) = yCen + 0f
          dst(base + 2) = zCen + b
        case Z | Direction.negZ =>
          dst(base) = xCen + a
          dst(base + 1) = yCen + b
          dst(base + 2) = zCen + 0f
      dst(base + 3) = normal.x.toFloat
      dst(base + 4) = normal.y.toFloat
      dst(base + 5) = normal.z.toFloat
      dst(base + 6) = QuadU(corner)
      dst(base + 7) = QuadV(corner)
