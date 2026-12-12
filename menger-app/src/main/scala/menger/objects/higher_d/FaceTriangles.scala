package menger.objects.higher_d

import menger.common.TriangleMeshData
import menger.common.Vector
import menger.common.x
import menger.common.y
import menger.common.z

/** How one projected face becomes triangles, shared by every mesh that draws faces through a
  * projection ([[ProjectedMesh]], [[IndexedMeshN]]) so that they emit the same triangles. */
private[higher_d] object FaceTriangles:
  /** Floats per vertex: position(3), normal(3), uv(2). */
  val VertexStride: Int = 8

  val IndicesPerTriangle: Int = 3

  /** A fan of `face.size - 2` triangles over the corners, which carry the face's Newell normal
    * and the UVs of a square. */
  def faceToTriangleMesh(face: IndexedSeq[Vector[3]]): TriangleMeshData =
    val vpf = face.size
    val verts = new Array[Float](vpf * VertexStride)
    val indices = new Array[Int]((vpf - 2) * IndicesPerTriangle)
    writeFace(face, verts, 0, indices, 0, 0)
    TriangleMeshData(verts, indices, VertexStride)

  /** The face's triangles written into preallocated arrays, as `faceToTriangleMesh` would
    * return them: its vertices from float `floatStart` of `vertices`, its indices from
    * `indexStart` of `indices`, numbered from `firstVertex`, the index of its first vertex in the
    * whole mesh. */
  def writeFace(
    face: IndexedSeq[Vector[3]],
    vertices: Array[Float], floatStart: Int,
    indices: Array[Int], indexStart: Int,
    firstVertex: Int
  ): Unit =
    val vpf = face.size
    val triCount = vpf - 2

    // Newell's method for face normal
    val (nxAcc, nyAcc, nzAcc) = (0 until vpf).foldLeft((0.0, 0.0, 0.0)) {
      case ((nx, ny, nz), i) =>
        val cur = face(i)
        val nxt = face((i + 1) % vpf)
        (nx + (cur.y - nxt.y).toDouble * (cur.z + nxt.z).toDouble,
         ny + (cur.z - nxt.z).toDouble * (cur.x + nxt.x).toDouble,
         nz + (cur.x - nxt.x).toDouble * (cur.y + nxt.y).toDouble)
    }
    val nl = math.sqrt(nxAcc * nxAcc + nyAcc * nyAcc + nzAcc * nzAcc).toFloat
    // Newell's-method magnitude scales with face area, i.e. edge^2, so nl
    // scales with edge^2. A fixed absolute epsilon here misclassifies
    // small-but-valid faces as degenerate (e.g. deep fractal recursion,
    // where faces shrink by 3x per level) -- scale the threshold by the
    // face's own edge length instead. (Mirrors the fix in optix-jni's
    // project4d.cu, which computes the analogous normal on the GPU.)
    val edgeLen = (face(1) - face(0)).len
    val (ennX, ennY, ennZ) =
      if edgeLen < 1e-6f || nl < 1e-3f * edgeLen * edgeLen then (0f, 1f, 0f)
      else ((nxAcc / nl).toFloat, (nyAcc / nl).toFloat, (nzAcc / nl).toFloat)

    (0 until vpf).foreach { j =>
      val v = face(j)
      val at = floatStart + j * VertexStride
      vertices(at) = v.x
      vertices(at + 1) = v.y
      vertices(at + 2) = v.z
      vertices(at + 3) = ennX
      vertices(at + 4) = ennY
      vertices(at + 5) = ennZ
      vertices(at + 6) = if j == 0 || j == 3 then 0f else 1f
      vertices(at + 7) = if j < 2 then 0f else 1f
    }

    (0 until triCount).foreach { t =>
      val k = t + 2
      val at = indexStart + t * IndicesPerTriangle
      indices(at) = firstVertex
      indices(at + 1) = firstVertex + k - 1
      indices(at + 2) = firstVertex + k
    }

  def translateMesh(mesh: TriangleMeshData, offset: Vector[3]): TriangleMeshData =
    if offset.x == 0f && offset.y == 0f && offset.z == 0f then mesh
    else
      val translated = Array.tabulate(mesh.vertices.length) { index =>
        val value = mesh.vertices(index)
        index % mesh.vertexStride match
          case 0 => value + offset.x
          case 1 => value + offset.y
          case 2 => value + offset.z
          case _ => value
      }
      TriangleMeshData(translated, mesh.indices, mesh.vertexStride)
