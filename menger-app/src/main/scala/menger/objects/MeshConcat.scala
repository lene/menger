package menger.objects

import menger.common.TriangleMeshData

/** The meshes as one, in a single pass: the vertex and index arrays are counted first, allocated
  * once and filled with `System.arraycopy`, the indices of each mesh moved past the vertices
  * before it. The same result as `TriangleMeshData.merge`, which copies the whole index array once
  * per mesh and boxes every vertex float (lene/menger#203): on the 418,000 faces of a level-3
  * `tesseract-sponge` that was 15 minutes of CPU. */
object MeshConcat:

  def concatenate(meshes: Seq[TriangleMeshData]): TriangleMeshData =
    if meshes.isEmpty then TriangleMeshData.empty
    else if meshes.size == 1 then meshes.head
    else
      val stride = meshes.head.vertexStride
      require(
        meshes.forall(_.vertexStride == stride),
        "Cannot concatenate meshes with different vertex strides: " +
          s"${meshes.map(_.vertexStride).distinct}"
      )
      val floatStarts = starts(meshes.map(_.vertices.length), "vertex floats")
      val indexStarts = starts(meshes.map(_.indices.length), "indices")
      val vertexStarts = starts(meshes.map(_.numVertices), "vertices")
      val vertices = new Array[Float](floatStarts.last)
      val indices = new Array[Int](indexStarts.last)
      meshes.zipWithIndex.foreach { (mesh, slot) =>
        System.arraycopy(mesh.vertices, 0, vertices, floatStarts(slot), mesh.vertices.length)
        copyShifted(mesh.indices, vertexStarts(slot), indices, indexStarts(slot))
      }
      TriangleMeshData(vertices, indices, stride)

  /** Where each part starts in the whole and, last, how long the whole is. */
  private def starts(lengths: Seq[Int], what: String): IndexedSeq[Int] =
    val total = lengths.foldLeft(0L)(_ + _)
    require(total <= Int.MaxValue, s"too many $what for one mesh: $total")
    lengths.scanLeft(0)(_ + _).toIndexedSeq

  private def copyShifted(
    source: Array[Int], shift: Int, target: Array[Int], targetStart: Int
  ): Unit =
    source.indices.foreach(i => target(targetStart + i) = source(i) + shift)
