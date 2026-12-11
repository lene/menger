package menger.objects

import menger.common.TriangleMeshData
import menger.common.Vector
import menger.common.x
import menger.common.y
import menger.common.z
import org.scalatest.flatspec.AnyFlatSpec
import org.scalatest.matchers.should.Matchers

/** `MeshConcat.concatenate` is `TriangleMeshData.merge` without its quadratic copying and boxing
  * (lene/menger#203): whatever the one returns, the other returns, down to the bit. */
class MeshConcatSuite extends AnyFlatSpec with Matchers:

  private val stride6 = TriangleMeshData.LegacyVertexStride

  private def matchesMerge(actual: TriangleMeshData, expected: TriangleMeshData): Unit =
    actual.vertexStride shouldBe expected.vertexStride
    java.util.Arrays.equals(actual.vertices, expected.vertices) shouldBe true
    java.util.Arrays.equals(actual.indices, expected.indices) shouldBe true

  private def shouldMatchMerge(meshes: Seq[TriangleMeshData]): Unit =
    matchesMerge(MeshConcat.concatenate(meshes), TriangleMeshData.merge(meshes))

  // the faces of Cube.toTriangleMesh, in its order
  private def faceMeshes(center: Vector[3], scale: Float): Seq[TriangleMeshData] =
    val half = scale / 2
    Seq(
      Face(center.x + half, center.y, center.z, scale, Direction.X),
      Face(center.x - half, center.y, center.z, scale, Direction.negX),
      Face(center.x, center.y + half, center.z, scale, Direction.Y),
      Face(center.x, center.y - half, center.z, scale, Direction.negY),
      Face(center.x, center.y, center.z + half, scale, Direction.Z),
      Face(center.x, center.y, center.z - half, scale, Direction.negZ)
    ).map(_.toTriangleMesh)

  /** What `buildFractionalMesh` was before: the two meshes boxed by `TriangleMeshData.merge`. */
  private def mergedFractional(level: Float): TriangleMeshData =
    val alpha = 1.0f - (level - level.floor)
    val next = SpongeMesh(Vector.Zero[3], 1f, (level + 1).floor).toTriangleMesh
    val current = SpongeMesh(Vector.Zero[3], 1f, level.floor).toTriangleMesh
    TriangleMeshData.merge(Seq(
      TriangleMeshData.withAlpha(next, 1.0f),
      TriangleMeshData.withAlpha(HoleCaps.of(current), alpha)
    ))

  "MeshConcat.concatenate" should "return the empty mesh for no meshes" in:
    shouldMatchMerge(Seq.empty)
    MeshConcat.concatenate(Seq.empty).numTriangles shouldBe 0

  it should "return the single mesh itself" in:
    val mesh = TriangleMeshData(Array(0f, 0f, 0f, 0f, 0f, 1f), Array(0, 0, 0), stride6)
    MeshConcat.concatenate(Seq(mesh)) should be theSameInstanceAs mesh

  it should "combine the vertices of several meshes" in:
    shouldMatchMerge(Seq(
      TriangleMeshData(Array(0f, 0f, 0f, 0f, 0f, 1f), Array(0, 0, 0), stride6),
      TriangleMeshData(Array(1f, 1f, 1f, 0f, 0f, 1f), Array(0, 0, 0), stride6)
    ))

  it should "move the indices of each mesh past the vertices before it" in:
    val first = TriangleMeshData(
      Array(0f, 0f, 0f, 0f, 0f, 1f, 1f, 0f, 0f, 0f, 0f, 1f), Array(0, 1, 0), stride6
    )
    val second = TriangleMeshData(
      Array(2f, 0f, 0f, 0f, 0f, 1f, 3f, 0f, 0f, 0f, 0f, 1f), Array(0, 1, 0), stride6
    )
    MeshConcat.concatenate(Seq(first, second)).indices shouldBe Array(0, 1, 0, 2, 3, 2)
    shouldMatchMerge(Seq(first, second, first))

  it should "keep an empty mesh among others from shifting anything" in:
    val mesh = TriangleMeshData(Array(0f, 0f, 0f, 0f, 0f, 1f), Array(0, 0, 0), stride6)
    val empty = TriangleMeshData(Array.emptyFloatArray, Array.emptyIntArray, stride6)
    shouldMatchMerge(Seq(mesh, empty, mesh))

  it should "refuse meshes of different vertex strides" in:
    val six = TriangleMeshData(Array(0f, 0f, 0f, 0f, 0f, 1f), Array(0, 0, 0), stride6)
    val eight = TriangleMeshData(Array.fill(8)(0f), Array(0, 0, 0), 8)
    an[IllegalArgumentException] should be thrownBy MeshConcat.concatenate(Seq(six, eight))

  it should "match the merge of the six faces of a cube" in:
    shouldMatchMerge(faceMeshes(Vector.Zero[3], 1f))
    shouldMatchMerge(faceMeshes(Vector[3](1f, -2f, 0.5f), 2.5f))

  "Cube.toTriangleMesh" should "have the arrays of the merged faces" in:
    matchesMerge(Cube(Vector.Zero[3], 1f).toTriangleMesh, TriangleMeshData.merge(
      faceMeshes(Vector.Zero[3], 1f)
    ))
    matchesMerge(
      Cube(Vector[3](1f, -2f, 0.5f), 2.5f).toTriangleMesh,
      TriangleMeshData.merge(faceMeshes(Vector[3](1f, -2f, 0.5f), 2.5f))
    )

  "A fractional SpongeMesh" should "have the arrays of the merged level meshes" in:
    Seq(1.5f, 2.5f).foreach { level =>
      withClue(s"level $level: ") {
        matchesMerge(
          SpongeMesh(Vector.Zero[3], 1f, level).toTriangleMesh, mergedFractional(level)
        )
      }
    }
