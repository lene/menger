package menger.objects

import menger.objects.Direction.X
import menger.objects.Direction.Y
import menger.objects.Direction.Z
import org.scalatest.flatspec.AnyFlatSpec
import org.scalatest.matchers.should.Matchers

class FaceSuite extends AnyFlatSpec with Matchers:

  private val Stride = Face.VertexStride

  private def position(vertices: Array[Float], corner: Int): Seq[Float] =
    vertices.slice(corner * Stride, corner * Stride + 3).toSeq

  "any ol' Face" should "instantiate" in:
    val face = Face(0, 0, 0, 1, X)
    face shouldBe a[Face]

  "A face's mesh" should "be one quad of two triangles over its four corners" in:
    val mesh = Face(0, 0, 0, 1, Z).toTriangleMesh
    mesh.vertices should have length Face.FloatsPerFace
    mesh.indices shouldBe Array(0, 1, 2, 0, 2, 3)
    mesh.vertexStride shouldBe Stride

  it should "span the face's plane around its centre, with the normal in every corner" in:
    Seq(X -> 0, Y -> 1, Z -> 2).foreach { (normal, axis) =>
      Seq(normal, Direction.fromOrdinal(normal.ordinal + 3)).foreach { direction =>
        val vertices = Face(1f, 2f, 3f, 2f, direction).toTriangleMesh.vertices
        val centre = Seq(1f, 2f, 3f)
        (0 until Face.VerticesPerFace).foreach { corner =>
          val offsets = position(vertices, corner).zip(centre).map(_ - _)
          offsets(axis) shouldBe 0f
          offsets.patch(axis, Nil, 1).map(math.abs) shouldBe Seq(1f, 1f)
          vertices.slice(corner * Stride + 3, corner * Stride + 6).toSeq shouldBe
            direction.toFloatArray.toSeq
        }
      }
    }

  it should "have four different corners" in:
    Direction.values.foreach { direction =>
      val vertices = Face(0, 0, 0, 1, direction).toTriangleMesh.vertices
      (0 until Face.VerticesPerFace).map(position(vertices, _)).distinct should have size 4
    }

  "writeVertices" should "fill only the four vertices at its offset" in:
    val face = Face(0, 0, 0, 1, Y)
    val dst = Array.fill(2 * Face.FloatsPerFace)(Float.NaN)
    face.writeVertices(dst, Face.FloatsPerFace)
    dst.take(Face.FloatsPerFace).forall(_.isNaN) shouldBe true
    dst.drop(Face.FloatsPerFace).toSeq shouldBe face.toTriangleMesh.vertices.toSeq
