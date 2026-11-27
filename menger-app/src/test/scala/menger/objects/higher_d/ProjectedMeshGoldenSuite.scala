package menger.objects.higher_d

import menger.common.TriangleMeshData
import menger.common.Vector
import menger.engines.scene.MeshFactory
import menger.spec.ObjectSpec
import org.scalatest.flatspec.AnyFlatSpec
import org.scalatest.matchers.should.Matchers

/** Writing the faces straight into preallocated arrays (lene/menger#203) must give the arrays that
  * a mesh per face merged by `TriangleMeshData.merge` gave: the same vertices, the same indices,
  * the same stride, down to the bit. */
class ProjectedMeshGoldenSuite extends AnyFlatSpec with Matchers:

  private val Center = Vector[3](0.25f, -1f, 2f)

  /** What `ProjectedMesh.toTriangleMesh` returned before: a mesh per face, merged. */
  private def mergedPerFace[N <: Int & Singleton](
    mesh: Mesh[N], project: Vector[N] => Vector[3], clipped: Vector[N] => Boolean,
    center: Vector[3]
  ): TriangleMeshData =
    val perFace = mesh.faces.filterNot(_.vertices.exists(clipped)).map { face =>
      FaceTriangles.faceToTriangleMesh(
        IndexedSeq.tabulate(face.vertsPerFace)(corner => project(face(corner)))
      )
    }
    FaceTriangles.translateMesh(TriangleMeshData.merge(perFace), center)

  private def bitwiseEqual(actual: TriangleMeshData, expected: TriangleMeshData): Unit =
    actual.vertexStride shouldBe expected.vertexStride
    java.util.Arrays.equals(actual.vertices, expected.vertices) shouldBe true
    java.util.Arrays.equals(actual.indices, expected.indices) shouldBe true

  private def hashOf(mesh: TriangleMeshData): Int =
    java.util.Arrays.hashCode(mesh.vertices) * 31 + java.util.Arrays.hashCode(mesh.indices)

  private def nCubeProjection(view: LiftedProjection, center: Vector[3]): NCubeProjection[4] =
    NCubeProjection[4](NCube[4](1.5f), view, center)

  private def expectedNCube(view: LiftedProjection, center: Vector[3]): TriangleMeshData =
    mergedPerFace(
      NCube[4](1.5f), vertex => view(vertex.toIndexedSeq),
      vertex => view.project(vertex.toIndexedSeq).isEmpty, center
    )

  private val defaultView = LiftedProjection(4, Seq.empty, Seq(Projection(3f, 1.5f)))

  // eye at w = 0.7: the vertices at w = 0.75 are behind it, so half of the faces are left out
  private val closeView = LiftedProjection(4, Seq.empty, Seq(Projection(0.7f, 0.3f)))

  private def projected4D(mesh: Mesh4D, center: Vector[3]): TriangleMeshData =
    Mesh4DProjection(mesh, center).toTriangleMesh

  private def expected4D(mesh: Mesh4D, center: Vector[3]): TriangleMeshData =
    val rotation: Rotation[4] = Rotation(15f, 10f, 0f, Vector[4](0f, 0f, 0f, 0f))
    val projection = Projection(3f, 1.5f)
    mergedPerFace(mesh, vertex => projection(rotation(vertex)), _ => false, center)

  "A projected NCube(4)" should "have the arrays of the merged meshes of its faces" in:
    bitwiseEqual(
      nCubeProjection(defaultView, Vector.Zero[3]).toTriangleMesh,
      expectedNCube(defaultView, Vector.Zero[3])
    )

  it should "have them moved to its center" in:
    bitwiseEqual(
      nCubeProjection(defaultView, Center).toTriangleMesh, expectedNCube(defaultView, Center)
    )

  it should "have them without the faces that have a vertex behind the eye" in:
    val mesh = nCubeProjection(closeView, Vector.Zero[3]).toTriangleMesh
    mesh.numTriangles should be > 0
    mesh.numTriangles should be < nCubeProjection(defaultView, Vector.Zero[3])
      .toTriangleMesh.numTriangles
    bitwiseEqual(mesh, expectedNCube(closeView, Vector.Zero[3]))

  "A projected 4D mesh" should "have the arrays of the merged meshes of its faces" in:
    Seq[Mesh4D](
      Tesseract(1f), TesseractSponge(1f), TesseractSponge(2f), Pentachoron(1f),
      Hecatonicosachoron(1f)
    ).foreach { mesh =>
      withClue(s"$mesh: ") {
        bitwiseEqual(projected4D(mesh, Center), expected4D(mesh, Center))
        bitwiseEqual(projected4D(mesh, Vector.Zero[3]), expected4D(mesh, Vector.Zero[3]))
      }
    }

  it should "have a triangle per face for triangular faces and three for pentagons" in:
    projected4D(Pentachoron(1f), Vector.Zero[3]).numTriangles shouldBe 10
    projected4D(Hecatonicosachoron(1f), Vector.Zero[3]).numTriangles shouldBe 720 * 3

  "The tesseract-sponge through MeshFactory.create" should
    "have the arrays that the merge of a mesh per face gave (hashes taken before the change)" in:
    def hashAtLevel(level: Float): Int =
      hashOf(MeshFactory.create(ObjectSpec("tesseract-sponge", level = Some(level))))
    hashAtLevel(1f) shouldBe 179013648
    hashAtLevel(2f) shouldBe 1670808928
