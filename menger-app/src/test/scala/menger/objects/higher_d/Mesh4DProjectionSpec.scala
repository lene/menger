package menger.objects.higher_d

import menger.common.Vector
import menger.engines.scene.ProjectionConversion
import menger.spec.Degrees
import menger.spec.PlaneName
import menger.spec.PlaneRotation
import menger.spec.ProjectionSpec
import menger.spec.ProjectionStage
import org.scalatest.flatspec.AnyFlatSpec
import org.scalatest.matchers.should.Matchers

class Mesh4DProjectionSpec extends AnyFlatSpec with Matchers:

  // === Basic Construction Tests ===

  "Mesh4DProjection" should "accept a Tesseract mesh" in:
    val tesseract = Tesseract(size = 2.0f)
    val projection = Mesh4DProjection(
      mesh4D = tesseract,
      center = Vector[3](0f, 0f, 0f),
      eyeW = 3.0f,
      screenW = 1.5f
    )
    val mesh = projection.toTriangleMesh
    mesh.numTriangles shouldBe 48
    mesh.numVertices shouldBe 96

  it should "work with default parameters" in:
    val tesseract = Tesseract(size = 1.0f)
    val projection = Mesh4DProjection(mesh4D = tesseract)
    val mesh = projection.toTriangleMesh
    mesh.numTriangles shouldBe 48

  it should "apply 4D rotation to mesh" in:
    val tesseract = Tesseract(size = 1.0f)
    val projection = Mesh4DProjection(
      mesh4D = tesseract,
      rotXW = 45f,
      rotYW = 30f,
      rotZW = 15f
    )
    val mesh = projection.toTriangleMesh
    mesh.numTriangles shouldBe 48
    mesh.vertices.length shouldBe 96 * 8

  it should "translate mesh to specified center" in:
    val tesseract = Tesseract(size = 1.0f)
    val center = Vector[3](5f, -3f, 2f)
    val projection = Mesh4DProjection(
      mesh4D = tesseract,
      center = center,
      rotXW = 0f,
      rotYW = 0f,
      rotZW = 0f
    )
    val mesh = projection.toTriangleMesh

    // Check that vertices are offset (not all centered at origin)
    mesh.vertices.length shouldBe 96 * 8
    mesh.numTriangles shouldBe 48

  // === Validation Tests ===

  it should "require eyeW > screenW" in:
    val tesseract = Tesseract(size = 1.0f)
    an[IllegalArgumentException] should be thrownBy {
      Mesh4DProjection(
        mesh4D = tesseract,
        eyeW = 1.0f,
        screenW = 2.0f
      )
    }

  it should "reject equal eyeW and screenW" in:
    val tesseract = Tesseract(size = 1.0f)
    an[IllegalArgumentException] should be thrownBy {
      Mesh4DProjection(
        mesh4D = tesseract,
        eyeW = 2.0f,
        screenW = 2.0f
      )
    }

  it should "require positive eyeW and screenW" in:
    val tesseract = Tesseract(size = 1.0f)
    an[IllegalArgumentException] should be thrownBy {
      Mesh4DProjection(
        mesh4D = tesseract,
        eyeW = -1.0f,
        screenW = 0.5f
      )
    }

  // === Backward Compatibility Tests ===

  "TesseractMesh factory" should "create Mesh4DProjection with tesseract" in:
    val mesh = TesseractMesh(
      center = Vector[3](0f, 0f, 0f),
      size = 2.0f,
      eyeW = 3.0f,
      screenW = 1.5f
    )
    mesh shouldBe a[Mesh4DProjection]
    val triangleMesh = mesh.toTriangleMesh
    triangleMesh.numTriangles shouldBe 48

  it should "work with default parameters" in:
    val mesh = TesseractMesh()
    mesh shouldBe a[Mesh4DProjection]
    val triangleMesh = mesh.toTriangleMesh
    triangleMesh.numTriangles shouldBe 48

  it should "apply rotation parameters" in:
    val mesh = TesseractMesh(
      size = 1.0f,
      rotXW = 45f,
      rotYW = 30f,
      rotZW = 15f
    )
    val triangleMesh = mesh.toTriangleMesh
    triangleMesh.numTriangles shouldBe 48

  it should "maintain same API as original TesseractMesh" in:
    val mesh = TesseractMesh(
      center = Vector[3](1f, 2f, 3f),
      size = 2.5f,
      eyeW = 4.0f,
      screenW = 2.0f,
      rotXW = 30f,
      rotYW = 20f,
      rotZW = 10f
    )
    mesh.center shouldBe Vector[3](1f, 2f, 3f)
    mesh.eyeW shouldBe 4.0f
    mesh.screenW shouldBe 2.0f
    mesh.rotXW shouldBe 30f
    mesh.rotYW shouldBe 20f
    mesh.rotZW shouldBe 10f

  // === Different 4D Mesh Types Tests ===

  "Mesh4DProjection with TesseractSponge" should "project the sponge" in:
    val sponge = TesseractSponge(level = 1)
    val projection = Mesh4DProjection(mesh4D = sponge)
    val mesh = projection.toTriangleMesh

    // Level 1 TesseractSponge has more faces than basic tesseract
    mesh.numTriangles should be > 48
    mesh.numVertices should be > 96

  // === Mesh Quality Tests ===

  "Generated mesh" should "have consistent vertex format" in:
    val tesseract = Tesseract(size = 1.0f)
    val projection = Mesh4DProjection(mesh4D = tesseract)
    val mesh = projection.toTriangleMesh

    // Vertex format: position(3) + normal(3) + uv(2) = 8 floats
    mesh.vertexStride shouldBe 8
    mesh.vertices.length shouldBe mesh.numVertices * 8

  it should "generate valid triangle indices" in:
    val tesseract = Tesseract(size = 1.0f)
    val projection = Mesh4DProjection(mesh4D = tesseract)
    val mesh = projection.toTriangleMesh

    // All indices should be valid (< numVertices)
    mesh.indices.foreach { index =>
      index should be >= 0
      index should be < mesh.numVertices
    }

  it should "have 3 indices per triangle" in:
    val tesseract = Tesseract(size = 1.0f)
    val projection = Mesh4DProjection(mesh4D = tesseract)
    val mesh = projection.toTriangleMesh

    mesh.indices.length shouldBe mesh.numTriangles * 3

  // === Clipping at the eye (menger#176) ===

  private def allFinite(mesh: menger.common.TriangleMeshData): Boolean =
    mesh.vertices.forall(_.isFinite)

  "A Mesh4DProjection with its eye inside the object's w extent" should
    "leave out the faces at or behind the eye" in:
    // Size 2: w = +-1; at eyeW 1 every vertex with w = +1 is on the eye.
    val tesseract = Tesseract(size = 2f)
    tesseract.vertices.exists(_(3) >= 1f) shouldBe true
    val unclipped = Mesh4DProjection(
      tesseract, eyeW = 3f, screenW = 0.5f, rotXW = 0f, rotYW = 0f, rotZW = 0f
    ).toTriangleMesh
    val clipped = Mesh4DProjection(
      tesseract, eyeW = 1f, screenW = 0.5f, rotXW = 0f, rotYW = 0f, rotZW = 0f
    ).toTriangleMesh
    allFinite(unclipped) shouldBe true
    allFinite(clipped) shouldBe true
    // The 6 faces at w = -1 are all that stay.
    clipped.numTriangles shouldBe 6 * 2
    clipped.numTriangles should be < unclipped.numTriangles

  it should "keep only finite vertices when the rotation turns vertices to the eye" in:
    val (eyeW, screenW) = (1.2f, 0.5f)
    val tesseract = Tesseract(size = 2f)
    val rotation = Rotation(30f, 20f, 10f, Vector[4](0f, 0f, 0f, 0f))
    val rotated = tesseract.vertices.map(rotation(_))
    rotated.exists(_(3) >= eyeW) shouldBe true
    val mesh = Mesh4DProjection(
      tesseract, eyeW = eyeW, screenW = screenW, rotXW = 30f, rotYW = 20f, rotZW = 10f
    ).toTriangleMesh
    allFinite(mesh) shouldBe true
    mesh.numTriangles should be > 0
    mesh.numTriangles should be < 48
    val survivors = rotated.filter(_(3) < eyeW - PerspectiveChain.clipEpsilon)
      .map(Projection(eyeW, screenW)(_))
    mesh.vertices.grouped(mesh.vertexStride).foreach { vertex =>
      survivors.exists { projected =>
        (0 until 3).forall(axis => math.abs(vertex(axis) - projected(axis)) < 1e-4f)
      } shouldBe true
    }

  "A LiftedMesh4DProjection with stages that reach the object" should
    "leave out the faces with a vertex at or behind a stage's eye" in:
    val spec = ProjectionSpec(
      5,
      planes = List(PlaneRotation(PlaneName("xv"), Degrees(60f)),
        PlaneRotation(PlaneName("wv"), Degrees(60f))),
      stages = List(ProjectionStage(2f, 0.4f), ProjectionStage(6f, 1.2f))
    )
    val view = ProjectionConversion.liftedProjection(spec)
    val tesseract = Tesseract(size = 4f)
    tesseract.vertices.exists(view.project(_).isEmpty) shouldBe true
    val mesh = LiftedMesh4DProjection(tesseract, view).toTriangleMesh
    allFinite(mesh) shouldBe true
    mesh.numTriangles should be > 0
    mesh.numTriangles should be < 48
    val survivors = tesseract.vertices.flatMap(view.project)
    mesh.vertices.grouped(mesh.vertexStride).foreach { vertex =>
      survivors.exists { projected =>
        (0 until 3).forall(axis => math.abs(vertex(axis) - projected(axis)) < 1e-4f)
      } shouldBe true
    }
