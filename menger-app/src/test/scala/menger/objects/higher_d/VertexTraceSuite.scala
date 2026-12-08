package menger.objects.higher_d

import menger.common.Color
import menger.common.Vector
import org.scalatest.flatspec.AnyFlatSpec
import org.scalatest.matchers.should.Matchers

/** What a vertex looks like on its way down a perspective chain, and a mesh coloured from it
  * (menger#192): the turned coordinates, the eye distance at each stage with the first stage
  * first, and a stride-12 mesh whose colours follow the vertices through the triangulation. */
class VertexTraceSuite extends AnyFlatSpec with Matchers:

  private val Tolerance = 1e-5f
  private val RgbaStride = 12
  private val ColourOffset = 8
  private val PositionComponents = 3

  private val fifthDimensionStages = Seq(Projection(4f, 1f), Projection(3f, 1f))
  private val point5D = Vector[5](0.2f, 0.3f, 0.1f, 0.4f, 0.5f)

  "PerspectiveChain.trace" should "keep the position of project and the point it was given" in:
    val chain = PerspectiveChain[5](fifthDimensionStages)
    val trace = chain.trace(point5D, point5D.toIndexedSeq).get
    trace.position shouldBe chain.project(point5D).get
    trace.viewCoordinates shouldBe point5D.toIndexedSeq
    trace.objectCoordinates shouldBe point5D.toIndexedSeq

  it should "give the eye distance of the highest dimension first" in:
    val trace = PerspectiveChain[5](fifthDimensionStages).trace(point5D, point5D.toIndexedSeq).get
    val firstFactor = (4f - 1f) / (4f - 0.5f)
    trace.eyeDistances(0) shouldBe (4f - 0.5f) +- Tolerance
    // the second stage sees w after the first stage's perspective factor
    trace.eyeDistances(1) shouldBe (3f - 0.4f * firstFactor) +- Tolerance
    trace.eyeDistances.size shouldBe 2

  it should "give one eye distance, eye minus w, for a 4D view" in:
    val trace = PerspectiveChain[4](Seq(Projection(3f, 1.5f)))
      .trace(Vector[4](0.1f, 0.2f, 0.3f, 0.5f), IndexedSeq(0f)).get
    trace.eyeDistances shouldBe IndexedSeq(2.5f)

  it should "give no eye distance for a chain without stages" in:
    PerspectiveChain[3](Seq.empty)
      .trace(Vector[3](1f, 2f, 3f), IndexedSeq(1f, 2f, 3f)).get.eyeDistances shouldBe empty

  it should "be none where any stage clips the point" in:
    val chain = PerspectiveChain[5](fifthDimensionStages)
    def trace(p: Vector[5]) = chain.trace(p, p.toIndexedSeq)
    trace(Vector[5](0f, 0f, 0f, 0f, 4f)) shouldBe None
    // w = 4.5 is scaled by 3 / 4 to 3.375 at the first stage, past the second stage's eye 3
    trace(Vector[5](0f, 0f, 0f, 4.5f, 0f)) shouldBe None
    trace(Vector[5](0f, 0f, 0f, 3f, 0f)) should not be empty

  "LiftedProjection.trace" should "report the own coordinates and those after the turns, lifted" in:
    val view = LiftedProjection(
      5, Seq((Plane(0, 3, 5), 90f)), fifthDimensionStages
    )
    val trace = view.trace(IndexedSeq(0.5f, 0f, 0f, 0f)).get
    trace.objectCoordinates shouldBe IndexedSeq(0.5f, 0f, 0f, 0f)
    trace.viewCoordinates.size shouldBe 5
    // a quarter turn of x towards w
    trace.viewCoordinates(0) shouldBe 0f +- Tolerance
    math.abs(trace.viewCoordinates(3)) shouldBe 0.5f +- Tolerance
    trace.eyeDistances(1) shouldBe (3f - trace.viewCoordinates(3) * (3f / 4f)) +- Tolerance
    trace.position shouldBe view.project(IndexedSeq(0.5f, 0f, 0f, 0f)).get

  // eye 1.5: the tesseract of size 4 has vertices at w = +-2, two of its eight cells reach it
  private val reachingEye = Mesh4DProjection(
    Tesseract(size = 4f), eyeW = 1.5f, screenW = 1f, rotXW = 0f, rotYW = 0f, rotZW = 0f
  )
  private val centred = Mesh4DProjection(Tesseract(size = 1f))

  private def eyeDistanceColour(trace: VertexTrace): Color =
    Color(trace.eyeDistances(0) / 4f, 0.5f, 1f, 0.25f)

  private def colourOfVertex(mesh: menger.common.TriangleMeshData, vertex: Int): Seq[Float] =
    mesh.vertices.slice(vertex * RgbaStride + ColourOffset, (vertex + 1) * RgbaStride)

  "A coloured projected mesh" should "have the triangles of the plain mesh with a colour more" in:
    val plain = centred.toTriangleMesh
    val coloured = centred.toColouredTriangleMesh(eyeDistanceColour)
    coloured.vertexStride shouldBe RgbaStride
    coloured.indices shouldBe plain.indices
    coloured.numVertices shouldBe plain.numVertices
    (0 until plain.numVertices).foreach { vertex =>
      coloured.vertices.slice(vertex * RgbaStride, vertex * RgbaStride + ColourOffset) shouldBe
        plain.vertices.slice(vertex * 8, (vertex + 1) * 8)
    }

  it should "colour each corner by the eye distance of its own 4D vertex" in:
    val rotation = Rotation(15f, 10f, 0f)
    val coloured = centred.toColouredTriangleMesh(eyeDistanceColour)
    val corners = centred.mesh4D.faces.flatMap(face =>
      (0 until face.vertsPerFace).map(corner => face(corner))
    )
    corners.size shouldBe coloured.numVertices
    corners.zipWithIndex.foreach { (corner, vertex) =>
      val distance = 3f - rotation(corner)(3)
      val colour = colourOfVertex(coloured, vertex)
      colour(0) shouldBe (distance / 4f) +- Tolerance
      colour.drop(1) shouldBe Seq(0.5f, 1f, 0.25f)
    }

  it should "leave out the faces at the eye, exactly as the plain mesh does" in:
    val plain = reachingEye.toTriangleMesh
    val coloured = reachingEye.toColouredTriangleMesh(eyeDistanceColour)
    coloured.numTriangles should be < (Tesseract(size = 4f).faces.size * 2)
    coloured.numTriangles shouldBe plain.numTriangles
    coloured.indices shouldBe plain.indices
    (0 until plain.numVertices).foreach { vertex =>
      coloured.vertices.slice(vertex * RgbaStride, vertex * RgbaStride + PositionComponents) shouldBe
        plain.vertices.slice(vertex * 8, vertex * 8 + PositionComponents)
    }

  it should "move with the mesh's centre like the plain mesh" in:
    val moved = centred.copy(center = Vector[3](1f, 2f, 3f))
    val coloured = moved.toColouredTriangleMesh(eyeDistanceColour)
    val plain = moved.toTriangleMesh
    coloured.vertices.take(PositionComponents) shouldBe plain.vertices.take(PositionComponents)

  "A coloured indexed mesh" should "colour a shared vertex the same in every face using it" in:
    val twoSquares = IndexedMeshN(
      4,
      Array(
        0f, 0f, 0f, 0f,  1f, 0f, 0f, 0f,  1f, 1f, 0f, 0f,
        0f, 1f, 0f, 0f,  2f, 0f, 0f, 0f,  2f, 1f, 0f, 0f
      ),
      Array(0, 1, 2, 3,  1, 4, 5, 2)
    )
    val trace = (c: IndexedSeq[Float]) =>
      Some(VertexTrace(Vector[3](c(0), c(1), c(2)), c, c, IndexedSeq(c(0) + 1f)))
    val mesh = twoSquares.toColouredTriangleMesh(
      1f, IndexedSeq.fill(4)(1f), trace,
      t => Color(t.objectCoordinates(0) / 2f, t.objectCoordinates(1), 0f, 1f), Vector.Zero[3]
    )
    mesh.vertexStride shouldBe RgbaStride
    mesh.numVertices shouldBe 8
    // vertex (1,0) is corner 1 of the first face and corner 0 of the second
    colourOfVertex(mesh, 1) shouldBe Seq(0.5f, 0f, 0f, 1f)
    colourOfVertex(mesh, 4) shouldBe Seq(0.5f, 0f, 0f, 1f)
    colourOfVertex(mesh, 5) shouldBe Seq(1f, 0f, 0f, 1f)

  it should "drop a face with a vertex the trace rejects, with its colours" in:
    val twoSquares = IndexedMeshN(
      4,
      Array(
        0f, 0f, 0f, 0f,  1f, 0f, 0f, 0f,  1f, 1f, 0f, 0f,
        0f, 1f, 0f, 0f,  2f, 0f, 0f, 0f,  2f, 1f, 0f, 0f
      ),
      Array(0, 1, 2, 3,  1, 4, 5, 2)
    )
    val trace = (c: IndexedSeq[Float]) =>
      Option.when(c(0) < 1.5f)(VertexTrace(Vector[3](c(0), c(1), c(2)), c, c, IndexedSeq(c(0))))
    val mesh = twoSquares.toColouredTriangleMesh(
      1f, IndexedSeq.fill(4)(1f), trace,
      t => Color(t.objectCoordinates(0) / 2f, t.objectCoordinates(1), 0.5f, 1f), Vector.Zero[3]
    )
    mesh.numVertices shouldBe 4
    mesh.numTriangles shouldBe 2
    // the surviving face is the first one: its corners (0,0), (1,0), (1,1), (0,1) in order
    (0 until 4).map(colourOfVertex(mesh, _)) shouldBe Seq(
      Seq(0f, 0f, 0.5f, 1f), Seq(0.5f, 0f, 0.5f, 1f), Seq(0.5f, 1f, 0.5f, 1f), Seq(0f, 1f, 0.5f, 1f)
    )
