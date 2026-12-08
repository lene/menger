package menger.engines.scene

import menger.common.Color
import menger.common.ProfilingConfig
import menger.common.TriangleMeshData
import menger.spec.ColouringSpec
import menger.spec.ObjectSpec
import menger.spec.Projection4DSpec
import menger.spec.ProjectionSpec
import org.scalatest.flatspec.AnyFlatSpec
import org.scalatest.matchers.should.Matchers

/** A user-defined vertex colouring through the scene layer (menger#192): the CPU path it forces,
  * the colours per vertex in the units the DSL documents, and the in-place updates it opts out
  * of. */
class ColouredMeshSceneSuite extends AnyFlatSpec with Matchers:

  given ProfilingConfig = ProfilingConfig.disabled

  private val Tolerance = 1e-4f
  private val Stride = TriangleMeshData.VertexStrideWithColour
  private val ColourOffset = TriangleMeshData.DefaultVertexStride
  private val ColourDivisor = 8f
  private val DistanceChannels = 3
  private val SixDimensions = 6
  private val SpecSize = 1.7f

  private def byCoordinates(f: IndexedSeq[Float] => Color) =
    Some(ColouringSpec.Coordinates(f))

  private def byEyeDistances(f: IndexedSeq[Float] => Color) =
    Some(ColouringSpec.EyeDistances(f))

  private def colours(mesh: TriangleMeshData): Seq[Seq[Float]] =
    mesh.vertices.grouped(Stride).map(_.drop(ColourOffset).toSeq).toSeq

  private def cpuMesh(spec: ObjectSpec): TriangleMeshData = MeshFactory.createUpload(spec) match
    case MeshUploadPlan.Cpu(data) => data
    case other => fail(s"expected a CPU mesh, got $other")

  // the tint of a vertex by its depth in w: w / size is in [-1, 1] as size is the circumradius
  private def wTint(p: IndexedSeq[Float]): Color = Color(0.5f + p(3) / 2f, 0f, 1f, 0.25f)

  "A tesseract with a colouring" should "take the CPU path where it would take the GPU path" in:
    val plain = ObjectSpec("tesseract")
    val coloured = plain.copy(colouring = byCoordinates(wTint))
    MeshFactory.createUpload(plain) shouldBe a[MeshUploadPlan.Gpu4D]
    MeshFactory.needsCpuMesh(plain) shouldBe false
    MeshFactory.needsCpuMesh(coloured) shouldBe true
    cpuMesh(coloured).vertexStride shouldBe Stride

  it should "have the triangles of the same tesseract without one" in:
    val plain = ObjectSpec("tesseract", size = SpecSize)
    val coloured = cpuMesh(plain.copy(colouring = byCoordinates(wTint)))
    val withoutColour = MeshFactory.create(plain)
    coloured.indices shouldBe withoutColour.indices
    coloured.numVertices shouldBe withoutColour.numVertices

  it should "colour a vertex the same whatever the size of the object" in:
    val small = cpuMesh(ObjectSpec("tesseract", size = 1f, colouring = byCoordinates(wTint)))
    val large = cpuMesh(ObjectSpec("tesseract", size = 3f, colouring = byCoordinates(wTint)))
    colours(large).zip(colours(small)).foreach { (a, b) =>
      a.zip(b).foreach((x, y) => x shouldBe y +- Tolerance)
    }

  it should "colour a vertex by its eye distance in units of size, the eye minus w" in:
    // the default view turns and projects w: the distance is 3 - w for a vertex of w in [-1, 1]
    val mesh = cpuMesh(ObjectSpec(
      "tesseract", size = SpecSize,
      colouring = byEyeDistances(d => Color(d(0) / ColourDivisor, 0f, 0f, 1f))
    ))
    val distances = colours(mesh).map(_.head * ColourDivisor)
    distances.min should be >= (Projection4DSpec.DefaultEyeW - 1f - Tolerance)
    distances.max should be <= (Projection4DSpec.DefaultEyeW + 1f + Tolerance)
    distances.distinct.size should be > 2

  it should "pass the user's alpha to the vertex, 0 transparent and 1 opaque" in:
    val mesh = cpuMesh(ObjectSpec("tesseract", colouring = byCoordinates(wTint)))
    colours(mesh).foreach(_(3) shouldBe 0.25f)

  it should "be given the coordinates of its dimension" in:
    val sizes = byCoordinates(p => Color(p.size / ColourDivisor, 0f, 0f, 1f))
    colours(cpuMesh(ObjectSpec("tesseract", colouring = sizes))).foreach(
      _.head shouldBe 4f / ColourDivisor
    )
    val lifted = ObjectSpec(
      "tesseract", projection = Some(ProjectionSpec(5)), colouring = sizes
    )
    colours(cpuMesh(lifted)).foreach(_.head shouldBe 5f / ColourDivisor)

  "A coloured n-sponge" should "be given the eye distance of every stage, the highest dimension first" in:
    val view = ProjectionSpec(SixDimensions, eye = 4f, screen = 1f)
    val spec = ObjectSpec(
      "n-sponge", size = SpecSize, level = Some(0f), dimension = Some(SixDimensions),
      projection = Some(view),
      colouring = byEyeDistances(d => Color(
        d(0) / ColourDivisor, d(1) / ColourDivisor, d(2) / ColourDivisor, 1f
      ))
    )
    val mesh = cpuMesh(spec)
    mesh.vertexStride shouldBe Stride
    val source = NdSpongeScene.mesh(spec, holeCaps = false)
    val expected = (0 until source.faceCount).flatMap(face => source.faceVertices(face)).map {
      vertex => eyeDistancesOf(vertex.map(_ * SpecSize), 4f * SpecSize, 1f * SpecSize, SixDimensions)
    }
    colours(mesh).size shouldBe expected.size
    colours(mesh).zip(expected).foreach { (colour, distances) =>
      distances.size shouldBe DistanceChannels
      colour.take(DistanceChannels).zip(distances).foreach { (value, distance) =>
        value * ColourDivisor shouldBe (distance / SpecSize) +- Tolerance
      }
    }

  it should "colour the hole caps of a fractional level too" in:
    val spec = ObjectSpec(
      "n-sponge", level = Some(1f), dimension = Some(5), projection = Some(ProjectionSpec(5)),
      colouring = byCoordinates(_ => Color(0.5f, 0.5f, 0.5f, 1f))
    )
    val caps = NdSpongeScene.triangleMesh(spec, holeCaps = true)
    caps.vertexStride shouldBe Stride
    caps.numVertices should be > 0

  "A hypercube with a colouring" should "be coloured through its view, as every other nD mesh" in:
    val spec = ObjectSpec(
      "n-cube", dimension = Some(5), projection = Some(ProjectionSpec(5)),
      colouring = byCoordinates(p => Color(0.5f + p(4) / 2f, 0f, 0f, 1f))
    )
    val mesh = MeshFactory.create(spec)
    mesh.vertexStride shouldBe Stride
    colours(mesh).map(_.head).distinct.size should be > 1

  "A spec with a colouring" should "never be updated in place" in:
    val coloured = ObjectSpec("tesseract", colouring = byCoordinates(wTint))
    val turned = coloured.copy(projection = Some(Projection4DSpec(rotXW = 42f)))
    TrackedMesh4D.canUpdateInPlace(List(coloured), List(turned)) shouldBe false
    val plain = ObjectSpec("tesseract")
    TrackedMesh4D.canUpdateInPlace(
      List(plain), List(plain.copy(projection = Some(Projection4DSpec(rotXW = 42f))))
    ) shouldBe true

  it should "get the colours of the new view when rebuilt, not those of the old" in:
    val coloured = ObjectSpec(
      "tesseract", colouring = byEyeDistances(d => Color(d(0) / ColourDivisor, 0f, 0f, 1f))
    )
    val turned = coloured.copy(projection = Some(Projection4DSpec(rotXW = 42f)))
    colours(cpuMesh(turned)) should not be colours(cpuMesh(coloured))

  /** The eye distance of each projection stage by the textbook recursion, for a vertex without
    * rotation: the stage's eye minus the last coordinate, which the stage then drops. */
  private def eyeDistancesOf(
    vertex: IndexedSeq[Float], eye: Float, screen: Float, dimension: Int
  ): Seq[Float] =
    (dimension until 3 by -1).foldLeft((vertex, Seq.empty[Float])) { case ((point, found), _) =>
      val distance = eye - point.last
      (point.init.map(_ * (eye - screen) / distance), found :+ distance)
    }._2
