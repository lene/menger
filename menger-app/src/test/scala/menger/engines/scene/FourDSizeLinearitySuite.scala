package menger.engines.scene

import menger.common.TriangleMeshData
import menger.common.Vector
import menger.objects.higher_d.Projection
import menger.objects.higher_d.Rotation
import menger.spec.ObjectSpec
import menger.spec.Projection4DSpec
import org.scalatest.flatspec.AnyFlatSpec
import org.scalatest.matchers.should.Matchers

/** On-screen size is proportional to `size` for every 4D object (menger#66, F72b): the projection
  * of an object of size s is s times the projection of the object of size 1, whatever the eye.
  * The eye and the screen are in units of `size`. */
class FourDSizeLinearitySuite extends AnyFlatSpec with Matchers:

  private val Tolerance = 2e-4f
  private val Sizes = Seq(0.5f, 2f, 3.5f)
  private val Polytopes = Seq("tesseract", "pentachoron", "16-cell", "24-cell", "600-cell", "120-cell")
  // an eye close to the object makes the perspective strong, so a size-dependent view shows
  private val Views = Seq(
    Projection4DSpec(),
    Projection4DSpec(eyeW = 2f, screenW = 1f, rotXW = 40f, rotYW = 25f, rotZW = 10f)
  )

  /** What the GPU kernel does with an upload plan, on the CPU: rotate each 4D vertex, project it. */
  private def gpuProjected(spec: ObjectSpec): Seq[Vector[3]] =
    MeshFactory.createUpload(spec) match
      case MeshUploadPlan.Gpu4D(buffer, _, proj) =>
        val rotation: Rotation[4] = Rotation(
          proj.rotXW.value, proj.rotYW.value, proj.rotZW.value, Vector[4](0f, 0f, 0f, 0f)
        )
        val projection = Projection(proj.eyeW, proj.screenW)
        buffer.grouped(4).map(v => projection(rotation(Vector[4](v(0), v(1), v(2), v(3))))).toSeq
      case other => fail(s"expected a Gpu4D plan, got $other")

  private def cpuVertices(spec: ObjectSpec): Seq[Float] = MeshFactory.createUpload(spec) match
    case MeshUploadPlan.Cpu(data: TriangleMeshData) => data.vertices.toSeq
    case other => fail(s"expected a Cpu plan, got $other")

  private def coordinates(points: Seq[Vector[3]]): Seq[Float] =
    points.flatMap(p => Seq(p(0), p(1), p(2)))

  private def shouldBeScaled(actual: Seq[Float], unit: Seq[Float], factor: Float): Unit =
    actual should have size unit.size
    actual.zip(unit).foreach { (a, u) => a should be(u * factor +- Tolerance * factor) }

  for type4D <- Polytopes; view <- Views; size <- Sizes do
    s"A $type4D of size $size, view $view" should
      "project to size times the projection of size 1 (GPU upload plan)" in:
      val unit = ObjectSpec(type4D, projection = Some(view))
      shouldBeScaled(
        coordinates(gpuProjected(unit.copy(size = size))), coordinates(gpuProjected(unit)), size
      )

  // 3D-position-like columns of the CPU mesh: the interleaved vertex data is (x, y, z, normal, uv)
  for size <- Sizes do
    s"A tesseract of size $size whose eye the object may reach" should
      "project to size times the projection of size 1 (clipped CPU mesh)" in:
      val view = Some(Projection4DSpec(eyeW = 0.9f, screenW = 0.4f, rotXW = 30f, rotYW = 20f))
      val unit = ObjectSpec("tesseract", projection = view)
      MeshFactory.mayReachEye(unit.copy(size = size)) shouldBe true
      def positions(spec: ObjectSpec): Seq[Float] =
        cpuVertices(spec).grouped(8).flatMap(_.take(3)).toSeq
      shouldBeScaled(positions(unit.copy(size = size)), positions(unit), size)

  "A tesseract sponge" should "project to size times its projection at size 1" in:
    val unit = ObjectSpec("tesseract-sponge", level = Some(1f))
    Seq(0.5f, 2f).foreach { size =>
      shouldBeScaled(
        coordinates(gpuProjected(unit.copy(size = size))), coordinates(gpuProjected(unit)), size
      )
    }
