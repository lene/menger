package menger.engines.scene

import menger.common.Vector
import menger.spec.ObjectSpec
import menger.spec.PlaneName
import menger.spec.PlaneRotation
import menger.spec.ProjectionSpec
import menger.spec.ProjectionStage
import org.scalatest.flatspec.AnyFlatSpec
import org.scalatest.matchers.should.Matchers

/** A `ProjectionSpec` is in units of the object's `size`, as the 4D shorthand (menger#66): the
  * projection of an object of size s is s times the projection of size 1, whatever the eye. */
class NdSizeLinearitySuite extends AnyFlatSpec with Matchers:

  private val Sizes = Seq(0.5f, 2f, 3.5f)
  private val Tolerance = 3e-4f

  private def turn(plane: String, degrees: Float) =
    PlaneRotation(PlaneName(plane), menger.spec.Degrees(degrees))

  private val views = Seq(
    ProjectionSpec(5, planes = List(turn("xv", 30f), turn("zw", 20f))),
    ProjectionSpec(
      6, planes = List(turn("xv", 25f), turn("wu", 40f)),
      stages = List(ProjectionStage(4f, 1f), ProjectionStage(2.5f, 0.5f), ProjectionStage(3f, 1f))
    )
  )

  private def positions(spec: ObjectSpec): Seq[Float] = MeshFactory.createUpload(spec) match
    case MeshUploadPlan.Cpu(data) => data.vertices.toSeq.grouped(8).flatMap(_.take(3)).toSeq
    case other => fail(s"expected a Cpu plan, got $other")

  private def endpoints(spec: ObjectSpec): Seq[Float] =
    NCubeScene.edgeEndpoints(spec).flatten.flatMap { case (p0, p1) =>
      Seq(p0(0), p0(1), p0(2), p1(0), p1(1), p1(2))
    }

  private def shouldBeScaled(actual: Seq[Float], unit: Seq[Float], factor: Float): Unit =
    unit should not be empty
    actual should have size unit.size.toLong
    actual.zip(unit).foreach((a, u) => a should be(u * factor +- Tolerance * factor))

  for view <- views; size <- Sizes do
    s"A ${view.dimension}-cube of size $size" should
      "project to size times the projection of size 1 (faces and edges)" in:
      val unit = ObjectSpec("n-cube", dimension = Some(view.dimension), projection = Some(view),
        edgeRadius = Some(0.02f))
      val scaled = unit.copy(size = size)
      shouldBeScaled(positions(scaled), positions(unit), size)
      shouldBeScaled(endpoints(scaled), endpoints(unit), size)

  for size <- Sizes do
    s"A tesseract of size $size lifted into 5D" should "project to size times the projection of size 1" in:
      val unit = ObjectSpec("tesseract", projection = Some(views.head))
      shouldBeScaled(positions(unit.copy(size = size)), positions(unit), size)

  "ProjectionSpec.scaledBy" should "scale the eye, the screen and every stage" in:
    val view = ProjectionSpec(
      5, planes = List(turn("xv", 10f)), eye = 3f, screen = 1.5f,
      stages = List(ProjectionStage(4f, 1f), ProjectionStage(2f, 0.5f))
    )
    val scaled = view.scaledBy(2f)
    (scaled.eye, scaled.screen) shouldBe (6f, 3f)
    scaled.stages shouldBe List(ProjectionStage(8f, 2f), ProjectionStage(4f, 1f))
    scaled.planes shouldBe view.planes

  it should "leave the view as it is for a factor that is not positive and finite, or that overflows" in:
    val view = ProjectionSpec(5, stages = List(ProjectionStage(4f, 1f), ProjectionStage(2f, 0.5f)))
    Seq(0f, -1f, Float.NaN, Float.PositiveInfinity, Float.MaxValue).foreach { factor =>
      view.scaledBy(factor) shouldBe view
    }

  "ObjectSpec.effectiveProjectionN" should "scale a ProjectionSpec by the size and be None for a 4D view" in:
    val view = ProjectionSpec(5, eye = 4f, screen = 1f)
    ObjectSpec("tesseract", size = 0.5f, projection = Some(view)).effectiveProjectionN shouldBe
      Some(view.scaledBy(0.5f))
    ObjectSpec("tesseract", size = 0f, projection = Some(view)).effectiveProjectionN shouldBe Some(view)
    ObjectSpec("tesseract", size = 2f).effectiveProjectionN shouldBe None
