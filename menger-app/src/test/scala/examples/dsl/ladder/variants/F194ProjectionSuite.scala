package examples.dsl.ladder.variants

import menger.dsl.Camera
import menger.dsl.Vec3
import org.scalatest.flatspec.AnyFlatSpec
import org.scalatest.matchers.should.Matchers

class F194ProjectionSuite extends AnyFlatSpec with Matchers:

  private val depth = 5f
  // At the origin, looking down -z with y up: right is +x, up is +y.
  private val camera = Camera(position = Vec3.Zero, lookAt = Vec3(0f, 0f, -1f))

  private def halfTan(fov: Float) = math.tan(math.toRadians(fov / 2.0)).toFloat

  "F194Projection.project" should "put a point on the optical axis in the centre" in:
    val screen = F194Projection.project(camera, 45f, Vec3(0f, 0f, -depth))
    screen.x shouldBe 0f +- 1e-6f
    screen.y shouldBe 0f +- 1e-6f

  it should "put a point at the edge of the horizontal field on the border" in:
    for fov <- List(35f, 45f) do
      val edge = Vec3(depth * halfTan(fov), 0f, -depth)
      F194Projection.project(camera, fov, edge).x shouldBe 1f +- 1e-5f
      F194Projection.project(camera, fov, Vec3(-edge.x, 0f, -depth)).x shouldBe -1f +- 1e-5f

  it should "put a point at the edge of the vertical field, 9/16 of the horizontal, on the border" in:
    val edge = Vec3(0f, depth * halfTan(45f) * 9f / 16f, -depth)
    F194Projection.project(camera, 45f, edge).y shouldBe 1f +- 1e-5f

  "F194Projection.extentOf" should "report the share of the height and whether it is cropped" in:
    val inside = Seq(Vec3(0f, depth * halfTan(45f) * 9f / 32f, -depth),
      Vec3(0f, -depth * halfTan(45f) * 9f / 32f, -depth))
    val extent = F194Projection.extentOf(camera, 45f, inside)
    extent.heightShare shouldBe 0.5f +- 1e-5f
    extent.cropped shouldBe false
    F194Projection.extentOf(camera, 45f, inside :+ Vec3(depth, 0f, -depth)).cropped shouldBe true

  "F194Projection.Extent" should "span both extents in a union and reach to its farthest side" in:
    val a = F194Projection.Extent(-0.2f, 0.1f, 0.0f, 0.4f)
    val b = F194Projection.Extent(-0.1f, 0.3f, -0.5f, 0.2f)
    val both = a.union(b)
    (both.minX, both.maxX, both.minY, both.maxY) shouldBe ((-0.2f, 0.3f, -0.5f, 0.4f))
    both.reach shouldBe 0.5f
    both.heightShare shouldBe 0.45f +- 1e-6f

  "F194Projection.extentOf" should "swell each point by the tube radius" in:
    val point = Seq(Vec3(0f, 0f, -depth))
    val swollen = F194Projection.extentOf(camera, 45f, point, radius = 0.5f)
    swollen.widthShare shouldBe 0.5f / depth / halfTan(45f) +- 1e-5f
