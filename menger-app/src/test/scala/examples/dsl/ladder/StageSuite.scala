package examples.dsl.ladder

import menger.dsl.Vec3
import org.scalatest.flatspec.AnyFlatSpec
import org.scalatest.matchers.should.Matchers

class StageSuite extends AnyFlatSpec with Matchers:

  private val cycle = DimensionLadder.cycleSeconds
  private val sweepAmplitude = 15.0
  private val sweepTolerance = 0.1
  private val derivativeStep = 0.01f

  private def eyeAt(t: Float): Vec3 = DimensionLadder.sceneAt(t).camera.position

  private def horizontal(v: Vec3): Vec3 = Vec3(v.x, 0f, v.z)

  /** The signed angle in degrees the eye at `t` has turned round the vertical axis from the eye
    * at t = 0 (the look-at stands on that axis). */
  private def azimuthAt(t: Float): Double =
    val (from, to) = (horizontal(eyeAt(0f)), horizontal(eyeAt(t)))
    math.toDegrees(math.atan2(from.cross(to).y.toDouble, from.dot(to).toDouble))

  /** The azimuth's rate of change at `t`, in degrees per second, by a central difference. */
  private def azimuthRateAt(t: Float): Double =
    (azimuthAt(t + derivativeStep) - azimuthAt(t - derivativeStep)) / (2.0 * derivativeStep)

  "The camera" should "stand on the sun's side of the object, 20 degrees round, 8 above" in:
    // The object is the star, not the sun: the sun sits behind the camera and lights the object's
    // face. The view runs along the sun's rays, 20 degrees to one side, tilted 8 degrees down; the
    // sweep (menger#209) turns it up to 15 degrees either way round the vertical axis, and leaves
    // its tilt alone.
    val rays = Look.default.keyLight.direction
    val horizontalRays = Vec3(rays.x, 0f, rays.z).normalize
    for t <- List(0f, 30f, 100f, 150f) do
      val camera = DimensionLadder.sceneAt(t).camera
      val view = (camera.lookAt - camera.position).normalize
      val horizontalView = Vec3(view.x, 0f, view.z).normalize
      val aside = math.toDegrees(math.acos(horizontalView.dot(horizontalRays).toDouble))
      withClue(s"t $t: "):
        aside shouldBe 20.0 +- (sweepAmplitude + sweepTolerance)
        math.toDegrees(math.asin(-view.y.toDouble)) shouldBe 8.0 +- 0.1
    val start = DimensionLadder.sceneAt(0f).camera
    val view = (start.lookAt - start.position).normalize
    math.toDegrees(math.acos(horizontal(view).normalize.dot(horizontalRays).toDouble)) shouldBe
      20.0 +- sweepTolerance

  it should "start and end the cycle in one place, moving the same way" in:
    azimuthAt(0f) shouldBe 0.0 +- 1e-6
    azimuthAt(cycle) shouldBe 0.0 +- 1e-3
    eyeAt(cycle) shouldBe eyeAt(0f)
    val (atStart, atEnd) = (azimuthRateAt(0f), azimuthRateAt(cycle))
    atStart should be > 0.0
    atEnd shouldBe atStart +- 1e-3
    // The slow, steady swing: the rate at the seam is the sine's, 2 pi A / cycle.
    atStart shouldBe 2 * math.Pi * sweepAmplitude / cycle +- 1e-3

  it should "swing 15 degrees one way at a quarter of the cycle, the other at three quarters" in:
    azimuthAt(cycle / 4f) shouldBe -azimuthAt(3f * cycle / 4f) +- sweepTolerance
    math.abs(azimuthAt(cycle / 4f)) shouldBe sweepAmplitude +- sweepTolerance
    math.abs(azimuthAt(3f * cycle / 4f)) shouldBe sweepAmplitude +- sweepTolerance
    for i <- 0 until 400 do
      math.abs(azimuthAt(cycle * i / 400f)) should be <= sweepAmplitude + sweepTolerance

  it should "look at the object's centre, at every t" in:
    // Decided by user 2026-12-11: "Approve, aim at object centre".
    for i <- 0 until 100 do
      val scene = DimensionLadder.sceneAt(cycle * i / 100f)
      val spec = scene.objects.last.toObjectSpec
      withClue(s"frame $i: "):
        scene.camera.lookAt shouldBe Vec3(spec.x, spec.y, spec.z)

  it should "keep its distance, its height and its tilt: the sweep only turns it round the axis" in:
    val stage = Stage(Look.default.keyLight.direction,
      Stage.restDepth(DimensionLadder.topDimension))
    for i <- 0 until 100 do
      val t = cycle * i / 100f
      val (segment, u) = DimensionLadder.segmentAt(t)
      val (swept, unswept) = (DimensionLadder.sceneAt(t).camera, stage.cameraAt(segment, u))
      withClue(s"frame $i: "):
        (swept.position - swept.lookAt).magnitude shouldBe
          (unswept.position - unswept.lookAt).magnitude +- 1e-4f
        swept.position.y shouldBe unswept.position.y +- 1e-5f
        horizontal(swept.position - swept.lookAt).magnitude shouldBe
          horizontal(unswept.position - unswept.lookAt).magnitude +- 1e-4f

  it should "stand where it stood before the rotation was one helper, to the last bit" in:
    // Captured from the camera at the commit that committed the references (menger#209): the
    // t = 0 camera is the unturned one (azimuth 0 must be the identity), the others are turned.
    val pinned = List(
      0f -> Vec3(-2.9868839f, 1.9054222f, -6.405393f),
      22.73684f -> Vec3(-4.1236095f, 1.9054222f, -5.739894f),
      51.15789f -> Vec3(-4.6827126f, 1.9434044f, -5.649417f),
      140.21054f -> Vec3(-1.7275448f, 2.2769039f, -9.5559f),
      162f -> Vec3(-2.2764878f, 2.0600705f, -7.844298f))
    for (t, position) <- pinned do
      withClue(s"t $t: "):
        val camera = DimensionLadder.sceneAt(t).camera
        camera.position shouldBe position
        camera.lookAt shouldBe Vec3(0f, 0.91213995f, 0f)
    val stage = Stage(Look.default.keyLight.direction,
      Stage.restDepth(DimensionLadder.topDimension))
    stage.bounceLight(1f).position shouldBe Vec3(-0.8452365f, -0.29999998f, -1.8126156f)

  it should "sweep by the angle it is given, round the vertical axis, and not otherwise" in:
    val stage = Stage(Look.default.keyLight.direction,
      Stage.restDepth(DimensionLadder.topDimension))
    val (segment, u) = DimensionLadder.segmentAt(cycle / 3f)
    val plain = stage.cameraAt(segment, u)
    stage.cameraAt(segment, u, 0f) shouldBe plain
    Stage.sweepDegrees(0f) shouldBe 0f
    Stage.sweepDegrees(0.25f) shouldBe sweepAmplitude.toFloat +- 1e-4f
    Stage.sweepDegrees(0.75f) shouldBe -sweepAmplitude.toFloat +- 1e-4f
    Stage.sweepDegrees(1f) shouldBe 0f +- 1e-4f

  "The bounce light" should "stand outside the plinth's edge, toward the camera" in:
    val stage = Stage(Look.default.keyLight.direction, Stage.restDepth(DimensionLadder.topDimension))
    val light = stage.bounceLight(1f)
    val radius = stage.plinth.radius.getOrElse(fail("the plinth has no radius"))
    math.hypot(light.position.x.toDouble, light.position.z.toDouble) should be > radius.toDouble
