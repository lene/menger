package examples.dsl.ladder.variants

import examples.dsl.ladder.Choreography.Kind
import examples.dsl.ladder.DimensionLadder
import examples.dsl.ladder.Look
import examples.dsl.ladder.Stage
import menger.dsl.Material
import menger.dsl.Sun
import menger.dsl.ResourceLimits
import org.scalatest.flatspec.AnyFlatSpec
import org.scalatest.matchers.should.Matchers

class E178VariantsSuite extends AnyFlatSpec with Matchers:

  private val accumulation = Look.default.render.accumulation

  "The E1 rows" should "differ in the caustics only" in:
    val today = E1Today.scene(0.5f)
    for scene <- List(E1Few.scene(0.5f), E1Iter.scene(0.5f), E1Many.scene(0.5f)) do
      scene.copy(caustics = today.caustics) shouldBe today
      scene.caustics should not be today.caustics

  they should "stay under the photon budget of a displayed frame, with the accumulation" in:
    for caustics <- List(E1Caustics.few, E1Caustics.moreIterations, E1Caustics.many) do
      val perFrame = caustics.photonsPerIteration.toLong * caustics.iterations * accumulation
      perFrame should be < ResourceLimits.sceneMaxPhotonsPerFrame

  "The E1 clip" should "be centred on the middle of the 3D breath" in:
    val middle = Moment.of(E1Caustics.timeline, Kind.Breath, 3, 0.5f)
    E1Caustics.clipStart + E1Caustics.clipSeconds / 2f shouldBe middle +- 1e-4f

  "Every E7 row" should "keep the sun as its first light" in:
    val scenes = List(E7None.scene(0f), E7Sky15.scene(0f), E7Sky20.scene(0f), E7Bounce.scene(0f),
      E7BounceSky.scene(0f), E7SunDown.scene(0f))
    for scene <- scenes do scene.lights.head shouldBe a[Sun]

  "E7None" should "be the default scene" in:
    for column <- 0 until E7Fill.moments.length do
      E7None.scene(column.toFloat) shouldBe
        DimensionLadder.sceneAt(Moment.ofColumn(E7Fill.timeline, E7Fill.moments)(column.toFloat))

  "The bounce light" should "deliver its share of the sun's light at the object's centre" in:
    val bounce = E7Fill.bounce
    val centre = Stage(Look.default.keyLight.direction, Stage.restDepth(E7Fill.top)).centre
    val distance = (bounce.position - centre).magnitude
    bounce.intensity / (1f + distance * distance) shouldBe
      E7Fill.bounceShare * Look.default.keyLight.intensity +- 1e-4f

  it should "stand above the plinth, toward the camera" in:
    val bounce = E7Fill.bounce
    bounce.position.y should be > Stage.plinthTopY
    val camera = E7None.scene(0f).camera.position
    (bounce.position.x * camera.x + bounce.position.z * camera.z) should be > 0f

  "E7SunDown" should "dim the sun and leave the sky as it is" in:
    val scene = E7SunDown.scene(0f)
    scene.lights.head match
      case sun: Sun =>
        sun.intensity shouldBe Look.default.keyLight.intensity * E7Fill.sunDownShare +- 1e-5f
      case other => fail(s"the first light is not the sun: $other")
    scene.ibl shouldBe Some(Look.default.ibl)

  "The E8 rows" should "tint the metal always and the glass in the top's breath only" in:
    val hue = E8Tint.gold
    val hold = E8Gold.scene(0f).objects.last.toObjectSpec
    val breath = E8Gold.scene(1f).objects.last.toObjectSpec
    val collapse = E8Gold.scene(2f).objects.last.toObjectSpec
    hold.material shouldBe Some(Material.metal(hue).toCoreMaterial)
    breath.material shouldBe Some(Material.glass(hue).toCoreMaterial)
    collapse.material.map(_.color.r) shouldBe Some(Material.metal(hue).toCoreMaterial.color.r)

  "E8Default" should "be the default scene" in:
    for column <- 0 until E8Tint.moments.length do
      E8Default.scene(column.toFloat) shouldBe
        DimensionLadder.sceneAt(Moment.ofColumn(E8Tint.timeline, E8Tint.moments)(column.toFloat))

  "The E8 columns" should "lie in the segments they name" in:
    val kinds = E8Tint.moments.indices.map: column =>
      val t = Moment.ofColumn(E8Tint.timeline, E8Tint.moments)(column.toFloat)
      E8Tint.timeline.segmentAt(E8Tint.timeline.phaseOf(t))._1
    kinds.map(s => (s.kind, s.dimension)) shouldBe
      Seq((Kind.Hold, 3), (Kind.Breath, E8Tint.top), (Kind.Collapse, 4))
