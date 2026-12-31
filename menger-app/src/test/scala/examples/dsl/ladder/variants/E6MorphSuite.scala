package examples.dsl.ladder.variants

import examples.dsl.ladder.Choreography.Kind
import examples.dsl.ladder.Choreography.bell
import examples.dsl.ladder.Look
import org.scalatest.flatspec.AnyFlatSpec
import org.scalatest.matchers.should.Matchers

class E6MorphSuite extends AnyFlatSpec with Matchers:

  private val depths = List(3 -> 5, 4 -> 4)

  "MorphVariant.inhaleU" should "solve the bell for the level, within 1e-5, in the inhale" in:
    for (dimension, depth) <- depths; level <- MorphVariant.levels do
      withClue(s"depth $depth, level $level: "):
        val u = MorphVariant.inhaleU(level, depth)
        u should be > 0f
        u should be <= 0.5f
        bell(u) * depth shouldBe level +- 1e-5f

  it should "refuse a level the breath does not reach" in:
    an[IllegalArgumentException] should be thrownBy MorphVariant.inhaleU(5.5f, 5)
    an[IllegalArgumentException] should be thrownBy MorphVariant.inhaleU(0f, 5)

  "A morph variant's moments" should "be Breath moments whose scene shows the asked level" in:
    for (dimension, depth) <- depths; level <- MorphVariant.levels.zipWithIndex do
      val (value, column) = level
      withClue(s"dimension $dimension, column $column: "):
        val moment = MorphVariant.metal.moments(dimension)(column)
        moment.kind shouldBe Kind.Breath
        moment.dimension shouldBe dimension
        val spec = MorphVariant.metal.scene(dimension)(column.toFloat).objects.last.toObjectSpec
        spec.level.get shouldBe value +- 1e-3f

  "The clip" should "start 0.3 s before level 1 and hold the hand-over to level 2" in:
    val variant = MorphVariant.today
    val atLevel1 = Moment.ofColumn(variant.timeline, variant.moments(3))(0f)
    val atLevel2 = Moment.ofColumn(variant.timeline, variant.moments(3))(6f)
    variant.clipStart shouldBe atLevel1 - 0.3f +- 1e-4f
    atLevel2 - variant.clipStart should be < 4f
    atLevel2 - variant.clipStart should be > 2.5f

  "The three variants" should "differ in the breath's material and nothing else" in:
    val column = 3f
    val metal = E6Metal.scene(column)
    val glass = E6Glass.scene(column)
    val today = E6Today.scene(column)
    metal.camera shouldBe today.camera
    glass.camera shouldBe today.camera
    metal.objects.head shouldBe today.objects.head
    val specs = List(metal, glass, today).map(_.objects.last.toObjectSpec)
    specs.map(_.level).distinct.size shouldBe 1
    specs.head.material shouldBe Some(Look.default.metal.toCoreMaterial)
    specs(1).material shouldBe Some(Look.default.glass.toCoreMaterial)
    specs(2).material should not be specs.head.material
    specs(2).material should not be specs(1).material
