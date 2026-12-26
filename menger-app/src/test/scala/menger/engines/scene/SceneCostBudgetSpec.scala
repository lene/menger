package menger.engines.scene

import menger.dsl.ResourceLimits
import menger.objects.SpongeMesh
import menger.spec.ObjectSpec
import org.scalatest.flatspec.AnyFlatSpec
import org.scalatest.matchers.should.Matchers

// menger#179: the triangle budget a scene is judged against is a parameter; the fixed
// ResourceLimits budget is only its default.
class SceneCostBudgetSpec extends AnyFlatSpec with Matchers:

  private val sponge5 = ObjectSpec(objectType = "sponge", level = Some(5f))
  private val twoSponge5 = List(sponge5, sponge5)
  private val twoSponge5Triangles = 2 * SpongeMesh.triangleCount(5)

  private def check(specs: List[ObjectSpec], budget: Long) =
    SceneCost.check(SceneCost.estimate(specs, 1, SceneCost.CausticsLoad.None, budget))

  "SceneCost.estimate" should "default to the fixed budget" in:
    SceneCost.estimate(twoSponge5, 1, SceneCost.CausticsLoad.None).triangleBudget shouldBe
      ResourceLimits.sceneMaxTriangles

  it should "admit what a larger budget takes and refuse what a smaller one does not" in:
    twoSponge5Triangles should be > ResourceLimits.sceneMaxTriangles
    check(twoSponge5, ResourceLimits.sceneMaxTriangles).isLeft shouldBe true
    check(twoSponge5, twoSponge5Triangles).isRight shouldBe true
    check(List(sponge5), SpongeMesh.triangleCount(5) - 1).isLeft shouldBe true

  "SceneCost.check" should "name the budget the scene was judged against" in:
    val refusal = check(twoSponge5, 20_000_000L).left.getOrElse("")
    refusal should include(s"$twoSponge5Triangles triangles in total, budget 20000000")

  "SceneCost.fittingLevel" should "name the level that fits the given budget" in:
    SceneCost.fittingLevel(List(sponge5), budget = 1_000_000L).map(_.level) shouldBe Some(4)
    SceneCost.fittingLevel(List(sponge5), budget = 100_000L).map(_.level) shouldBe Some(3)
    SceneCost.fittingLevel(twoSponge5, budget = twoSponge5Triangles) shouldBe None

  "SceneCost.checkTriangles" should "judge against the given budget" in:
    SceneCost.checkTriangles(twoSponge5).isLeft shouldBe true
    SceneCost.checkTriangles(twoSponge5, twoSponge5Triangles).isRight shouldBe true

  "ResourceLimits.ndSpongeBoundAdmits" should "scale its headroom with the budget" in:
    val bound = 100_000_000L
    ResourceLimits.ndSpongeBoundAdmits(bound) shouldBe false
    ResourceLimits.ndSpongeBoundAdmits(bound, budget = 1_000_000_000L) shouldBe true
