package menger.tools

import java.util.concurrent.atomic.AtomicInteger

import menger.dsl.Camera
import menger.dsl.LSystem
import menger.dsl.LoadedScene
import menger.dsl.ParametricSurface
import menger.dsl.ParametricSurfaceContracts
import menger.dsl.Scene
import menger.dsl.Vec3
import org.scalatest.flatspec.AnyFlatSpec
import org.scalatest.matchers.should.Matchers

/** What the validator spends on a scene (menger#142): it re-tessellated a ParametricSurface for
  * every check and every animation sample, and an L-system was priced at nothing, so a huge one
  * was expanded by the build before anything refused it. */
class SceneValidatorCostSuite extends AnyFlatSpec with Matchers:

  private val Steps = 8
  // expanding this L-system takes gigabytes; pricing it takes class loading and a few maps
  private val MaxProbeAllocation = 10_000_000L

  private def sceneOf(objects: menger.dsl.SceneObject*): Scene =
    Scene(
      camera = Camera(position = Vec3(0f, 0f, 5f), lookAt = Vec3(0f, 0f, 0f)),
      objects = objects.toList,
      lights = List()
    )

  private final class CountingSurface:
    val calls = AtomicInteger(0)
    val surface: ParametricSurface = ParametricSurface(
      f = (u, v) => { calls.incrementAndGet(); Vec3(u, v, u * v) },
      uRange = (0f, 1f), vRange = (0f, 1f), uSteps = Steps, vSteps = Steps
    )
    /** Calls of `f` that `body` makes. */
    def callsOf(body: => Any): Int =
      calls.set(0)
      val _ = body
      calls.get

  "SceneValidator" should "tessellate a parametric surface once per checked scene" in:
    val counting = CountingSurface()
    val perTessellation = counting.callsOf(counting.surface.toObjectSpec)
    val perContractCheck = counting.callsOf(ParametricSurfaceContracts.check(counting.surface))
    perTessellation should be > 0
    val scene = sceneOf(counting.surface)
    val calls = counting.callsOf(SceneValidator.checkInvariants(LoadedScene.Static(scene)))
    calls shouldBe perTessellation + perContractCheck

  it should "tessellate once per animation sample, not once per check" in:
    val counting = CountingSurface()
    val perTessellation = counting.callsOf(counting.surface.toObjectSpec)
    val perContractCheck = counting.callsOf(ParametricSurfaceContracts.check(counting.surface))
    val scene = sceneOf(counting.surface)
    val animated = LoadedScene.Animated(_ => scene)(Some(12f))
    val calls = counting.callsOf(SceneValidator.checkInvariants(animated))
    calls shouldBe SceneValidator.AnimationSampleCount * (perTessellation + perContractCheck)

  it should "refuse a huge L-system by its predicted expansion, without allocating it" in:
    val huge = sceneOf(LSystem.preset("tree", iterations = 12))
    val threads = java.lang.management.ManagementFactory
      .getPlatformMXBean(classOf[com.sun.management.ThreadMXBean])
    val id = Thread.currentThread.threadId
    val before = threads.getThreadAllocatedBytes(id)
    val findings = SceneValidator.costFindings(huge)
    (threads.getThreadAllocatedBytes(id) - before) should be < MaxProbeAllocation
    findings.map(_.invariant) shouldBe List(SceneValidator.CostInvariant)
    findings.map(_.message).mkString should include("L-system")

  it should "report a scene with a huge L-system as a finding" in:
    val result = SceneValidator.checkInvariants(
      LoadedScene.Static(sceneOf(LSystem.preset("tree", iterations = 12)))
    )
    result.tag shouldBe SceneValidator.Tag.LintFindings
    result.messages.exists(_.startsWith(s"${SceneValidator.CostInvariant}:")) shouldBe true
