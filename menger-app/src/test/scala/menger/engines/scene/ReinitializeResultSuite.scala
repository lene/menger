package menger.engines.scene

import io.github.lene.optix.OptiXRenderer
import menger.common.EnvironmentException
import menger.common.ProfilingConfig
import menger.spec.ObjectSpec
import org.scalamock.scalatest.MockFactory
import org.scalatest.flatspec.AnyFlatSpec
import org.scalatest.matchers.should.Matchers

/** menger#138: `OptiXRenderer.reinitialize` disposes the native handle first and answers whether
  * it could create a new one. A builder that went on after a `false` added instances to a dead
  * renderer, and the failure showed up later as an unrelated exception or a blank render. The
  * mocked renderer allows no call after the failed reinitialize. */
class ReinitializeResultSuite extends AnyFlatSpec with Matchers with MockFactory:

  given ProfilingConfig = ProfilingConfig.disabled

  private val RendererCapacity = 64
  private val Needed = 512

  private def renderer(reinitializeSucceeds: Boolean): OptiXRenderer =
    val renderer = mock[OptiXRenderer]
    (() => renderer.maxInstances).expects().returning(RendererCapacity).anyNumberOfTimes()
    (renderer.reinitialize _).expects(Needed).returning(reinitializeSucceeds).once()
    renderer

  "InstanceCapacity.grow" should
    "raise an environment failure naming the capacity when the renderer cannot be recreated" in:
    val failure = the[EnvironmentException] thrownBy
      InstanceCapacity.grow(renderer(reinitializeSucceeds = false), Needed)
    failure.getMessage should include(Needed.toString)

  it should "leave a renderer that was recreated alone" in:
    InstanceCapacity.grow(renderer(reinitializeSucceeds = true), Needed)

  "TesseractEdgeSceneBuilder.buildScene" should "fail the build when the renderer cannot grow" in:
    val spec = ObjectSpec(objectType = "tesseract", edgeRadius = Some(0.02f))
    val result =
      TesseractEdgeSceneBuilder(".").buildScene(List(spec), renderer(false), Needed)
    result.failed.get shouldBe an[EnvironmentException]

  "TriangleMeshSceneBuilder.buildScene" should "fail the build when the renderer cannot grow" in:
    val spec = ObjectSpec(objectType = "cube", edgeRadius = Some(0.02f))
    val result = TriangleMeshSceneBuilder(".").buildScene(List(spec), renderer(false), Needed)
    result.failed.get shouldBe an[EnvironmentException]
