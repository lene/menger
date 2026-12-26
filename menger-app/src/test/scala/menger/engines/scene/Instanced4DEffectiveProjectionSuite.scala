package menger.engines.scene

import scala.collection.mutable

import io.github.lene.optix.OptiXRenderer
import menger.geometry.MengerRenderer
import menger.spec.ObjectSpec
import menger.spec.Projection4DSpec
import org.scalatest.Outcome
import org.scalatest.flatspec.AnyFlatSpec
import org.scalatest.matchers.should.Matchers

/** The GPU IFS fractals project in the shader with the eye and screen the host hands them, and
  * their geometry is scaled by `size` before that projection: so the host hands them the eye and
  * screen in units of `size` (menger#66), and the fractal projects to size times its unit
  * projection. No shader changes. */
class Instanced4DEffectiveProjectionSuite extends AnyFlatSpec with Matchers:

  private val nativeAvailable: Boolean =
    try
      val _ = OptiXRenderer.isLibraryLoaded
      true
    catch case _: Throwable => false

  override def withFixture(test: NoArgTest): Outcome =
    if nativeAvailable then super.withFixture(test) else cancel("OptiX native library not available")

  private final case class Added(scale: Float, proj: Projection4DSpec)

  private def recordedInstances(spec: ObjectSpec): Seq[Added] =
    val added = mutable.ArrayBuffer.empty[Added]
    val recording = IFS4DType(
      "menger4d",
      (_, _, _, _, scale, proj, _) =>
        added += Added(scale, proj)
        io.github.lene.optix.InstanceId(added.size)
    )
    val renderer = new MengerRenderer()
    try Instanced4DSceneBuilder(recording).buildScene(List(spec), renderer, 8).get
    finally renderer.dispose()
    added.toSeq

  "Instanced4DSceneBuilder" should "hand the shader an eye and screen scaled by the size" in:
    val view = Projection4DSpec(eyeW = 4f, screenW = 2f, rotXW = 12f, rotYW = 3f, rotZW = 1f)
    val spec = ObjectSpec(
      "menger4d", size = 1.5f, level = Some(1f), projection = Some(view)
    )
    recordedInstances(spec) shouldBe Seq(Added(1.5f, view.scaledBy(1.5f)))

  it should "hand the default view, scaled, to a fractal without a projection" in:
    val spec = ObjectSpec("menger4d", size = 0.8f, level = Some(2f))
    recordedInstances(spec) shouldBe Seq(Added(0.8f, Projection4DSpec.default.scaledBy(0.8f)))

  it should "scale both instances of a fractional level" in:
    val spec = ObjectSpec("menger4d", size = 2f, level = Some(1.5f))
    recordedInstances(spec).map(_.proj).distinct shouldBe
      Seq(Projection4DSpec.default.scaledBy(2f))
