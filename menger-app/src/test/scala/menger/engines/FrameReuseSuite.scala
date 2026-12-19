package menger.engines

import java.util.concurrent.atomic.AtomicInteger
import java.util.concurrent.atomic.AtomicReference

import io.github.lene.optix.OptiXRenderer
import menger.common.CausticsConfig
import menger.common.ImageSize
import menger.common.ProfilingConfig
import menger.common.RenderConfig
import menger.config.CausticsSettings
import menger.config.ExecutionConfig
import menger.config.TAnimationConfig
import menger.dsl.Camera
import menger.dsl.Color
import menger.dsl.Material
import menger.dsl.Scene
import menger.dsl.Sponge
import menger.dsl.SpongeType
import menger.dsl.Vec3
import menger.engines.scene.VramBudget
import menger.geometry.MengerRenderer
import menger.optix.OptiXRendererWrapper
import org.scalatest.flatspec.AnyFlatSpec
import org.scalatest.matchers.should.Matchers

/** menger#191: frames whose objects keep their integer level and fractional method reuse the
  * meshes and acceleration structures the renderer holds, and update in place what changed: the
  * level fraction, the material, the pose. A frame that does not is a clear and a full rebuild. */
class FrameReuseSuite extends AnyFlatSpec with Matchers:

  given ProfilingConfig = ProfilingConfig.disabled

  private val imageSize = ImageSize(64, 48)
  private val caustics = CausticsSettings(CausticsConfig())
  private val steel = Material.Steel
  private val bronze = Material(color = Color(0.8f, 0.5f, 0.2f), metallic = 1f, roughness = 0.3f)
  private val glass = Material.Glass
  private val turn = 0.4f
  private val shift = 0.3f
  private val SpareBytes = 16L * VramBudget.BytesPerMiB
  private val PlentyFreeBytes = 16L * 1024 * VramBudget.BytesPerMiB

  private final case class Frame(
    level: Float, material: Material = steel, x: Float = 0f, rotationY: Float = 0f
  )

  private def sceneOf(frame: Frame): Scene = Scene(
    Camera.Default,
    List(Sponge(
      SpongeType.Mesh, pos = Vec3(frame.x, 0f, 0f), level = frame.level,
      material = Some(frame.material), rotation = Vec3(0f, frame.rotationY, 0f)
    ))
  )

  /** Plays `frames` through `prepareFrame` on a real renderer, and counts how often the
    * renderer's instances were cleared, which is every full rebuild. */
  private def clearsPlaying(frames: List[Frame], freeAfterFirst: Option[Long] = None): Int =
    val clears = AtomicInteger(0)
    // The device's free memory, once the first frame is built (what the first frame has to
    // build is not the point), and no first render still to come to take memory. Where the
    // test sets none, plenty: what the frames reuse does not depend on the machine's free
    // memory, which other processes on the device lower (menger#219).
    val free = AtomicReference[Option[Long]](None)
    val wrapper = new OptiXRendererWrapper(ExecutionConfig().maxInstances):
      override protected def newRenderer: OptiXRenderer = new MengerRenderer:
        override def clearAllInstances(): Unit =
          val _ = clears.incrementAndGet()
          super.clearAllInstances()
    val engine = new AnimationEngine(
      sceneFunction = t => sceneOf(frames(t.toInt)),
      animConfig = TAnimationConfig(
        startT = 0f, endT = frames.size.toFloat, frames = frames.size, savePattern = "f-%d.png"),
      executionConfig = ExecutionConfig(),
      renderConfig = RenderConfig.Default,
      causticsSettings = caustics
    ):
      override protected val rendererWrapper: OptiXRendererWrapper = wrapper
      // A rebuild clears the scene first, and what it held is free then.
      override protected def freeGpuMemoryBytes: Option[Long] =
        free.get.map(f => if clears.get > 1 then PlentyFreeBytes else f)
          .orElse(Some(PlentyFreeBytes))
      override protected def firstRenderPending: Boolean =
        free.get.isEmpty && super.firstRenderPending
    try
      frames.indices.foreach { index =>
        val configs = FrameRebuild.configsAt(engine.sceneFunction, index.toFloat, caustics).get
        engine.prepareFrame(configs, index.toFloat, imageSize)
        if index == 0 then free.set(freeAfterFirst)
      }
      clears.get
    finally wrapper.dispose()

  private def needsGpu(): Unit =
    assume(OptiXRenderer.isLibraryLoaded, "OptiX native library not loaded")

  "An animation of an opaque sponge" should
    "rebuild once for frames that differ in fraction, material and pose only" in:
    needsGpu()
    val frames = List(
      Frame(2.2f),
      Frame(2.5f, bronze, x = shift, rotationY = turn),
      Frame(2.8f, steel, x = 2 * shift, rotationY = 2 * turn)
    )
    clearsPlaying(frames) shouldBe 1

  it should "rebuild when an integer level is crossed" in:
    needsGpu()
    clearsPlaying(List(Frame(2.8f), Frame(2.9f), Frame(3.1f), Frame(3.2f))) shouldBe 2

  it should "rebuild when its material crosses the refractive switch" in:
    needsGpu()
    clearsPlaying(List(Frame(2.5f), Frame(2.6f, glass), Frame(2.7f, glass))) shouldBe 2

  it should "rebuild when its level becomes a whole one" in:
    needsGpu()
    clearsPlaying(List(Frame(2.5f), Frame(3f))) shouldBe 2

  // A vertex alpha update copies into the buffer the renderer holds and allocates nothing, so a
  // card with almost nothing free takes the frame in place, as one with plenty free does.
  // (level 3.x draws the level 4 mesh, 1.4M triangles)
  private val sameFraction = List(Frame(3.2f), Frame(3.5f))
  private val almostNothingFree = Some(VramBudget.HeadroomBytes + SpareBytes)

  it should "update a fraction change in place when almost no device memory is free" in:
    needsGpu()
    clearsPlaying(sameFraction, almostNothingFree) shouldBe 1

  it should "update that fraction change in place when plenty is free" in:
    needsGpu()
    clearsPlaying(sameFraction, Some(PlentyFreeBytes)) shouldBe 1
