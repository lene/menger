package menger.engines.scene

import org.scalatest.flatspec.AnyFlatSpec
import org.scalatest.matchers.should.Matchers

// menger#179: the JVM heap bounds the scene too, not only the GPU memory.
class HostHeapBudgetSpec extends AnyFlatSpec with Matchers:

  import HostHeapBudget.*

  private val GiB = 1024L * 1024 * 1024

  "HostHeapBudget.triangleBudget" should "be the heap beyond the reserve over a triangle's cost" in:
    triangleBudget(8 * GiB) shouldBe (8 * GiB - ReserveBytes) / BytesPerTriangle

  it should "scale with the heap" in:
    triangleBudget(2 * GiB) should be < triangleBudget(8 * GiB)
    triangleBudget(8 * GiB) should be < triangleBudget(32 * GiB)

  it should "be zero, not negative, when the heap is smaller than the reserve" in:
    triangleBudget(ReserveBytes / 2) shouldBe 0L
    triangleBudget(0L) shouldBe 0L

  it should "hold two level-5 volume sponges in the packaged launcher's 8 GiB heap, but not three" in:
    // 13,062,144 triangles each (menger.objects.SpongeByVolume.triangleCount(5)); 512 B per
    // triangle, measured on the surface sponge, held one (lene/menger#202: 256 B, measured on the
    // volume sponges)
    triangleBudget(8 * GiB) should be >= 2 * 13_062_144L
    triangleBudget(8 * GiB) should be < 3 * 13_062_144L

  it should "be 32,505,856 triangles at 8 GiB, where it was 16,252,928 at 512 B" in:
    triangleBudget(8 * GiB) shouldBe 32_505_856L
