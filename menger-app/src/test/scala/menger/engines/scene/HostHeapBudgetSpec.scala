package menger.engines.scene

import menger.objects.SpongeMesh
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

  it should "hold one level-5 sponge in the packaged launcher's 8 GiB heap, but not two" in:
    // 13,062,144 triangles (menger.objects.SpongeMesh.triangleCount(5)), which build in 960 MiB;
    // the fractional level 4.5 has 13,734,912 and builds in 3,056 MiB. The budget is set by the
    // tesseract-sponge's 452 B per triangle (lene/menger#202, #203), 512 B here
    triangleBudget(8 * GiB) should be >= SpongeMesh.triangleCount(5)
    triangleBudget(8 * GiB) should be >= 13_734_912L
    triangleBudget(8 * GiB) should be < 2 * SpongeMesh.triangleCount(5)

  it should "be 16,252,928 triangles at 8 GiB, where it was 32,505,856 at 256 B" in:
    triangleBudget(8 * GiB) shouldBe 16_252_928L

  it should "err on the safe side of the level-3 tesseract-sponge's measured need" in:
    // 720 MiB is the smallest -Xmx that builds its 1,671,168 triangles (HostHeapBudget's
    // comment): the budget with that heap (plus the reserve) is a little under its triangles, and
    // admits them with 14 % more heap
    val measuredMinimum = 720L * 1024 * 1024
    triangleBudget(measuredMinimum + ReserveBytes) should be < 1_671_168L
    triangleBudget(measuredMinimum * 114 / 100 + ReserveBytes) should be >= 1_671_168L
