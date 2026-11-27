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

  it should "hold twelve level-4 sponges in the packaged launcher's 8 GiB heap, but not thirteen" in:
    // 672,768 triangles each (menger.objects.SpongeMesh.triangleCount(4)); a level-5 sponge
    // (13,062,144) is over this budget although it builds in 960 MiB: the budget is set by the
    // tesseract-sponge's 994 B per triangle (lene/menger#202), 1,024 B here
    triangleBudget(8 * GiB) should be >= 12 * 672_768L
    triangleBudget(8 * GiB) should be < 13 * 672_768L

  it should "be 8,126,464 triangles at 8 GiB, where it was 32,505,856 at 256 B" in:
    triangleBudget(8 * GiB) shouldBe 8_126_464L

  it should "err on the safe side of the level-3 tesseract-sponge's measured need" in:
    // 1,584 MiB is the smallest -Xmx that builds its 1,671,168 triangles (HostHeapBudget's
    // comment): the budget with that heap (plus the reserve) is a little under its triangles, and
    // admits them with 4 % more heap
    val measuredMinimum = 1584L * 1024 * 1024
    triangleBudget(measuredMinimum + ReserveBytes) should be < 1_671_168L
    triangleBudget(measuredMinimum * 104 / 100 + ReserveBytes) should be >= 1_671_168L
