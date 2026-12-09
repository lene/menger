package menger.engines.scene

/** Measures on rendered RGBA images, for tests that need "this is visible" to be a number. */
private[scene] object ImageMeasure:

  private val BytesPerPixel = 4
  private val ByteMask = 0xff
  private val ChannelsPerPixel = 3

  final case class Rgb(r: Int, g: Int, b: Int):
    def chroma: Int = math.max(r, math.max(g, b)) - math.min(r, math.min(g, b))
    def distance(other: Rgb): Int =
      math.abs(r - other.r) + math.abs(g - other.g) + math.abs(b - other.b)

  def pixels(image: Array[Byte]): IndexedSeq[Rgb] =
    image.grouped(BytesPerPixel).map(p =>
      Rgb(p(0) & ByteMask, p(1) & ByteMask, p(2) & ByteMask)
    ).toIndexedSeq

  /** The pixels where `image` differs from `background` by more than `tolerance`: the object. */
  def covered(image: Array[Byte], background: Array[Byte], tolerance: Int): IndexedSeq[Int] =
    val (a, b) = (pixels(image), pixels(background))
    a.indices.filter(i => a(i).distance(b(i)) > tolerance)

  /** Mean over `region` of max - min of the colour channels: 0 for grey, large for coloured. */
  def meanChroma(image: Array[Byte], region: Seq[Int]): Double =
    val p = pixels(image)
    region.map(i => p(i).chroma.toDouble).sum / region.size

  /** Mean over `region` of the summed absolute channel difference, per channel. */
  def meanDifference(a: Array[Byte], b: Array[Byte], region: Seq[Int]): Double =
    val (pa, pb) = (pixels(a), pixels(b))
    region.map(i => pa(i).distance(pb(i)).toDouble).sum / (region.size * ChannelsPerPixel)

  /** The pixels of `region` that differ between `a` and `b` by more than `tolerance`. */
  def differingAt(a: Array[Byte], b: Array[Byte], region: Seq[Int], tolerance: Int): Seq[Int] =
    val (pa, pb) = (pixels(a), pixels(b))
    region.filter(i => pa(i).distance(pb(i)) > tolerance)

  def differing(a: Array[Byte], b: Array[Byte], region: Seq[Int], tolerance: Int): Int =
    differingAt(a, b, region, tolerance).size

  def allPixels(image: Array[Byte]): Range = 0 until image.length / BytesPerPixel
