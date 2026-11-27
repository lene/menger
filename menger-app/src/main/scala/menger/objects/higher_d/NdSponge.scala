package menger.objects.higher_d

import java.util.Arrays
import java.util.concurrent.atomic.AtomicInteger

import scala.annotation.tailrec

/** Menger sponges of 4 to 8 dimensions as sets of square faces (menger#166, decision card E2).
  *
  * The n-cube [-0.5, 0.5]^n is split 3 times per axis, level times over. `maxCentreCoordinates`
  * (k) is the most coordinates a kept sub-cube may have in the middle third of its parent: 1
  * gives the 4D `TesseractSponge`, n - 2 removes only the middle cell and its axis neighbours,
  * and n - 1 (the largest value) removes only the middle sub-cube of each step.
  *
  * Faces live on an integer grid in which a finest cell has half-size 1 and the cube spans
  * +-3^level, and are held as packed Long keys: two axis indices, then the n centre coordinates.
  * Sorting the keys finds the faces cells share and drops duplicates. While the volume build
  * merges the faces of the kept cells, the key also carries, in n - 2 low bits, the side (one
  * bit per axis the face does not span) of the cell that emitted it. */
object NdSponge:
  val MinDimension: Int = 4
  val MaxDimension: Int = 8
  val DefaultMaxCentreCoordinates: Int = 1

  private val Base = 3
  private val AxisIndexBits = 3
  // the sign bit stays clear, so keys sort the same as unsigned
  private val KeyBitBudget = 63
  // corners of a square around its centre, once around: (-,-), (+,-), (+,+), (-,+)
  private val CornerSignsI = Array(-1, 1, 1, -1)
  private val CornerSignsJ = Array(-1, -1, 1, 1)
  private val OuterShift = 2
  private val InPlaneAxes = 2
  // the volume recurrence also counts the 3D sponge, which the builds do not accept
  private val MinSpongeDimension = 3
  // the first axis of a face is stored in AxisIndexBits bits, the last axis index is n - 1
  require(
    MaxDimension <= (1 << AxisIndexBits),
    s"a face key stores axis indices in $AxisIndexBits bits, too few for $MaxDimension dimensions"
  )
  // 2 * 3^39 is the largest coordinate range that a Long holds
  private val MaxExactLevel = 39

  /** The offsets (-1, 0 or 1 per axis, the sub-cube's third of its parent) of the sub-cubes kept
    * in one step. */
  def keptOffsets(n: Int, k: Int): IndexedSeq[IndexedSeq[Int]] =
    requireDimensionAndRange(n, k)
    (0 until n).foldLeft(IndexedSeq(IndexedSeq.empty[Int])) { (prefixes, _) =>
      for prefix <- prefixes; offset <- -1 to 1 yield prefix :+ offset
    }.filter(_.count(_ == 0) <= k)

  /** The centres of the kept finest cells, n integers per cell, one cell after the other. */
  def keptCells(n: Int, level: Int, k: Int): Array[Int] =
    requireKeyFits(n, level, k)
    requireBuildable(keptCellCandidates(n, level, k), cellLimit(n), n, level, k, "kept cells")
    val offsets = keptOffsets(n, k).flatten.toArray
    val offsetCount = offsets.length / n
    (0 until level).foldLeft(Array.fill(n)(0)) { (cells, step) =>
      val scale = 2 * power(Base, level - step - 1)
      Array.tabulate(cells.length / n * offsetCount * n) { index =>
        val axis = index % n
        val offset = index / n % offsetCount
        val cell = index / n / offsetCount
        cells(cell * n + axis) + offsets(offset * n + axis) * scale
      }
    }

  /** The faces where the boundary of the sponge bends (lene/menger#202). A face has 2^(n-2) cells
    * around it, one per side on each of the n - 2 axes it does not span; it is drawn iff the
    * pattern of kept cells depends on each of those axes. A face inside the sponge (all cells
    * kept) or outside it (none) depends on none; a face inside a flat piece of the boundary,
    * for example between two cubes of the same 3D facet, does not depend on the axis along
    * the facet, and an internal wall of the projection is no part of the object. */
  def volume(n: Int, level: Int, k: Int = DefaultMaxCentreCoordinates): IndexedMeshN =
    val keys = keysFor(n, level, k)
    requireBuildableFaces(n, level, k)
    val normals = normalAxes(n)
    requireKeyFits(n, level, k, normals)
    val cells = keptCells(n, level, k)
    val cellCount = cells.length / n
    val templates = faceTemplates(keys)
    val raw = new Array[Long](cellCount * templates.length)
    // a face key with the emitting cell's side on each normal axis in its low bits
    (0 until cellCount).foreach { cell =>
      val base = keys.cellBase(cells, cell)
      templates.indices.foreach { template =>
        raw(cell * templates.length + template) =
          ((base + templates(template).key) << normals) | templates(template).side.toLong
      }
    }
    Arrays.sort(raw)
    meshOf(keys, bendFaces(raw, normals))

  // Work done on the calling thread, for tests that show a path builds no mesh and counts no
  // more than it must (menger#183): they cannot read a count that other threads move.
  private val meshesBuilt = ThreadLocal.withInitial(() => AtomicInteger(0))

  /** The meshes `volume` built on this thread so far. */
  private[menger] def meshesBuiltOnThisThread: Int = meshesBuilt.get.get

  /** A cheap bound on the number of faces, which is also the number of face keys the build
    * handles before merging: the faces of all kept cells (more than the faces drawn, which
    * `faceCount` counts exactly). Saturates at Long.MaxValue. */
  def upperBoundFaces(n: Int, level: Int, k: Int): Long =
    requireDimensionAndRange(n, k)
    require(level >= 0, s"level must not be negative, got $level")
    saturatingMultiply(NCube.faceCount(n).toLong, saturatingPower(keptPerStep(n, k), level))

  /** The number of faces of the sponge, without building a mesh: counted exactly by
    * `volumeFaceCount`. When the upper bound saturates (a huge level) the result is
    * Long.MaxValue at once: an upper limit, not an exact count. Callers guard with
    * `isBuildable`. */
  def faceCount(n: Int, level: Int, k: Int): Long =
    requireDimensionAndRange(n, k)
    require(level >= 0, s"level must not be negative, got $level")
    if upperBoundFaces(n, level, k) == Long.MaxValue then Long.MaxValue
    else volumeFaceCount(n, level, k).min(BigInt(Long.MaxValue)).toLong

  /** The faces of the volume sponge by a recurrence over the levels, with no arrays of faces.
    *
    * A face is a unit square of the finest grid: it spans two "in-plane" axes and has n - 2
    * "normal" axes, on each of which it sits between two neighbouring cells or on the outer
    * boundary. The mesh draws it when the pattern of kept cells around it depends on every
    * normal axis.
    *
    * On an interior normal axis, the base-3 digits of the two neighbouring cells agree down to
    * the "split level", where they are (0, 1) or (1, 2), and below it they are (2, 0): at the
    * split level exactly one side has the middle digit, above it both do or neither, below it
    * neither. With, at one level, c in-plane axes with the middle digit, a unsplit normal axes
    * with it and m normal axes splitting there, a cell is kept iff c + a + (the number of the
    * m axes on whose middle side it lies) <= k at every level. So some cell is kept iff
    * c + a <= k at every level, and the pattern depends on the m axes splitting at a level iff
    * moreover c + a + m > k there (then the cells on the middle side of j of the axes are kept
    * iff j <= k - c - a < m, so each axis matters). A boundary axis depends iff some cell is
    * kept, and never has a middle digit. `unsplitWays` counts the digit choices level by
    * level. */
  private[higher_d] def volumeFaceCount(n: Int, level: Int, k: Int): BigInt =
    require(
      n >= MinSpongeDimension && k >= 1 && k <= n - 1 && level >= 0,
      s"volumeFaceCount needs n >= $MinSpongeDimension, 1 <= k <= n - 1 and level >= 0, " +
        s"got n=$n, level=$level, k=$k"
    )
    val normals = normalAxes(n)
    val bendWays = unsplitWays(level, normals, k)
    val perAxisPair = (0 to normals).map { boundary =>
      binomialBig(normals, boundary) * twoTo(boundary) * bendWays(normals - boundary)
    }.sum
    binomialBig(n, InPlaneAxes) * perAxisPair

  /** For each number u of unsplit interior normal axes, the ways to choose the digits of levels
    * 1 to `level` of a face whose pattern depends on all of them. */
  private def unsplitWays(level: Int, normals: Int, k: Int): IndexedSeq[BigInt] =
    val beyondFinest =
      IndexedSeq.tabulate(normals + 1)(u => if u == 0 then BigInt(1) else BigInt(0))
    (level to 1 by -1).foldLeft(beyondFinest) { (next, lv) =>
      IndexedSeq.tabulate(normals + 1)(waysAtLevel(_, lv == level, k, next))
    }

  private def waysAtLevel(
    unsplit: Int, finest: Boolean, k: Int, next: IndexedSeq[BigInt]
  ): BigInt =
    val terms = for
      splitting <- 0 to unsplit
      if !finest || splitting == unsplit
      middle <- 0 to unsplit - splitting
      inPlane <- 0 to InPlaneAxes
      if middle + inPlane <= k && (splitting == 0 || middle + inPlane + splitting > k)
    yield
      val rest = unsplit - splitting
      binomialBig(unsplit, splitting) * twoTo(splitting) *
        binomialBig(rest, middle) * twoTo(rest - middle) *
        binomialBig(InPlaneAxes, inPlane) * twoTo(InPlaneAxes - inPlane) *
        next(rest)
    terms.sum

  // the axes a face does not span
  private def normalAxes(n: Int): Int = n - InPlaneAxes

  private def binomialBig(n: Int, k: Int): BigInt = BigInt(binomial(n, k))

  private def twoTo(exponent: Int): BigInt = BigInt(1) << exponent

  /** Whether `volume` can build this sponge at all: the arguments are in range, the face key
    * (with the side bits) fits a Long and every array the build allocates fits an Int. Says
    * nothing about memory. The `require`s of the build check the same predicates. */
  def isBuildable(n: Int, level: Int, k: Int): Boolean =
    inRange(n, k) && level >= 0 && keyFits(n, level, normalAxes(n)) &&
      upperBoundFaces(n, level, k) <= FaceLimit &&
      keptCellCandidates(n, level, k) <= cellLimit(n)

  private val FaceLimit: Int = Int.MaxValue / IndexedMeshN.CornersPerFace

  private def cellLimit(n: Int): Int = Int.MaxValue / n

  private def keptCellCandidates(n: Int, level: Int, k: Int): Long =
    saturatingPower(keptPerStep(n, k), level)

  private def requireBuildableFaces(n: Int, level: Int, k: Int): Unit =
    requireBuildable(upperBoundFaces(n, level, k), FaceLimit, n, level, k, "faces")

  private def requireBuildable(
    candidates: Long, limit: Int, n: Int, level: Int, k: Int, what: String
  ): Unit =
    require(
      candidates <= limit,
      s"a ${n}D sponge of level $level (k=$k) is too large to build: up to $candidates $what, " +
        s"more than an array can hold ($limit)"
    )

  private def inRange(n: Int, k: Int): Boolean =
    n >= MinDimension && n <= MaxDimension && k >= 1 && k <= n - 1

  private def requireDimensionAndRange(n: Int, k: Int): Unit =
    require(
      n >= MinDimension && n <= MaxDimension,
      s"dimension must be between $MinDimension and $MaxDimension, is $n"
    )
    require(
      k >= 1 && k <= n - 1,
      s"maxCentreCoordinates must be in the range 1..${n - 1} for dimension $n, is $k"
    )

  // coordinates 0..2*3^level need this many bits
  private def coordinateBits(level: Int): Int =
    if level > MaxExactLevel then java.lang.Long.SIZE
    else (BigInt(Base).pow(level) * 2).bitLength

  // ponytail: n * bits + 6 <= 63 caps the level at 3 for n = 8, 4 for n = 7, 5 for n = 6,
  // 6 for n = 5 and 8 for n = 4; wider keys would need two Longs per face.
  // `extraBits` is what a build appends to the key: the volume build adds the emitting cell's
  // side on each of the n - 2 normal axes; no buildable volume sponge comes close to the limit
  // with them (the widest, 4D level 4, needs 40 bits)
  private def keyFits(n: Int, level: Int, extraBits: Int = 0): Boolean =
    n * coordinateBits(level) + 2 * AxisIndexBits + extraBits <= KeyBitBudget

  private def requireKeyFits(n: Int, level: Int, k: Int, extraBits: Int = 0): Unit =
    requireDimensionAndRange(n, k)
    require(level >= 0, s"level must not be negative, got $level")
    require(
      keyFits(n, level, extraBits),
      s"N=$n, L=$level: the face key is too wide ($n coordinates of ${coordinateBits(level)} " +
        s"bits, two axis indices and $extraBits further bits do not fit in $KeyBitBudget bits)"
    )

  private[higher_d] def keysFor(n: Int, level: Int, k: Int): FaceKeys =
    requireKeyFits(n, level, k)
    FaceKeys(n, coordinateBits(level), power(Base, level))

  private def power(base: Int, exponent: Int): Int =
    (0 until exponent).foldLeft(1)((result, _) => result * base)

  private def binomial(n: Int, k: Int): Long =
    (1 to k).foldLeft(1L)((acc, i) => acc * (n - k + i) / i)

  /** Sub-cubes with j middle coordinates: C(n,j) places, 2^(n-j) outer thirds on the others. */
  private def keptPerStep(n: Int, k: Int): Long =
    (0 to k).map(j => binomial(n, j) * (1L << (n - j))).sum

  private def saturatingMultiply(a: Long, b: Long): Long =
    if a == 0 || b == 0 then 0L
    else if a > Long.MaxValue / b then Long.MaxValue
    else a * b

  // stops multiplying once the product has saturated: base is at least 2, level may be huge
  @tailrec
  private def saturatingPower(base: Long, exponent: Int, product: Long = 1L): Long =
    if exponent == 0 || product == Long.MaxValue then product
    else saturatingPower(base, exponent - 1, saturatingMultiply(product, base))

  /** A face key, its parts added to or taken from the key of the cell it belongs to: the key of
    * a face is the key of its centre point plus the axis pair. */
  private[higher_d] final case class FaceKeys(n: Int, bits: Int, extent: Int):
    private val coordinateMask = (1L << bits) - 1
    private val coordinatesBits = n * bits
    private val coordinatesMask = (1L << coordinatesBits) - 1

    def shift(axis: Int): Int = (n - 1 - axis) * bits

    def unit(axis: Int): Long = 1L << shift(axis)

    def header(i: Int, j: Int): Long = ((i.toLong << AxisIndexBits) | j) << coordinatesBits

    /** The point with these centre coordinates, without axis indices. */
    def cellBase(cells: Array[Int], cell: Int): Long =
      (0 until n).foldLeft(0L)((key, axis) =>
        key | ((cells(cell * n + axis) + extent).toLong << shift(axis))
      )

    def coordinate(key: Long, axis: Int): Int =
      ((key >>> shift(axis)) & coordinateMask).toInt - extent

    def firstAxis(key: Long): Int = ((key >>> (coordinatesBits + AxisIndexBits)) & axisMask).toInt

    def secondAxis(key: Long): Int = ((key >>> coordinatesBits) & axisMask).toInt

    def corner(faceKey: Long, signI: Int, signJ: Int): Long =
      (faceKey & coordinatesMask) +
        signI * unit(firstAxis(faceKey)) + signJ * unit(secondAxis(faceKey))

    private def axisMask = (1L << AxisIndexBits) - 1

  /** A face of a cell: the key to add to the cell's, and the side of the cell on the face's
    * normal axes (bit b set: the face lies on the high side of the cell on the b-th of them). */
  private final case class FaceTemplate(key: Long, side: Int)

  /** One face for every pair of axes and choice of side on the others, as the key to add to a
    * cell's: the sides are +-1 from the cell's centre, a face's half-size is 1. */
  private def faceTemplates(keys: FaceKeys): Array[FaceTemplate] =
    val n = keys.n
    (for
      i <- 0 until n
      j <- i + 1 until n
      others = (0 until n).filter(axis => axis != i && axis != j)
      sides <- 0 until (1 << others.size)
    yield FaceTemplate(
      others.zipWithIndex.foldLeft(keys.header(i, j)) { case (key, (axis, bit)) =>
        key + (if (sides >> bit & 1) == 1 then keys.unit(axis) else -keys.unit(axis))
      },
      sides
    )).toArray

  /** The distinct values of a sorted array; the array itself is overwritten. */
  private def uniqueValues(sorted: Array[Long]): Array[Long] =
    @tailrec
    def runEnd(from: Int, next: Int): Int =
      if next < sorted.length && sorted(next) == sorted(from) then runEnd(from, next + 1)
      else next

    @tailrec
    def compact(from: Int, written: Int): Int =
      if from >= sorted.length then written
      else
        val end = runEnd(from, from + 1)
        sorted(written) = sorted(from)
        compact(end, written + 1)

    Arrays.copyOf(sorted, compact(0, 0))

  /** The faces the volume draws, from the sorted face keys with the side of the emitting cell
    * in their low `normals` bits: of the keys of one face, the pattern of those sides (a bit per
    * side) must depend on every normal axis. The array itself is overwritten. */
  private def bendFaces(sorted: Array[Long], normals: Int): Array[Long] =
    val flipMasks = lowSideMasks(normals)
    val sidesMask = (1L << normals) - 1

    @tailrec
    def runEnd(face: Long, next: Int): Int =
      if next < sorted.length && sorted(next) >>> normals == face then runEnd(face, next + 1)
      else next

    @tailrec
    def emittingSides(index: Int, end: Int, pattern: Long): Long =
      if index >= end then pattern
      else emittingSides(index + 1, end, pattern | (1L << (sorted(index) & sidesMask).toInt))

    @tailrec
    def compact(from: Int, written: Int): Int =
      if from >= sorted.length then written
      else
        val face = sorted(from) >>> normals
        val end = runEnd(face, from + 1)
        val keep = dependsOnEveryAxis(emittingSides(from, end, 0L), flipMasks)
        if keep then sorted(written) = face
        compact(end, if keep then written + 1 else written)

    Arrays.copyOf(sorted, compact(0, 0))

  /** Per normal axis, a mask over the bit positions of a pattern (a bit per side, see
    * `bendFaces`): the positions of the sides on the low side of that axis. The side that
    * differs from side s only on that axis is s + 2^axis, so shifting the pattern right by
    * 2^axis lines it up with the low sides; the pattern depends on the axis iff the shifted
    * and the unshifted pattern differ under the mask. */
  private def lowSideMasks(normals: Int): Array[Long] =
    Array.tabulate(normals) { axis =>
      (0 until (1 << normals)).filter(side => (side >> axis & 1) == 0)
        .foldLeft(0L)((mask, side) => mask | (1L << side))
    }

  private def dependsOnEveryAxis(pattern: Long, lowSides: Array[Long]): Boolean =
    lowSides.indices.forall { axis =>
      ((pattern ^ (pattern >>> (1 << axis))) & lowSides(axis)) != 0L
    }

  private def meshOf(keys: FaceKeys, faces: Array[Long]): IndexedMeshN =
    meshesBuilt.get.incrementAndGet()
    val n = keys.n
    val cornerKeys = Array.tabulate(faces.length * IndexedMeshN.CornersPerFace) { index =>
      val corner = index % IndexedMeshN.CornersPerFace
      keys.corner(faces(index / IndexedMeshN.CornersPerFace),
        CornerSignsI(corner), CornerSignsJ(corner))
    }
    val sortedCorners = cornerKeys.clone
    Arrays.sort(sortedCorners)
    val vertexKeys = uniqueValues(sortedCorners)
    require(
      vertexKeys.length.toLong * n <= Int.MaxValue,
      s"a ${n}D sponge with ${vertexKeys.length} vertices is too large to build"
    )
    val gridSize = (OuterShift * keys.extent).toFloat
    IndexedMeshN(
      n,
      Array.tabulate(vertexKeys.length * n)(index =>
        keys.coordinate(vertexKeys(index / n), index % n).toFloat / gridSize
      ),
      cornerKeys.map(Arrays.binarySearch(vertexKeys, _))
    )
