package menger.objects.higher_d

import com.typesafe.scalalogging.LazyLogging
import menger.Slow
import menger.common.TriangleMeshData
import menger.common.Vector
import menger.objects.SpongeByVolume
import org.scalatest.flatspec.AnyFlatSpec
import org.scalatest.matchers.should.Matchers

/** The faces of the nD volume sponges against an oracle that shares no code with `NdSponge`
  * (lene/menger#202).
  *
  * The sponge is a grid of 3^level cells per axis, a cell kept iff at every base-3 digit
  * position at most k of its n coordinates have the digit 1. A grid square (two in-plane axes,
  * a grid plane on each of the other n - 2 "normal" axes) is surrounded by 2^(n-2) cells, one
  * per choice of side on each normal axis. It is drawn iff the pattern of kept cells around it
  * depends on every normal axis: flipping the side on any normal axis changes the pattern for
  * some choice of the others. Then it is a genuine 2-face of the boundary and not part of a
  * flat 3-dimensional (or higher) piece of it, nor inside the solid.
  *
  * In 3D (one normal axis) this is "one side kept, the other not". */
class NdSpongeBoundaryOracleSuite extends AnyFlatSpec with Matchers with LazyLogging:

  import NdSpongeBoundaryOracleSuite.*

  // ---- the oracle itself, in 3D, where the quads of the 3D sponge are an independent check ----

  "The oracle in 3D" should "draw exactly the boundary squares, 2 * 20^L + 4 * 8^L of them" in:
    (1 to 3).foreach { level =>
      val oracle = Oracle(3, level, 1)
      withClue(s"level $level: ") {
        oracle.bendKeys.toSeq shouldBe oracle.boundaryKeys.toSeq
        oracle.bendKeys.length shouldBe 2 * pow(20, level) + 4 * pow(8, level)
      }
    }

  it should "draw exactly the quads of SpongeByVolume" in:
    (1 to 2).foreach { level =>
      val oracle = Oracle(3, level, 1)
      val mesh = SpongeByVolume(Vector.Zero[3], 1f, level.toFloat).toTriangleMesh
      withClue(s"level $level: ") {
        assertDrawnIsBend(oracle, quadCorners(mesh).map(squareOf(_, oracle)))
      }
    }

  // ---- the n-sponges ----

  private val Cases = Seq(
    (4, 1, 1), (4, 2, 1), (4, 3, 1), (4, 1, 2), (4, 2, 2),
    (5, 1, 1), (5, 2, 1), (5, 1, 2), (5, 2, 2), (5, 1, 3), (5, 2, 3),
    (6, 1, 1), (6, 1, 4),
    (7, 1, 1), (7, 1, 5)
  )

  private val SlowCases = Seq((6, 2, 1), (8, 1, 1), (8, 1, 6))

  "NdSponge.volume" should "draw exactly the squares where the boundary bends" in:
    Cases.foreach { (n, level, k) =>
      withClue(s"n = $n, level $level, k = $k: ") {
        assertDrawnIsBend(Oracle(n, level, k), squaresOf(NdSponge.volume(n, level, k), level))
      }
    }

  it should "draw exactly the squares where the boundary bends, the largest ones" taggedAs Slow in:
    SlowCases.foreach { (n, level, k) =>
      withClue(s"n = $n, level $level, k = $k: ") {
        assertDrawnIsBend(Oracle(n, level, k), squaresOf(NdSponge.volume(n, level, k), level))
      }
    }

  "TesseractSponge" should "draw exactly the squares where the boundary bends" in:
    (1 to 2).foreach { level =>
      withClue(s"level $level: ") {
        val oracle = Oracle(4, level, 1)
        val corners = TesseractSponge(level.toFloat).faces.map(face =>
          face.asSeq.map(vertex => (0 until 4).map(vertex(_)))
        )
        assertDrawnIsBend(oracle, corners.map(squareOf(_, oracle)))
      }
    }

  "The 4D sponge at level 1" should "have 72 squares on its outer facet w = -1/2" in:
    val mesh = NdSponge.volume(4, 1, 1)
    val onFacet = (0 until mesh.faceCount).count(face =>
      mesh.faceVertices(face).forall(_(3) == -0.5f)
    )
    onFacet shouldBe 72
    TesseractSponge(1).faces.count(_.asSeq.forall(_(3) == -0.5f)) shouldBe 72

  // ---- the fractional morph ----

  // A fractional level L + f draws level L + 1 whole and the caps of level L (the centre third
  // of each square level L draws) at coverage 1 - f, so that level L + 1's new holes fade in.
  // That only shows level L at f -> 0 if level L + 1 adds no square on a grid plane of level L
  // outside the squares level L draws: such a square would pop up with no cap over it.
  // For k = 1 no square of level L + 1 lies under a cap. For k >= 2 some do, as they did before
  // the bend rule (not made worse by it): 4D 1 -> 2 has 384 squares under a cap, 2 -> 3 13,632,
  // and 5D 1 -> 2 has 2,880.
  private val MorphCases = Seq(
    (4, 0, 1), (4, 1, 1), (4, 2, 1), (4, 1, 2), (4, 2, 2), (5, 0, 1), (5, 1, 1), (5, 1, 2),
    (6, 0, 1)
  )

  "The fractional morph" should "add no square of level L+1 on a plane of a square level L omits" in:
    MorphCases.foreach { (n, level, k) =>
      val report = morphReport(n, level, k)
      logger.info(s"morph n = $n, level $level -> ${level + 1}, k = $k: $report")
      withClue(s"n = $n, level $level, k = $k: $report: ") {
        report.onPlaneOfUndrawn shouldBe 0
      }
    }

  it should "have no square of level L+1 under a cap of level L, for k = 1" in:
    MorphCases.filter(_._3 == 1).foreach { (n, level, k) =>
      withClue(s"n = $n, level $level, k = $k: ") {
        morphReport(n, level, k).underCaps shouldBe 0
      }
    }

  private case class MorphReport(
    squares: Int, offThePlanes: Int, inDrawnSquares: Int, onPlaneOfUndrawn: Int, underCaps: Int
  )

  // The squares of level L + 1 sorted by where they lie relative to level L's grid: off its
  // planes (inside a cell or a wall), in the footprint of a square level L draws (of which
  // those in its centre third lie under the cap), or in the footprint of one it does not.
  private def morphReport(n: Int, level: Int, k: Int): MorphReport =
    val coarse = Oracle(n, level, k)
    val coarseKeys = squaresOf(NdSponge.volume(n, level, k), level).map(coarse.keyOf).toSet
    val fineSquares = squaresOf(NdSponge.volume(n, level + 1, k), level + 1)
    val onPlane = fineSquares.filter { case Square(i, j, coords) =>
      (0 until n).filter(axis => axis != i && axis != j).forall(coords(_) % Base == 0)
    }
    val inDrawn = onPlane.filter { case Square(i, j, coords) =>
      coarseKeys.contains(coarse.keyOf(Square(i, j, coords.map(_ / Base))))
    }
    val underCaps = inDrawn.count(square =>
      square.coords(square.i) % Base == 1 && square.coords(square.j) % Base == 1
    )
    MorphReport(
      fineSquares.size, fineSquares.size - onPlane.size, inDrawn.size,
      onPlane.size - inDrawn.size, underCaps
    )

  // ---- the comparison ----

  private def assertDrawnIsBend(oracle: Oracle, drawn: Seq[Square]): Unit =
    val patterns = drawn.map(oracle.patternOf)
    val normals = oracle.n - 2
    val keys = drawn.map(oracle.keyOf).toArray.sorted
    val expected = oracle.bendKeys
    val inside = patterns.count(_ == oracle.fullPattern)
    val outside = patterns.count(_ == 0L)
    val flat = patterns.count(!isBend(_, normals))
    val summary =
      s"drawn ${drawn.size}, expected ${expected.length}, " +
        s"duplicates ${keys.length - keys.distinct.length}, inside $inside, outside $outside, " +
        s"flat $flat, missing ${expected.toSet.diff(keys.toSet).size}, " +
        s"extra ${keys.toSet.diff(expected.toSet).size}"
    logger.info(s"oracle n = ${oracle.n}, level ${oracle.level}, k = ${oracle.k}: $summary")
    withClue(s"$summary: ") {
      expected.nonEmpty shouldBe true
      keys.distinct.length shouldBe keys.length
      inside shouldBe 0
      outside shouldBe 0
      flat shouldBe 0
      keys.toSeq shouldBe expected.toSeq
    }

  // ---- from meshes to grid squares ----

  private def squaresOf(mesh: IndexedMeshN, level: Int): Seq[Square] =
    (0 until mesh.faceCount).map(face =>
      squareOf(mesh.faceVertices(face), mesh.dimension, pow(Base, level))
    )

  private def squareOf(corners: Seq[Seq[Float]], oracle: Oracle): Square =
    squareOf(corners, oracle.n, oracle.side)

  private def squareOf(corners: Seq[Seq[Float]], n: Int, side: Int): Square =
    val grid = corners.map(_.map(coordinate => math.round((coordinate + 0.5f) * side)))
    val perAxis = (0 until n).map(axis => grid.map(_(axis)))
    val inPlane = (0 until n).filter(perAxis(_).distinct.size == 2)
    withClue(s"corners $corners: ") {
      inPlane.size shouldBe 2
      inPlane.foreach(axis => (perAxis(axis).max - perAxis(axis).min) shouldBe 1)
      (0 until n).filterNot(inPlane.contains).foreach(perAxis(_).distinct.size shouldBe 1)
    }
    Square(inPlane(0), inPlane(1), perAxis.map(_.min).toArray)

  // the quads of a triangle mesh built from pairs of triangles over 4 corners
  private def quadCorners(mesh: TriangleMeshData): Seq[Seq[Seq[Float]]] =
    (0 until mesh.numTriangles by 2).map { triangle =>
      val corners = (0 until 6).map(slot => mesh.indices(triangle * 3 + slot)).distinct
      corners.size shouldBe 4
      corners.map(vertex =>
        (0 until 3).map(axis => mesh.vertices(vertex * mesh.vertexStride + axis))
      )
    }

object NdSpongeBoundaryOracleSuite:

  private val Base = 3
  private val MaxAxes = 8

  private def pow(base: Int, exponent: Int): Int = Seq.fill(exponent)(base).product

  /** A unit square of the grid: its two in-plane axes i < j, and per axis the cell index of its
    * low corner on the in-plane axes, the grid plane on the others. */
  private case class Square(i: Int, j: Int, coords: Array[Int])

  private def dependsOn(pattern: Long, normalAxis: Int, normals: Int): Boolean =
    (0 until (1 << normals)).exists(side =>
      (side >> normalAxis & 1) == 0 &&
        (pattern >>> side & 1L) != (pattern >>> (side | (1 << normalAxis)) & 1L)
    )

  private def isBend(pattern: Long, normals: Int): Boolean =
    (0 until normals).forall(dependsOn(pattern, _, normals))

  /** The kept cells of the sponge of dimension n, level and k, by the digit rule. */
  private final class Oracle(val n: Int, val level: Int, val k: Int):
    val side: Int = pow(Base, level)
    private val strides = Array.tabulate(n)(axis => pow(side, n - 1 - axis))
    private val normalsOf = Array.tabulate(n, n)((i, j) =>
      (0 until n).filter(axis => axis != i && axis != j).toArray
    )
    private val kept: Array[Boolean] = Array.tabulate(pow(side, n)) { index =>
      val cell = (0 until n).map(axis => index / strides(axis) % side)
      (0 until level).forall(position =>
        cell.count(_ / pow(Base, position) % Base == 1) <= k
      )
    }

    def fullPattern: Long = if n == MaxAxes then -1L else (1L << (1 << (n - 2))) - 1

    /** Bit s: whether the cell on side s of the square is kept; bit b of s is the side on the
      * b-th normal axis, 1 meaning the cell on the high side of the plane. */
    def patternOf(square: Square): Long =
      val normals = normalsOf(square.i)(square.j)
      val base = square.coords(square.i) * strides(square.i) +
        square.coords(square.j) * strides(square.j)
      (0 until (1 << normals.length)).foldLeft(0L) { (pattern, sides) =>
        val cells = normals.indices.map { b =>
          normals(b) -> (square.coords(normals(b)) - 1 + (sides >> b & 1))
        }
        val inside = cells.forall((_, c) => c >= 0 && c < side)
        if inside && kept(base + cells.map((axis, c) => c * strides(axis)).sum) then
          pattern | (1L << sides)
        else pattern
      }

    def keyOf(square: Square): Long =
      square.coords.foldLeft(square.i * MaxAxes.toLong + square.j)((key, c) =>
        key * (side + 1) + c
      )

    private def allSquares: Iterator[Square] =
      for
        i <- (0 until n).iterator
        j <- (i + 1 until n).iterator
        normals = normalsOf(i)(j)
        index <- (0L until side.toLong * side * pow(side + 1, normals.length)).iterator
      yield
        val coords = new Array[Int](n)
        coords(i) = (index % side).toInt
        coords(j) = (index / side % side).toInt
        normals.indices.foldLeft(index / side / side) { (rest, b) =>
          coords(normals(b)) = (rest % (side + 1)).toInt
          rest / (side + 1)
        }
        Square(i, j, coords)

    private def keysWhere(wanted: (Long, Int) => Boolean): Array[Long] =
      allSquares.flatMap { square =>
        if wanted(patternOf(square), n - 2) then Some(keyOf(square)) else None
      }.toArray.sorted

    def bendKeys: Array[Long] = keysWhere(isBend)

    def boundaryKeys: Array[Long] =
      keysWhere((pattern, _) => pattern != 0L && pattern != fullPattern)
