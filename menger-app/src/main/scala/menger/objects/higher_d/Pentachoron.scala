package menger.objects.higher_d

import menger.common.Vector

/** Regular pentachoron (5-cell) — 4D simplex.
  * 5 vertices, 10 edges, 10 triangular faces (2D), 5 tetrahedral cells (3D).
  * Decomposes into 20 triangular Face4D[3] faces for rendering.
  *
  * `size` is the circumradius (menger#66): every vertex is at distance `size` from the origin,
  * and the edge length is √(5/2)·size ≈ 1.581·size. */
case class Pentachoron(size: Float = 1f) extends Mesh4D:
  type V = 3

  lazy val vertices: Seq[Vector[4]] =
    // Regular simplex coordinates centered at the origin; their circumradius √3.2·s becomes `size`
    val s = size / scala.math.sqrt(3.2).toFloat
    val r5 = scala.math.sqrt(0.2).toFloat * s     // √(1/5) — restores regular simplex
    val r0 = s                                     // 1
    Seq(
      Vector[4]( r0,  r0,  r0, -r5),
      Vector[4]( r0, -r0, -r0, -r5),
      Vector[4](-r0,  r0, -r0, -r5),
      Vector[4](-r0, -r0,  r0, -r5),
      Vector[4]( 0f,  0f,  0f, 4f * r5)
    )

  private val cellIndices: Seq[Seq[Int]] = Seq(
    Seq(0, 1, 2, 4), Seq(0, 1, 3, 4), Seq(0, 2, 3, 4),
    Seq(1, 2, 3, 4), Seq(0, 1, 2, 3)
  )

  override def cells: Seq[Cell4D] = cellIndices.map(c => c.map(vertices))

  lazy val faces: Seq[Face4D[V]] =
    cellIndices.flatMap { cell =>
      val c = cell
      Seq(
        Face4D[3](IndexedSeq(vertices(c(0)), vertices(c(1)), vertices(c(2)))),
        Face4D[3](IndexedSeq(vertices(c(0)), vertices(c(1)), vertices(c(3)))),
        Face4D[3](IndexedSeq(vertices(c(0)), vertices(c(2)), vertices(c(3)))),
        Face4D[3](IndexedSeq(vertices(c(1)), vertices(c(2)), vertices(c(3))))
      )
    }.distinctBy(f => f.asSeq.map(v => (v(0), v(1), v(2), v(3))).toSet)
