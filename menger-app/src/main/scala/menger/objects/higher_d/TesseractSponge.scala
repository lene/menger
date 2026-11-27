package menger.objects.higher_d

import menger.common.Const
import menger.common.NotYetImplementedException
import menger.common.Vector


/** @param size scale of the whole sponge; 1 matches `Tesseract(1)`. Was missing, so a DSL
  *             `TesseractSponge(size = 2.5f)` rendered at unit size (usability review 2026-09,
  *             F27). */
class TesseractSponge(level: Float, size: Float = 1f) extends Fractal4D(level):

  require(level >= 0, "Level must be non-negative")
  require(size > 0, s"Size must be positive, got $size")

  lazy val vertices: Seq[Vector[4]] = faces.flatMap(_.asSeq).distinct
  lazy val faces: Seq[Face4D[V]] =
    val unitFaces = TesseractSponge.faceBoundary(level.toInt)
    if size == 1f then unitFaces else unitFaces.map(_ / (1f / size))
  override def cells: Seq[Cell4D] = Seq.empty

  @SuppressWarnings(Array("org.wartremover.warts.Throw"))
  def isInSponge(point: Vector[4]): Boolean =
    if level <= 0 then
      val cubeVertices: Seq[Vector[4]] = faces.flatMap(_.asSeq)
      isInCube(point, cubeVertices)
    else
      throw NotYetImplementedException(s"isInSponge for level $level > 0")

  private[higher_d] def isInCube(point: Vector[4], cubeVertices: Seq[Vector[4]]): Boolean =
    // Get unique vertices (faces may share vertices)
    val uniqueVertices = cubeVertices.distinct

    require(uniqueVertices.size == 16, s"A 4D cube must have exactly 16 vertices, got ${uniqueVertices.size}")

    // Validate that edges are parallel to axes: each dimension should have exactly 2 distinct values
    (0 to 3).foreach { i =>
      val distinctValues = uniqueVertices.map(_(i)).distinct.size
      require(distinctValues == 2,
        s"Cube edges must be parallel to axes: dimension $i has $distinctValues distinct values, expected 2")
    }

    val minBound: Vector[4] = Vector[4](
      (0 to 3).map(i => uniqueVertices.map(_(i)).min) *
    )
    val maxBound: Vector[4] = Vector[4](
      (0 to 3).map(i => uniqueVertices.map(_(i)).max) *
    )
    (0 to 3).forall(i =>
        point(i) >= minBound(i) - Const.epsilon &&
          point(i) <= maxBound(i) + Const.epsilon
      )

object TesseractSponge:

  // the faces of the 4D sponge of NdSponge's rule A (k = 1)
  private val Dimension = 4
  private val MaxCentreCoordinates = 1

  /** The faces of the sponge, each once: the squares where its boundary bends. A square inside
    * the sponge, one inside a flat 3D piece of its boundary (an internal wall of the projection)
    * and a copy of one are not part of it. Keeping every copy put 2-4 coincident faces wherever
    * sub-tesseracts touch, and glass refracted at each of them (usability review 2026-09,
    * session 2, F55); the rule is `NdSponge.volume`'s (lene/menger#202). */
  private def faceBoundary(level: Int): Seq[Face4D[4]] =
    val mesh = NdSponge.volume(Dimension, level, MaxCentreCoordinates)
    (0 until mesh.faceCount).map { face =>
      val corners = mesh.faceVertices(face).map(corner => Vector[4](corner*))
      Face4D(corners(0), corners(1), corners(2), corners(3))
    }
