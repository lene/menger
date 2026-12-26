package menger.objects.higher_d

import menger.common.Vector

/** The hole caps of a fractional 4D sponge's lower level: each face of `mesh` shrunk to its
  * centre third about its own centroid, which is exactly the opening the next level leaves in
  * that face. `faces` is lazy: do not force it for a high-level sponge unless the caps are
  * needed. */
final case class HoleCaps4D(mesh: Mesh4D) extends Mesh4D:
  type V = mesh.V

  def vertices: Seq[Vector[4]] = faces.flatMap(_.vertices)

  lazy val faces: Seq[Polygon[4, V]] = mesh.faces.map { face =>
    val centre = face.asSeq.reduce(_ + _) / face.vertsPerFace.toFloat
    face.mapVertices(vertex => centre + (vertex - centre) * HoleCaps4D.CapFraction)
  }

object HoleCaps4D:
  val CapFraction: Float = 1f / 3f
