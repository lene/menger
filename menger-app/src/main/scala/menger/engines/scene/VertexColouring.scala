package menger.engines.scene

import menger.common.Color
import menger.objects.higher_d.VertexTrace
import menger.spec.ObjectSpec

/** The colour of each vertex of a spec's projected mesh (menger#192): the spec's colouring
  * applied to the vertex's [[VertexTrace]]. */
object VertexColouring:

  /** `None` for a spec without a colouring, which keeps its plain mesh. */
  def of(spec: ObjectSpec): Option[VertexTrace => Color] =
    spec.colouring.map(colouring =>
      trace => colouring.colourOf(trace.coordinates, trace.eyeDistances, spec.size)
    )
