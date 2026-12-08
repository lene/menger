package menger.engines.scene

import scala.util.Failure
import scala.util.Success
import scala.util.Try

import menger.common.Color
import menger.failure.Fail
import menger.objects.higher_d.VertexTrace
import menger.spec.ColouringSpec
import menger.spec.ObjectSpec
import menger.spec.VertexValues

/** The colour of each vertex of a spec's projected mesh (menger#192): the spec's colouring
  * applied to the vertex's [[VertexTrace]]. */
object VertexColouring:

  /** `None` for a spec without a colouring, which keeps its plain mesh. */
  def of(spec: ObjectSpec): Option[VertexTrace => Color] =
    spec.colouring.map(colouring =>
      trace => Try(colouring.colourOf(valuesOf(trace), spec.size)) match
        case Success(colour) => colour
        case Failure(cause) => Fail.configuration(failureMessage(spec, colouring, trace, cause))
    )

  private def valuesOf(trace: VertexTrace): VertexValues =
    VertexValues(trace.objectCoordinates, trace.viewCoordinates, trace.eyeDistances)

  // The function's own failure (a component outside [0, 1] or not a number, an index past the
  // end of `p`) with the object and the argument that caused it.
  private def failureMessage(
    spec: ObjectSpec, colouring: ColouringSpec, trace: VertexTrace, cause: Throwable
  ): String =
    val argument = colouring.argumentOf(valuesOf(trace), spec.size)
    s"colouring of ${spec.objectType} (${colouring.kind}): ${cause.getMessage} at " +
      s"${colouring.argumentName}=(${argument.mkString(", ")}) " +
      s"(${argument.size} values)"
