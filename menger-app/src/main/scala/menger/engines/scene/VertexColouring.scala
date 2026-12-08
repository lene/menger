package menger.engines.scene

import scala.util.Failure
import scala.util.Success
import scala.util.Try

import menger.common.Color
import menger.common.ConfigurationException
import menger.failure.Fail
import menger.objects.higher_d.NdSponge
import menger.objects.higher_d.VertexTrace
import menger.spec.ColouringSpec
import menger.spec.ObjectRotation
import menger.spec.ObjectSpec
import menger.spec.ObjectType
import menger.spec.VertexValues

/** The colour of each vertex of a spec's projected mesh (menger#192): the spec's colouring
  * applied to the vertex's [[VertexTrace]]. */
object VertexColouring:

  /** `None` for a spec without a colouring, which keeps its plain mesh. */
  def of(spec: ObjectSpec): Option[VertexTrace => Color] =
    spec.colouring.map(colouring =>
      trace => Try(colouring.colourOf(valuesOf(trace), spec.size)) match
        case Success(colour) => colour
        case Failure(cause) =>
          Fail.configuration(failureMessage(spec, colouring, trace, cause), ColouringFailure.Key)
    )

  /** The failure of a user's colouring function, told from any other failure of a mesh build by
    * its `configKey`. */
  object ColouringFailure:
    private[scene] val Key = "colouring"

    def unapply(failure: Throwable): Option[String] = failure match
      case ConfigurationException(message, Some(Key)) => Some(message)
      case _ => None

  /** The most faces of a sponge that a validation probe builds: a level above this is probed at
    * the highest one below it, down to the plain cube of level 0. */
  private val ProbeMaxFaces = 100000L
  private val ProbeMaxLevel = 1

  /** A spec to build once to find out whether its colouring fails, the same for every spec that
    * a build of it cannot tell apart: a validation checks every sampled time of an animation
    * for every coloured object, and a sponge at the level it is drawn at can have millions of
    * faces. The sponge is probed at level 1 at most, and at a lower one while its faces would
    * pass `ProbeMaxFaces`; what the probe does not reach is caught when the mesh is built to
    * render. What an `ObjectCoordinates` colouring is given does not depend on the view, so its
    * probe has the default one. */
  def probeOf(spec: ObjectSpec): ObjectSpec =
    val probe = spec.copy(
      x = 0f, y = 0f, z = 0f, rotation = ObjectRotation(), color = None, ior = 1f,
      material = None, edgeRadius = None, edgeMaterial = None,
      level = spec.level.map(level => probeLevel(spec, level))
    )
    spec.colouring match
      case Some(_: ColouringSpec.ObjectCoordinates) => probe.copy(projection = None)
      case _ => probe

  private def probeLevel(spec: ObjectSpec, level: Float): Float =
    val wanted = math.min(level.floor.toInt, ProbeMaxLevel)
    if ObjectType.isNdSponge(spec.objectType) then
      val n = NCubeScene.dimensionOf(spec)
      val k = NdSpongeScene.maxCentreCoordinatesOf(spec)
      (wanted to 0 by -1).find(NdSponge.upperBoundFaces(n, _, k) <= ProbeMaxFaces).getOrElse(0).toFloat
    else wanted.toFloat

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
