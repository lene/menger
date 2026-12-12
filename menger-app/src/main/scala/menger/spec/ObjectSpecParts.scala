package menger.spec

import menger.common.Color

case class ObjectRotation(x: Radians = Radians.Zero, y: Radians = Radians.Zero, z: Radians = Radians.Zero)

case class ConeGeometry(
  apex: Option[(Float, Float, Float)] = None,
  base: Option[(Float, Float, Float)] = None,
  radius: Option[Float] = None
)

case class CylinderGeometry(
  p0: Option[(Float, Float, Float)] = None,
  p1: Option[(Float, Float, Float)] = None,
  radius: Option[Float] = None
)

case class PlaneGeometry(
  normal: Option[(Float, Float, Float)] = None,
  distance: Option[Float] = None,
  color2: Option[Color] = None,
  checkerSize: Float = 1.0f
)

case class ProceduralSpec(proceduralType: Int = 0, scale: Float = 1.0f)

case class CurveData(points: Vector[Float], widths: Vector[Float])

case class TextureMaps(normalMap: Option[String] = None, roughnessMap: Option[String] = None)

/** An L-system's own grammar and turtle, where it is not one of the named presets (menger#214):
  * what the DSL's `LSystem` carries into its spec. */
case class LSystemCustom(
  axiom: String,
  rules: Map[Char, String],
  segmentLength: Float,
  initialWidth: Float,
  widthDecay: Float
)
