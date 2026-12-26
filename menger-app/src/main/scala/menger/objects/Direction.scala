package menger.objects

import menger.common.InvalidDirectionException

enum Direction(val x: Byte, val y: Byte, val z: Byte):
  case X extends Direction(1, 0, 0)
  case Y extends Direction(0, 1, 0)
  case Z extends Direction(0, 0, 1)
  case negX extends Direction(-1, 0, 0)
  case negY extends Direction(0, -1, 0)
  case negZ extends Direction(0, 0, -1)

  lazy val sign: Byte  = (x + y + z).toByte

  def toFloatArray: Array[Float] = Array(x.toFloat, y.toFloat, z.toFloat)

object Direction:

  // Throw is intentional: invalid directions are programming errors (precondition violations),
  // not recoverable errors. All production calls use provably valid values.
  @SuppressWarnings(Array("org.wartremover.warts.Throw"))
  def apply(x: Byte, y: Byte, z: Byte): Direction =
    (x, y, z) match
      case (1, 0, 0) => Direction.X
      case (0, 1, 0) => Direction.Y
      case (0, 0, 1) => Direction.Z
      case (-1, 0, 0) => Direction.negX
      case (0, -1, 0) => Direction.negY
      case (0, 0, -1) => Direction.negZ
      case _ => throw InvalidDirectionException(x, y, z, "must be a unit vector along one axis")
