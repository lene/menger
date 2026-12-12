package menger.objects

import menger.common.Vector

trait Geometry(center: Vector[3] = Vector.Zero[3], scale: Float = 1f):
  override def toString: String = getClass.getSimpleName

