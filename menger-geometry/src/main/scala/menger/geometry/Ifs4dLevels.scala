package menger.geometry

/** The recursion-depth ceiling of the GPU-traversed 4D IFS shapes. The shaders size their
  * depth-first stacks for exactly this level (`IFS4D_MAX_LEVEL` in MengerGeometryData.h, kept
  * equal by Ifs4dTraversalStackSuite); a deeper instance would overrun a stack, so it is
  * refused here instead of rendering with a silently dropped subtree.
  */
object Ifs4dLevels:

  val Max = 14

  def requireWithinCeiling(level: Int): Unit =
    require(level >= 0 && level <= Max, s"a 4D IFS level must be in [0, $Max], got $level")
