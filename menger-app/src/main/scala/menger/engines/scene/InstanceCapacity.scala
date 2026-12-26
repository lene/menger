package menger.engines.scene

import io.github.lene.optix.OptiXRenderer
import menger.failure.Fail

/** The only place a builder or an engine grows the renderer's instance table: `reinitialize`
  * disposes the native handle first and answers whether it could create a new one, so a `false`
  * leaves a dead renderer that every later call fails on, far from the cause (menger#138). */
object InstanceCapacity:

  /** Recreates `renderer` with room for `capacity` instances; a failure is the environment's
    * (almost always GPU memory), said as such. Everything the renderer held is gone afterwards:
    * callers set their state again (`ReinitRestore`). */
  def grow(renderer: OptiXRenderer, capacity: Int): Unit =
    if !renderer.reinitialize(capacity) then
      Fail.environment(
        s"the renderer could not be recreated with room for $capacity instances",
        "free GPU memory, or lower the edge count of the scene"
      )
