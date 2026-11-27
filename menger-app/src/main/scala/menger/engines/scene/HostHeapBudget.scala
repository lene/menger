package menger.engines.scene

/** How many mesh triangles the JVM heap takes while a scene is built (menger#179). The fixed
  * 16M budget that the free GPU memory replaced bounded this too: a scene that fits the GPU can
  * still run the host out of memory, which is a crash, not a refusal. The budget the engine
  * uses is the smaller of this and [[VramBudget]]'s.
  *
  * Measured 2026-11-27 as the smallest `-Xmx` that builds the mesh (bisected, 16 MiB steps; the
  * mesh builders in a JVM without the renderer, which is where the heap goes before the upload,
  * the arrays being copied to native memory by JNI; the nD sponges through
  * `NdSpongeScene.triangleMesh`, the face keys, the mesh and its projection):
  *  - `sponge-volume` level 5 (13,062,144 triangles): 960 MiB, 77 B per triangle.
  *  - `n-sponge-volume` 6D level 2 (9,093,120 triangles): 1,136 MiB, 131 B per triangle.
  *  - `n-sponge-volume` 4D level 3 (1,671,168 triangles): 256 MiB, 161 B per triangle, 151 B
  *    without the JVM's own 15 MiB; the most, as the small mesh carries the fixed part.
  *  - the 512 B per triangle this budget had until lene/menger#202 were measured on the
  *    surface-subdivision sponge (2026-11-16: 510 B at `sponge-surface` level 4), which kept its
  *    subdivision's intermediate faces and is gone. The old fixed budget came to the same: 16M
  *    triangles in the packaged launcher's 8 GiB heap is 512 B per triangle.
  */
object HostHeapBudget:

  /** The heap one triangle takes at the peak of building its mesh: the 161 B of the 4D level-3
    * sponge, the most measured, rounded to a power of two. The 3D sponge takes a third of that
    * (77 B), so a scene of those is judged about three times too dear, which only matters on a
    * heap too small for it: raise `-Xmx`, the refusal says so. */
  val BytesPerTriangle = 256L

  /** Kept free for what the scene does not own: the JVM's own classes (15 MiB measured), libGDX,
    * the DSL scene and the builders' working data. */
  val ReserveBytes = 256L * 1024 * 1024

  /** The most triangles a scene can have with `maxHeapBytes` of heap (`Runtime.maxMemory`);
    * zero when not even the reserve fits. */
  def triangleBudget(maxHeapBytes: Long): Long =
    math.max(0L, (maxHeapBytes - ReserveBytes) / BytesPerTriangle)
