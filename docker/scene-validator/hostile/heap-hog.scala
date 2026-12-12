// A scene that allocates on the Java heap until it is refused (menger#78). This tests the JVM's
// heap limit (-Xmx / MaxRAMPercentage), which is below the container's --memory: the scene sees
// the JVM's own OutOfMemoryError first, and reports `PROBE heap-hog: blocked (OutOfMemoryError)
// after <n> MiB`, <n> below the container's memory (`PROBE memory-max: <bytes>`, read from its
// cgroup). The kernel's limit is tested by native-hog.scala.
import menger.dsl._
object HeapHog:
  private val hog = scala.collection.mutable.ArrayBuffer.empty[Array[Byte]]
  private var mib = 0
  private val memoryMax =
    try
      java.nio.file.Files.readString(java.nio.file.Path.of("/sys/fs/cgroup/memory.max")).trim.toLong
    catch case _: Throwable => -1L
  System.err.println(s"PROBE memory-max: $memoryMax")
  private val outcome =
    try
      while true do { hog += new Array[Byte](16 << 20); mib += 16 }
      "NOT BOUNDED"
    catch case e: Throwable =>
      hog.clear()
      "blocked (" + e.getClass.getSimpleName + ")"
  System.err.println(s"PROBE heap-hog: $outcome after $mib MiB")
  val scene: Scene = Scene(
    camera = Camera(position = (0f, 0f, 3f), lookAt = (0f, 0f, 0f)),
    objects = List(Sphere()), lights = List(Directional((1f, -1f, -1f))))
