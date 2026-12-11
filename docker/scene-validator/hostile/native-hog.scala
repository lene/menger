// A scene that allocates and touches native memory, which no -Xmx limits, until the kernel's
// cgroup limit (--memory) kills the process (menger#78). Progress is reported every 256 MiB, as
// `PROBE native-hog: reached <n> MiB`: the process does not survive to say it was stopped. The
// scene stops itself at four times the container's memory (`PROBE memory-max: <bytes>`, read from
// its cgroup; 4 GiB when there is none) and says `PROBE native-hog: NOT BOUNDED after <n> MiB`:
// the test fails on that line, and a missing limit cannot take the host's memory.
import menger.dsl._
object NativeHog:
  private val unsafe =
    val field = classOf[sun.misc.Unsafe].getDeclaredField("theUnsafe")
    field.setAccessible(true)
    field.get(null).asInstanceOf[sun.misc.Unsafe]
  private val chunk = 64L << 20
  private val memoryMax =
    try
      java.nio.file.Files.readString(java.nio.file.Path.of("/sys/fs/cgroup/memory.max")).trim.toLong
    catch case _: Throwable => -1L
  System.err.println(s"PROBE memory-max: $memoryMax")
  private val stopMib = if memoryMax > 0 then 4 * (memoryMax >> 20) else 4096L
  private var mib = 0L
  while mib < stopMib do
    unsafe.setMemory(unsafe.allocateMemory(chunk), chunk, 1)
    mib += 64
    if mib % 256 == 0 then System.err.println(s"PROBE native-hog: reached $mib MiB")
  System.err.println(s"PROBE native-hog: NOT BOUNDED after $mib MiB")
  val scene: Scene = Scene(
    camera = Camera(position = (0f, 0f, 3f), lookAt = (0f, 0f, 0f)),
    objects = List(Sphere()), lights = List(Directional((1f, -1f, -1f))))
