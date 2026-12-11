// A scene that writes a huge file into the container's writable area, /tmp (menger#78): a tmpfs
// of a fixed size, the only writable path. @FILL_MIB@ is how much it tries to write; it prints
// `PROBE disk-fill: blocked (IOException) after <n> MiB`, <n> at most the tmpfs size.
import menger.dsl._
object DiskFill:
  private val chunk = new Array[Byte](16 << 20)
  private var mib = 0
  private val outcome =
    try
      val out = java.nio.file.Files.newOutputStream(java.nio.file.Path.of("/tmp/fill"))
      while mib < @FILL_MIB@ do { out.write(chunk); out.flush(); mib += 16 }
      "NOT BOUNDED"
    catch case e: java.io.IOException => "blocked (" + e.getClass.getSimpleName + ")"
  System.err.println(s"PROBE disk-fill: $outcome after $mib MiB")
  val scene: Scene = Scene(
    camera = Camera(position = (0f, 0f, 3f), lookAt = (0f, 0f, 0f)),
    objects = List(Sphere()), lights = List(Directional((1f, -1f, -1f))))
