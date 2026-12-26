// A scene that saves a file into the render window's export directory and then stays open
// (menger#78): what the launcher must still copy to the host when it is told to end (TERM, HUP).
// It prints `PROBE saved: written` once the file is there.
import menger.dsl._
object ExportSave:
  java.nio.file.Files.writeString(
    java.nio.file.Path.of("@EXPORT_DIR@").resolve("saved-before-signal.txt"), "saved before")
  System.err.println("PROBE saved: written")
  val scene: Scene = Scene(
    camera = Camera(position = (0f, 0f, 3f), lookAt = (0f, 0f, 0f)),
    objects = List(Sphere()), lights = List(Directional((1f, -1f, -1f))))
