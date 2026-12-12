package menger.assets

import java.nio.file.Files
import java.nio.file.LinkOption
import java.nio.file.Path
import java.nio.file.Paths

import scala.util.Try

/** Resolves a user-supplied asset path (texture, texture-set, video, env map) strictly inside
  * `--texture-dir`. An absolute path or a `..` escape is a security/config error, not a file
  * lookup to attempt — path-traversal exposure flagged in the Sprint 37 usability review (T1#1).
  */
object AssetPaths:

  final case class AssetPathException(message: String) extends RuntimeException(message)

  /** @return `Right(path)` inside `baseDir` (symlink-resolved if the file exists), or
    * `Left(reason)` naming the offending path and `--texture-dir`. A path the file system cannot
    * represent (a NUL character) is a `Left` too, not an exception: the validator reports it as
    * a finding the scene's author can repair (menger#142).
    */
  def resolve(baseDir: String, path: String): Either[String, Path] =
    Try((Paths.get(baseDir), Paths.get(path))).toEither.left
      .map(e => s"asset path '$path' is not a valid path: ${e.getMessage}")
      .flatMap((base, requested) => resolveWithin(baseDir, path, base, requested))

  private def resolveWithin(
    baseDir: String,
    path: String,
    configuredBase: Path,
    requested: Path
  ): Either[String, Path] =
    if requested.isAbsolute then
      Left(s"asset path must be relative to --texture-dir, got an absolute path: $path")
    else
      val base = configuredBase.toAbsolutePath.normalize
      val candidate = base.resolve(requested).normalize
      if !candidate.startsWith(base) then
        Left(s"asset path '$path' escapes --texture-dir ($baseDir)")
      else if hasDanglingSymlink(base, candidate) then
        Left(s"asset path '$path' goes through a dangling symlink in --texture-dir ($baseDir)")
      else if candidate.toFile.exists then
        val realBase = base.toRealPath()
        val realCandidate = candidate.toRealPath()
        if !realCandidate.startsWith(realBase) then
          Left(s"asset path '$path' resolves outside --texture-dir ($baseDir) via a symlink")
        else
          Right(realCandidate)
      else
        Right(candidate)

  /** A link on the way from `base` to `candidate` whose target does not exist: `File.exists`
    * follows it, so it passed for a file that is merely missing, though it may point anywhere. */
  private def hasDanglingSymlink(base: Path, candidate: Path): Boolean =
    val relative = base.relativize(candidate)
    (1 to relative.getNameCount).exists { depth =>
      val step = base.resolve(relative.subpath(0, depth))
      Files.exists(step, LinkOption.NOFOLLOW_LINKS) && !Files.exists(step)
    }

  /** Same as [[resolve]], throwing [[AssetPathException]] on the [[Left]] case — for call
    * sites that already wrap their body in `Try`/`try` and log the failure there.
    */
  @SuppressWarnings(Array("org.wartremover.warts.Throw"))
  def resolveOrThrow(baseDir: String, path: String): Path =
    resolve(baseDir, path).fold(msg => throw AssetPathException(msg), identity)
