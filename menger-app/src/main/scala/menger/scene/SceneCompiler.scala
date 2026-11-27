package menger.scene

import java.io.File
import java.net.URLClassLoader
import java.nio.file.Files

import com.typesafe.scalalogging.LazyLogging
import dotty.tools.dotc.Driver
import dotty.tools.dotc.reporting.Diagnostic.Error
import menger.spec.RemovedTypes

object SceneCompiler extends LazyLogging:

  /** Compile a .scala file and return a ClassLoader over the output directory.
   *
   *  Compiles against `RestrictedClasspath.build()` -- the DSL-surface-scoped classpath
   *  (SA-AD-4 rule 2) -- rather than the full unrestricted classpath every jar on the current
   *  JVM would otherwise expose to a compiled scene file. See `RestrictedClasspath` for what
   *  is included/excluded and why.
   */
  def compile(sourceFile: File): Either[LoadError, ClassLoader] =
    val outputDir = Files.createTempDirectory("menger-scene-").toFile
    val cp        = RestrictedClasspath.build()
    logger.debug(s"Compiling ${sourceFile.getAbsolutePath} → ${outputDir.getAbsolutePath}")

    val args = Array(
      "-classpath", cp,
      "-d",         outputDir.getAbsolutePath,
      sourceFile.getAbsolutePath
    )

    val reporter = new Driver().process(args)

    if reporter.hasErrors then
      Left(LoadError.CompileFailed(sourceFile.getName, diagnosticsOf(reporter.allErrors)))
    else
      Right(URLClassLoader(
        Array(outputDir.toURI.toURL),
        SceneClassLoader(Thread.currentThread.getContextClassLoader)
      ))

  /** The Dotty reporter's own buffered diagnostics (`Reporter.allErrors` -- populated by the
    * base `Reporter` class regardless of which concrete reporter ran the compile, so this needs
    * no custom `StoreReporter`/`Context` plumbing). They have to travel in the `Left`: the
    * reporter's console output is on the compiler JVM's stderr, which a sandboxed subprocess
    * caller (`SceneValidator`, SA-AD-18) never sees. `Diagnostic.message` needs no `Context`
    * argument (already ANSI-stripped by its own `override def message`). */
  private def diagnosticsOf(errors: List[Error]): List[LoadError.Diagnostic] =
    errors.map { err =>
      val removed = RemovedTypes.mentionedIn(err.message)
      val message = (err.message :: removed).mkString("; ")
      LoadError.Diagnostic(Option.when(err.pos.exists)(err.pos.line + 1), message)
    }

/** The parent of a compiled scene's class loader: it resolves the JDK, the Scala library and
  * the scene view of menger-app ([[RestrictedClasspath.isSceneClass]]), and nothing else, so a
  * scene cannot load `menger.tools`, `menger.engines` or this package by name at run time
  * either (review 2026-10-14, menger#99). Not a security boundary on its own: `java.lang` stays
  * reachable, and any DSL class's `getClassLoader` is the application loader. The container is
  * the boundary; this keeps the compile-time and run-time views the same. */
final class SceneClassLoader(application: ClassLoader) extends ClassLoader(application):
  @SuppressWarnings(Array("org.wartremover.warts.Throw")) // ClassLoader's contract
  override protected def loadClass(name: String, resolve: Boolean): Class[?] =
    if SceneClassLoader.isVisible(name) then super.loadClass(name, resolve)
    else throw ClassNotFoundException(s"$name is outside the scene vocabulary")

object SceneClassLoader:
  private val PlatformPrefixes = List("java.", "javax.", "jdk.", "sun.", "scala.")

  def isVisible(className: String): Boolean =
    PlatformPrefixes.exists(className.startsWith) || RestrictedClasspath.isSceneClass(className)
