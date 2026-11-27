package menger.spec

import menger.cli.ObjectSpecParser
import org.scalatest.flatspec.AnyFlatSpec
import org.scalatest.matchers.should.Matchers

/** A removed sponge says it was removed and what to use (lene/menger#202, AD-38), wherever a
  * type name is read: the command line parser and the compiler messages of a scene file. */
class RemovedTypesSuite extends AnyFlatSpec with Matchers:

  private val removedObjectTypes: Map[String, String] = Map(
    "sponge-surface" -> "sponge-volume",
    "sponge-2" -> "sponge-volume",
    "tesseract-sponge-surface" -> "tesseract-sponge-volume",
    "tesseract-sponge-2" -> "tesseract-sponge-volume",
    "n-sponge-surface" -> "n-sponge-volume"
  )

  "A removed object type" should "be refused by the CLI parser with the type to use instead" in:
    removedObjectTypes.foreach { (removed, replacement) =>
      val result = ObjectSpecParser.parse(s"type=$removed:level=1")
      withClue(s"$removed: ") {
        result shouldBe a[Left[?, ?]]
        result.left.toOption.get should (
          include(s"$removed was removed in 0.10.0") and include("AD-38") and
            include(s"use $replacement")
        )
      }
    }

  it should "leave no removed name in the table without a test here" in:
    val objectTypeNames = RemovedTypes.advice.keySet.filter(_.contains('-'))
    objectTypeNames shouldBe removedObjectTypes.keySet

  it should "be refused in any case" in:
    RemovedTypes.forObjectType("Sponge-Surface") should not be empty

  it should "not be offered among the valid types" in:
    ObjectSpecParser.parse("type=pyramid") match
      case Left(error) =>
        val listed = error.split("[ ,.:']+").toSet
        removedObjectTypes.keys.foreach(removed => listed should not contain removed)
      case Right(spec) => fail(s"parsed $spec")

  "A type that was never removed" should "have no removal message" in:
    Seq("sponge-volume", "cube-sponge", "pyramid").foreach { name =>
      RemovedTypes.forObjectType(name) shouldBe None
    }

  "A compiler message that names a removed DSL value" should "get the value to use instead" in:
    RemovedTypes.mentionedIn("value SurfaceUnfolding is not a member of menger.dsl.SpongeType")
      .map(_.split(";").last.trim) shouldBe List("use VolumeFilling")
    RemovedTypes.mentionedIn("value VolumeFilling is not a member of Foo") shouldBe Nil
    RemovedTypes.mentionedIn("Not found: SurfaceSubdividing").mkString should
      include("leave out the spongeType argument")
