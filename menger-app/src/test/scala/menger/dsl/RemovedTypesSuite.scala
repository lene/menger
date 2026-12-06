package menger.dsl

import menger.cli.ObjectSpecParser
import org.scalatest.flatspec.AnyFlatSpec
import org.scalatest.matchers.should.Matchers

/** A removed sponge says it was removed and what to use (lene/menger#202, AD-38), wherever a
  * type name is read: the command line parser and the compiler messages of a scene file. */
class RemovedTypesSuite extends AnyFlatSpec with Matchers:

  private val removedObjectTypes: Map[String, String] = Map(
    "sponge-surface" -> "sponge",
    "sponge-2" -> "sponge",
    "tesseract-sponge-surface" -> "tesseract-sponge",
    "tesseract-sponge-2" -> "tesseract-sponge",
    "n-sponge-surface" -> "n-sponge",
    "cube-sponge" -> "sponge"
  )

  private val renamedObjectTypes: Map[String, String] = Map(
    "sponge-volume" -> "sponge",
    "tesseract-sponge-volume" -> "tesseract-sponge",
    "n-sponge-volume" -> "n-sponge"
  )

  "A removed object type" should "be refused by the CLI parser with the type to use instead" in:
    removedObjectTypes.foreach { (removed, replacement) =>
      val result = ObjectSpecParser.parse(s"type=$removed:level=1")
      withClue(s"$removed: ") {
        result shouldBe a[Left[?, ?]]
        result.left.toOption.get should (
          include(s"$removed was removed in 0.10.0") and (include regex "AD-3[89]") and
            include(s"use $replacement")
        )
      }
    }

  "A renamed object type" should "be refused by the CLI parser with the name it has now" in:
    renamedObjectTypes.foreach { (old, current) =>
      val result = ObjectSpecParser.parse(s"type=$old:level=1")
      withClue(s"$old: ") {
        result shouldBe a[Left[?, ?]]
        result.left.toOption.get should include(s"$old was renamed to $current in 0.10.0 (AD-38)")
      }
    }

  "The table" should "leave no removed or renamed object type without a test here" in:
    val objectTypeNames = RemovedTypes.messages.keySet.filter(_.contains('-'))
    objectTypeNames shouldBe removedObjectTypes.keySet ++ renamedObjectTypes.keySet

  it should "refuse a name in any case" in:
    RemovedTypes.forObjectType("Sponge-Surface") should not be empty
    RemovedTypes.forObjectType("Sponge-Volume") should not be empty

  it should "not offer a removed or renamed name among the valid types" in:
    ObjectSpecParser.parse("type=pyramid") match
      case Left(error) =>
        val listed = error.split("[ ,.:']+").toSet
        (removedObjectTypes.keys ++ renamedObjectTypes.keys).foreach { name =>
          listed should not contain name
        }
      case Right(spec) => fail(s"parsed $spec")

  "A type that was never removed" should "have no removal message" in:
    Seq("sponge", "tesseract-sponge", "sponge-recursive-ias", "pyramid").foreach { name =>
      RemovedTypes.forObjectType(name) shouldBe None
    }

  "A compiler message that names a removed DSL value" should "get the value to use instead" in:
    RemovedTypes.mentionedIn("value SurfaceUnfolding is not a member of menger.dsl.SpongeType")
      .map(_.split(";").last.trim) shouldBe List("use SpongeType.Mesh")
    RemovedTypes.mentionedIn("value Mesh is not a member of Foo") shouldBe Nil
    RemovedTypes.mentionedIn("Not found: SurfaceSubdividing").mkString should
      include("leave out the spongeType argument")

  it should "say the spongeType parameter is gone for the value that stayed, not that surface was lost" in:
    for name <- List("VolumeRemoving", "TesseractSpongeType") do
      val message = RemovedTypes.mentionedIn(s"Not found: $name").mkString
      withClue(s"$name: "):
        message should (
          include(s"$name was removed in 0.10.0") and include("the spongeType parameter is gone") and
            include("leave out the spongeType argument")
        )
        message should not include "lacked"

  "A compiler message that names the removed CubeSponge" should "get the DSL values to use" in:
    val message = RemovedTypes.mentionedIn("value CubeSponge is not a member of menger.dsl.SpongeType")
      .mkString
    message should (include("CubeSponge was removed in 0.10.0") and include("SpongeType.Mesh") and
      include("SpongeType.RecursiveIAS"))

  "The n-sponge-surface message" should "say n-sponge is DSL-only, not a CLI type" in:
    val message = RemovedTypes.forObjectType("n-sponge-surface").get
    message should (include("use n-sponge") and include("only in the DSL") and
      include("HypercubeSponge") and include("not as a CLI type"))

  "A compiler message that names a renamed DSL value" should "get the name it has now" in:
    RemovedTypes.mentionedIn("value VolumeFilling is not a member of menger.dsl.SpongeType") shouldBe
      List("VolumeFilling was renamed to SpongeType.Mesh in 0.10.0 (AD-38)")
