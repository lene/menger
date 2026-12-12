package menger.cli

import org.rogach.scallop.exceptions.ScallopException
import org.scalatest.flatspec.AnyFlatSpec
import org.scalatest.matchers.should.Matchers

class CausticsCLIOptionsSuite extends AnyFlatSpec with Matchers:

  "--caustics" should "default to false when not provided" in:
    val opts = SafeMengerCLIOptions(Seq("--objects", "type=sphere"))
    opts.caustics() shouldBe false

  it should "be enabled when flag is provided" in:
    val opts = SafeMengerCLIOptions(Seq("--objects", "type=sphere", "--caustics"))
    opts.caustics() shouldBe true

  "--caustics-photons" should "default to 100000" in:
    val opts = SafeMengerCLIOptions(Seq("--objects", "type=sphere", "--caustics"))
    opts.causticsPhotons() shouldBe 100000

  it should "accept custom photon count" in:
    val opts = SafeMengerCLIOptions(Seq("--objects", "type=sphere", "--caustics", "--caustics-photons", "50000"))
    opts.causticsPhotons() shouldBe 50000

  it should "accept maximum photon count (10 million)" in:
    val opts = SafeMengerCLIOptions(Seq("--objects", "type=sphere", "--caustics", "--caustics-photons", "10000000"))
    opts.causticsPhotons() shouldBe 10000000

  it should "reject photon count exceeding 10 million" in:
    an[ScallopException] should be thrownBy
      SafeMengerCLIOptions(Seq("--objects", "type=sphere", "--caustics", "--caustics-photons", "10000001"))

  it should "reject zero photon count" in:
    an[ScallopException] should be thrownBy
      SafeMengerCLIOptions(Seq("--objects", "type=sphere", "--caustics", "--caustics-photons", "0"))

  it should "reject negative photon count" in:
    an[ScallopException] should be thrownBy
      SafeMengerCLIOptions(Seq("--objects", "type=sphere", "--caustics", "--caustics-photons", "-1"))

  it should "require --caustics flag" in:
    an[ScallopException] should be thrownBy
      SafeMengerCLIOptions(Seq("--objects", "type=sphere", "--caustics-photons", "50000"))

  "--caustics-iterations" should "default to 10" in:
    val opts = SafeMengerCLIOptions(Seq("--objects", "type=sphere", "--caustics"))
    opts.causticsIterations() shouldBe 10

  it should "accept custom iteration count" in:
    val opts = SafeMengerCLIOptions(Seq("--objects", "type=sphere", "--caustics", "--caustics-iterations", "50"))
    opts.causticsIterations() shouldBe 50

  it should "accept maximum iteration count (1000)" in:
    val opts = SafeMengerCLIOptions(Seq("--objects", "type=sphere", "--caustics", "--caustics-iterations", "1000"))
    opts.causticsIterations() shouldBe 1000

  it should "reject iteration count exceeding 1000" in:
    an[ScallopException] should be thrownBy
      SafeMengerCLIOptions(Seq("--objects", "type=sphere", "--caustics", "--caustics-iterations", "1001"))

  it should "reject zero iterations" in:
    an[ScallopException] should be thrownBy
      SafeMengerCLIOptions(Seq("--objects", "type=sphere", "--caustics", "--caustics-iterations", "0"))

  it should "require --caustics flag" in:
    an[ScallopException] should be thrownBy
      SafeMengerCLIOptions(Seq("--objects", "type=sphere", "--caustics-iterations", "20"))

  "--caustics-radius" should "be unset (auto-derived) when not provided" in:
    val opts = SafeMengerCLIOptions(Seq("--objects", "type=sphere", "--caustics"))
    opts.causticsRadius.toOption shouldBe None
    opts.causticsConfig.initialRadius shouldBe menger.common.CausticsConfig.AutoRadius

  it should "accept custom radius" in:
    val opts = SafeMengerCLIOptions(Seq("--objects", "type=sphere", "--caustics", "--caustics-radius", "0.5"))
    opts.causticsRadius() shouldBe 0.5f

  it should "accept maximum radius (10.0)" in:
    val opts = SafeMengerCLIOptions(Seq("--objects", "type=sphere", "--caustics", "--caustics-radius", "10.0"))
    opts.causticsRadius() shouldBe 10.0f

  it should "reject radius exceeding 10.0" in:
    an[ScallopException] should be thrownBy
      SafeMengerCLIOptions(Seq("--objects", "type=sphere", "--caustics", "--caustics-radius", "10.1"))

  it should "reject zero radius" in:
    an[ScallopException] should be thrownBy
      SafeMengerCLIOptions(Seq("--objects", "type=sphere", "--caustics", "--caustics-radius", "0.0"))

  it should "reject negative radius" in:
    an[ScallopException] should be thrownBy
      SafeMengerCLIOptions(Seq("--objects", "type=sphere", "--caustics", "--caustics-radius", "-0.5"))

  it should "require --caustics flag" in:
    an[ScallopException] should be thrownBy
      SafeMengerCLIOptions(Seq("--objects", "type=sphere", "--caustics-radius", "0.2"))

  "--caustics-alpha" should "default to 0.7" in:
    val opts = SafeMengerCLIOptions(Seq("--objects", "type=sphere", "--caustics"))
    opts.causticsAlpha() shouldBe 0.7f

  it should "accept custom alpha value" in:
    val opts = SafeMengerCLIOptions(Seq("--objects", "type=sphere", "--caustics", "--caustics-alpha", "0.5"))
    opts.causticsAlpha() shouldBe 0.5f

  it should "reject alpha >= 1.0" in:
    an[ScallopException] should be thrownBy
      SafeMengerCLIOptions(Seq("--objects", "type=sphere", "--caustics", "--caustics-alpha", "1.0"))

  it should "reject alpha <= 0.0" in:
    an[ScallopException] should be thrownBy
      SafeMengerCLIOptions(Seq("--objects", "type=sphere", "--caustics", "--caustics-alpha", "0.0"))

  it should "reject negative alpha" in:
    an[ScallopException] should be thrownBy
      SafeMengerCLIOptions(Seq("--objects", "type=sphere", "--caustics", "--caustics-alpha", "-0.5"))

  it should "require --caustics flag" in:
    an[ScallopException] should be thrownBy
      SafeMengerCLIOptions(Seq("--objects", "type=sphere", "--caustics-alpha", "0.8"))

  "--caustics-intensity" should "default to 1.0" in:
    val opts = SafeMengerCLIOptions(Seq("--objects", "type=sphere", "--caustics"))
    opts.causticsIntensity() shouldBe 1.0f

  it should "accept a custom intensity" in:
    val opts = SafeMengerCLIOptions(
      Seq("--objects", "type=sphere", "--caustics", "--caustics-intensity", "5"))
    opts.causticsIntensity() shouldBe 5.0f

  it should "accept the maximum intensity (100)" in:
    val opts = SafeMengerCLIOptions(
      Seq("--objects", "type=sphere", "--caustics", "--caustics-intensity", "100"))
    opts.causticsIntensity() shouldBe 100.0f

  it should "reject an intensity outside (0, 100], naming the range and the value" in:
    Seq("100.1" -> "100.1", "0" -> "0.0", "-1" -> "-1.0", "NaN" -> "NaN",
      "Infinity" -> "Infinity").foreach: (argument, shown) =>
      val e = the[ScallopException] thrownBy SafeMengerCLIOptions(
        Seq("--objects", "type=sphere", "--caustics", "--caustics-intensity", argument))
      e.getMessage should include (s"--caustics-intensity must be in (0, 100], got $shown")

  it should "require --caustics flag" in:
    an[ScallopException] should be thrownBy
      SafeMengerCLIOptions(Seq("--objects", "type=sphere", "--caustics-intensity", "5"))

  "all caustics options" should "work together" in:
    val opts = SafeMengerCLIOptions(Seq(
      "--objects", "type=sphere", "--caustics",
      "--caustics-photons", "200000",
      "--caustics-iterations", "25",
      "--caustics-radius", "0.2",
      "--caustics-alpha", "0.6",
      "--caustics-intensity", "4"
    ))
    opts.caustics() shouldBe true
    opts.causticsPhotons() shouldBe 200000
    opts.causticsIterations() shouldBe 25
    opts.causticsRadius() shouldBe 0.2f
    opts.causticsAlpha() shouldBe 0.6f
    opts.causticsIntensity() shouldBe 4.0f
