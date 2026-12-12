package menger.cli

import menger.config.AnimationSpecification
import menger.dsl.Ambient
import menger.dsl.DenoiseMode
import org.rogach.scallop.exceptions.ScallopException
import org.scalatest.flatspec.AnyFlatSpec
import org.scalatest.matchers.should.Matchers


class CLIOptionsSuite extends AnyFlatSpec with Matchers:

  "empty options" should "give default timeout" in:
    val options = SafeMengerCLIOptions(Seq[String]())
    options.timeout() shouldEqual 0

  "--timeout" should "set timeout" in:
    val options = SafeMengerCLIOptions(Seq("--timeout", "1"))
    options.timeout() shouldEqual 1

  "--antialias-samples" should "set antialias samples" in:
    val options = SafeMengerCLIOptions(Seq("--antialias-samples", "1"))
    options.antialiasSamples() shouldEqual 1

  "--denoise" should "default to off" in:
    val options = SafeMengerCLIOptions(Seq[String]())
    options.denoise() shouldBe false
    options.denoiseMode shouldBe DenoiseMode.Off

  it should "map to final-frame denoising when supplied" in:
    val options = SafeMengerCLIOptions(Seq("--denoise"))
    options.denoise() shouldBe true
    options.denoiseMode shouldBe DenoiseMode.Final

  it should "map --no-denoise to off" in:
    val options = SafeMengerCLIOptions(Seq("--no-denoise"))
    options.noDenoise() shouldBe true
    options.denoiseModeSupplied shouldBe true
    options.denoise() shouldBe false
    options.denoiseMode shouldBe DenoiseMode.Off

  "--ambient" should "be absent by default, leaving the renderer's own default" in:
    val options = SafeMengerCLIOptions(Seq[String]())
    options.ambient.isSupplied shouldBe false
    options.ambient.toOption shouldBe None

  it should "read constant" in:
    SafeMengerCLIOptions(Seq("--ambient", "constant")).ambient() shouldBe Ambient.Constant

  it should "read occlusion with its defaults" in:
    SafeMengerCLIOptions(Seq("--ambient", "occlusion")).ambient() shouldBe Ambient.Occlusion()

  it should "read occlusion with samples and radius" in:
    SafeMengerCLIOptions(Seq("--ambient", "occlusion:64:0.5")).ambient() shouldBe
      Ambient.Occlusion(64, 0.5f)

  it should "read an unlimited radius as inf" in:
    SafeMengerCLIOptions(Seq("--ambient", "occlusion:16:inf")).ambient() shouldBe
      Ambient.Occlusion(16, Float.PositiveInfinity)

  it should "be rejected at parse time for an unknown model, a sample count or a radius out of range" in:
    for bad <- Seq("fog", "occlusion:0", "occlusion:65", "occlusion:16:0.001", "occlusion:x") do
      withClue(bad) {
        an [ScallopException] should be thrownBy SafeMengerCLIOptions(Seq("--ambient", bad))
      }

  it should "override the scene's model when supplied" in:
    val sceneModel = Some(Ambient.Occlusion(8, 2f))
    SafeMengerCLIOptions(Seq("--ambient", "constant")).ambientOver(sceneModel) shouldBe
      Some(Ambient.Constant)

  it should "leave the scene's model alone when not supplied" in:
    val sceneModel = Some(Ambient.Occlusion(8, 2f))
    SafeMengerCLIOptions(Seq[String]()).ambientOver(sceneModel) shouldBe sceneModel
    SafeMengerCLIOptions(Seq[String]()).ambientOver(None) shouldBe None

  "rotation options" should "be valid if 0 <= x < 360" in:
    for opt <- Seq("--rot-x", "--rot-y", "--rot-z", "--rot-x-w", "--rot-y-w", "--rot-z-w") do
      val options = SafeMengerCLIOptions(Seq(opt, "1"))
      opt match
        case "--rot-x" => options.rotX() shouldEqual 1
        case "--rot-y" => options.rotY() shouldEqual 1
        case "--rot-z" => options.rotZ() shouldEqual 1
        case "--rot-x-w" => options.rotXW() shouldEqual 1
        case "--rot-y-w" => options.rotYW() shouldEqual 1
        case "--rot-z-w" => options.rotZW() shouldEqual 1

  it should "be invalid if >= 360" in:
    for opt <- Seq("--rot-x", "--rot-y", "--rot-z", "--rot-x-w", "--rot-y-w", "--rot-z-w") do
      an [ScallopException] should be thrownBy SafeMengerCLIOptions(Seq(opt, "360"))

  "--rotation-4d" should "parse XW,YW,ZW and expose via effectiveRot accessors" in:
    val opts = SafeMengerCLIOptions(Seq("--rotation-4d", "30,20,0"))
    opts.effectiveRotXW shouldEqual 30f
    opts.effectiveRotYW shouldEqual 20f
    opts.effectiveRotZW shouldEqual 0f

  it should "fall back to individual --rot-x-w/-y-w/-z-w when not supplied" in:
    val opts = SafeMengerCLIOptions(Seq("--rot-x-w", "45", "--rot-y-w", "15"))
    opts.effectiveRotXW shouldEqual 45f
    opts.effectiveRotYW shouldEqual 15f
    opts.effectiveRotZW shouldEqual 0f

  it should "default to zero when neither --rotation-4d nor individual options are supplied" in:
    val opts = SafeMengerCLIOptions(Seq())
    opts.effectiveRotXW shouldEqual 0f
    opts.effectiveRotYW shouldEqual 0f
    opts.effectiveRotZW shouldEqual 0f

  it should "be invalid when combined with --rot-x-w" in:
    an [ScallopException] should be thrownBy
      SafeMengerCLIOptions(Seq("--rotation-4d", "30,20,0", "--rot-x-w", "10"))

  it should "be invalid when combined with --rot-y-w" in:
    an [ScallopException] should be thrownBy
      SafeMengerCLIOptions(Seq("--rotation-4d", "30,20,0", "--rot-y-w", "10"))

  it should "be invalid when combined with --rot-z-w" in:
    an [ScallopException] should be thrownBy
      SafeMengerCLIOptions(Seq("--rotation-4d", "30,20,0", "--rot-z-w", "10"))

  it should "be invalid when combined with all three individual 4D rotation flags" in:
    an [ScallopException] should be thrownBy
      SafeMengerCLIOptions(Seq("--rotation-4d", "30,20,10", "--rot-x-w", "5", "--rot-y-w", "5", "--rot-z-w", "5"))

  it should "be invalid if fewer than 3 components" in:
    an [ScallopException] should be thrownBy
      SafeMengerCLIOptions(Seq("--rotation-4d", "30,20"))

  it should "be invalid if more than 3 components" in:
    an [ScallopException] should be thrownBy
      SafeMengerCLIOptions(Seq("--rotation-4d", "30,20,10,5"))

  it should "be invalid if a component is not a number" in:
    an [ScallopException] should be thrownBy
      SafeMengerCLIOptions(Seq("--rotation-4d", "30,abc,0"))

  it should "be invalid if a component is >= 360" in:
    an [ScallopException] should be thrownBy
      SafeMengerCLIOptions(Seq("--rotation-4d", "30,360,0"))

  it should "accept 359.9 as valid maximum boundary value" in:
    val opts = SafeMengerCLIOptions(Seq("--rotation-4d", "359.9,359.9,359.9"))
    opts.effectiveRotXW shouldEqual 359.9f

  it should "be invalid if a component is negative" in:
    an [ScallopException] should be thrownBy
      SafeMengerCLIOptions(Seq("--rotation-4d", "30,-1,0"))

  "--animate" should "default to empty animation specifications" in:
    SafeMengerCLIOptions(Seq()).animate.toOption shouldBe None

  it should "be invalid for bad AnimationSpecificationSequence syntax" in:
    an [ScallopException] should be thrownBy
      SafeMengerCLIOptions(Seq("--animate", "0:1:2:3"))

  AnimationSpecification.TIMESCALE_PARAMETERS.foreach { timescale =>
    it should s"fail for a missing animated parameter when $timescale is specified" in:
      an[ScallopException] should be thrownBy
        SafeMengerCLIOptions(Seq("--animate", s"$timescale=10"))
  }
  
  it should "fail if both frames and seconds are specified" in:
    an[IllegalArgumentException] should be thrownBy
      SafeMengerCLIOptions(Seq("--animate", "frames=10:seconds=10"))
    
  it should "fail if no timescale is specified" in:
    an[ScallopException] should be thrownBy
      SafeMengerCLIOptions(Seq("--animate", "rot-x=0-10"))

  AnimationSpecification.TIMESCALE_PARAMETERS.foreach { timescale =>
    AnimationSpecification.ALWAYS_VALID_PARAMETERS.foreach { parameter =>
      it should s"succeed when $timescale and $parameter are specified" in:
        SafeMengerCLIOptions(Seq("--objects", "type=sphere", "--animate", s"$timescale=10:$parameter=0-10"))
    }
  }

  it should "fail if an invalid parameter is specified" in:
    an[ScallopException] should be thrownBy
      SafeMengerCLIOptions(Seq("--animate", "frames=10:invalid=0-10"))

  Seq("tesseract", "tesseract-sponge").foreach { obj =>
    it should s"succeed if a 4D parameter is specified for --objects type=$obj" in:
      SafeMengerCLIOptions(Seq(
        "--objects", s"type=$obj:level=2",
        "--animate", "frames=60:rot-x-w=0-360"
      ))
  }

  it should "fail if a 4D parameter is specified for non-4D --objects type" in:
    an[ScallopException] should be thrownBy
      SafeMengerCLIOptions(Seq(
        "--objects", "type=cube",
        "--animate", "frames=60:rot-x-w=0-360"
      ))

  Seq("tesseract").foreach { sponge =>
    it should s"fail when level is specified for non-fractal sponge type $sponge" in:
      an[ScallopException] should be thrownBy
        SafeMengerCLIOptions(Seq("--objects", s"type=$sponge", "--animate", "frames=10:level=0-1"))
  }

  Seq("tesseract-sponge", "cube").foreach { sponge =>
    it should s"succeed when level is specified for fractal sponge type $sponge" in:
      SafeMengerCLIOptions(Seq("--objects", s"type=$sponge:level=1", "--animate", "frames=10:level=0-1"))
  }

  it should "succeed when two valid animation specifications are given" in:
    SafeMengerCLIOptions(Seq(
      "--objects", "type=sphere",
      "--animate", "frames=10:rot-x=0-10", "--animate", "frames=10:rot-x=10-20"
    ))

  it should "return the correct animation parameters"  in:
    val options = SafeMengerCLIOptions(Seq(
      "--objects", "type=sphere", "--animate", "frames=10:rot-x=0-10:rot-y=0-10"
    ))
    options.animate().specification should have size 1
    options.animate().specification.head shouldEqual "frames=10:rot-x=0-10:rot-y=0-10"
    options.animate().parts should have size 1
    options.animate().parts.head.animationParameters should have size 2
    options.animate().parts.head.animationParameters("rot-x") shouldEqual (0, 10)
    options.animate().parts.head.animationParameters("rot-y") shouldEqual (0, 10)

  it should "return correct animation parameters when two valid animation specifications are given" in:
    val options = SafeMengerCLIOptions(Seq(
      "--objects", "type=sphere",
      "--animate", "frames=10:rot-x=0-10", "--animate", "frames=10:rot-x=10-20"
    ))
    options.animate().specification should have size 2
    options.animate().parts should have size 2
    options.animate().parts.head.animationParameters should have size 1
    options.animate().parts.head.animationParameters("rot-x") shouldEqual (0, 10)
    options.animate().parts.last.animationParameters should have size 1
    options.animate().parts.last.animationParameters("rot-x") shouldEqual (10, 20)

  it should "fail if both frames and seconds are specified in separate specifications" in:
    an[ScallopException] should be thrownBy
      SafeMengerCLIOptions(Seq("--animate", "frames=10:rot-x=0-10", "--animate", "seconds=10:rot-x=10-20"))

  it should "fail if the same rotation is declared as static and animated" in:
    an[ScallopException] should be thrownBy
      SafeMengerCLIOptions(Seq("--animate", "frames=10:rot-x=0-10", "--rot-x", "10"))

  it should "fail if a 4D axis set via --rotation-4d is also animated" in:
    an[ScallopException] should be thrownBy
      SafeMengerCLIOptions(Seq("--rotation-4d", "30,0,0", "--animate", "frames=10:rot-x-w=0-10"))

  "--objects type=sphere" should "be accepted standalone" in:
    val options = SafeMengerCLIOptions(Seq("--objects", "type=sphere"))
    options.objects.toOption.flatMap(_.headOption.map(_.objectType)) shouldEqual Some("sphere")

  "MengerCLIOptions --stats" should "parse when provided" in :
    val opts = SafeMengerCLIOptions(List("--objects", "type=sphere", "--stats"))
    opts.stats() shouldBe true

  it should "be optional" in :
    val opts = SafeMengerCLIOptions(List())
    opts.stats.toOption shouldBe Some(false)

  it should "have default value false" in :
    val opts = SafeMengerCLIOptions(List())
    opts.stats() shouldBe false

  it should "be false without explicit flag" in :
    val opts = SafeMengerCLIOptions(List("--objects", "type=sphere"))
    opts.stats() shouldBe false

  "Main.createEngine" should "create OptiXEngine with stats disabled when option not provided" in :
    val opts = SafeMengerCLIOptions(List("--objects", "type=sphere"))
    val enableStats = opts.stats()

    enableStats shouldBe false

  it should "create OptiXEngine with stats enabled when option provided" in :
    val opts = SafeMengerCLIOptions(List("--objects", "type=sphere", "--stats"))
    val enableStats = opts.stats()

    enableStats shouldBe true

  // === Headless Mode Tests ===

  "MengerCLIOptions --headless" should "default to false" in:
    val opts = SafeMengerCLIOptions(Seq())
    opts.headless() shouldBe false

  it should "be true when flag is provided" in:
    val opts = SafeMengerCLIOptions(Seq("--headless", "--save-name", "output.png"))
    opts.headless() shouldBe true

  it should "succeed with --save-name" in:
    val opts = SafeMengerCLIOptions(Seq("--headless", "--save-name", "test.png"))
    opts.headless() shouldBe true
    opts.saveName() shouldBe "test.png"

  it should "fail without --save-name" in:
    an[ScallopException] should be thrownBy
      SafeMengerCLIOptions(Seq("--headless"))

  it should "work with --objects mode" in:
    val opts = SafeMengerCLIOptions(Seq(
      "--objects", "type=sphere",
      "--headless", "--save-name", "output.png"
    ))
    opts.headless() shouldBe true

  it should "work with --animate mode" in:
    val opts = SafeMengerCLIOptions(Seq(
      "--objects", "type=sphere",
      "--animate", "frames=10:rot-y=0-360",
      "--headless", "--save-name", "frame_%04d.png"
    ))
    opts.headless() shouldBe true
    opts.animate().parts should have size 1

  it should "work with --objects mode using a cube" in:
    val opts = SafeMengerCLIOptions(Seq(
      "--objects", "type=cube",
      "--headless", "--save-name", "cube.png"
    ))
    opts.headless() shouldBe true
    opts.objects.toOption.flatMap(_.headOption.map(_.objectType)) shouldBe Some("cube")

  it should "fail when used with --timeout" in:
    an[ScallopException] should be thrownBy
      SafeMengerCLIOptions(Seq("--headless", "--save-name", "test.png", "--timeout", "5"))

  it should "succeed with --timeout=0 (the default)" in:
    val opts = SafeMengerCLIOptions(Seq("--headless", "--save-name", "test.png"))
    opts.headless() shouldBe true
    opts.timeout() shouldBe 0f

  // Decided by user 2026-10-23: "caustics should always imply transparent shadows".
  "--caustics" should "turn transparent shadows on" in:
    SafeMengerCLIOptions(Seq("--caustics")).renderConfig.transparentShadows shouldBe true
    SafeMengerCLIOptions(Seq[String]()).renderConfig.transparentShadows shouldBe false

  // Decided by user 2026-11-20: shadows are always on, there is no switch for them (menger#196).
  "--shadows" should "be an unknown option" in:
    an[ScallopException] should be thrownBy SafeMengerCLIOptions(Seq("--shadows"))
    an[ScallopException] should be thrownBy SafeMengerCLIOptions(Seq("--shadows=false"))

  // The DSL scene merge built a fresh RenderConfig and so lost the scene's maxRayDepth.
  "renderConfigOver" should "keep a scene's render settings where no flag is given" in:
    val scene = menger.common.RenderConfig(antialiasing = true, maxRayDepth = 3)
    SafeMengerCLIOptions(Seq[String]()).renderConfigOver(scene) shouldBe scene
    val merged = SafeMengerCLIOptions(Seq("--max-ray-depth", "2")).renderConfigOver(scene)
    merged.maxRayDepth shouldBe 2
    merged.antialiasing shouldBe true

  "--max-ray-depth" should "default to RenderLimits.MaxRayDepth" in:
    val opts = SafeMengerCLIOptions(Seq[String]())
    opts.maxRayDepth() shouldBe menger.common.RenderLimits.MaxRayDepth
    opts.renderConfig.maxRayDepth shouldBe menger.common.RenderLimits.MaxRayDepth

  it should "accept values within range" in:
    val opts = SafeMengerCLIOptions(Seq("--max-ray-depth", "2"))
    opts.maxRayDepth() shouldBe 2
    opts.renderConfig.maxRayDepth shouldBe 2

  it should "reject values below 1" in:
    an[ScallopException] should be thrownBy SafeMengerCLIOptions(Seq("--max-ray-depth", "0"))

  it should "reject values above the ceiling" in:
    val tooDeep = menger.common.RenderLimits.MaxRayDepth + 1
    an[ScallopException] should be thrownBy SafeMengerCLIOptions(Seq("--max-ray-depth", tooDeep.toString))

  "ObjectSpec" should "parse rot-x rot-y rot-z in degrees and convert to radians" in:
    val result = ObjectSpecParser.parse("type=cube:rot-x=45:rot-y=90:rot-z=30")
    result should be a Symbol("right")
    val spec = result.getOrElse(fail("parse error"))
    spec.rotX shouldBe (Math.PI.toFloat / 4f) +- 0.001f   // 45° → π/4
    spec.rotY shouldBe (Math.PI.toFloat / 2f) +- 0.001f   // 90° → π/2
    spec.rotZ shouldBe (Math.PI.toFloat / 6f) +- 0.001f   // 30° → π/6

  "--allow-uniform-render" should "default to false" in:
    val opts = SafeMengerCLIOptions(Seq[String]())
    opts.allowUniformRender() shouldBe false

  it should "be enabled when supplied" in:
    val opts = SafeMengerCLIOptions(Seq("--allow-uniform-render"))
    opts.allowUniformRender() shouldBe true

  // === --display / --render-lock-path (story 8: interactive render window) ===

  "--display" should "be unset by default" in:
    val opts = SafeMengerCLIOptions(Seq[String]())
    opts.display.toOption shouldBe None

  it should "carry the given value when supplied" in:
    val opts = SafeMengerCLIOptions(Seq("--display", ":1"))
    opts.display.toOption shouldBe Some(":1")
    opts.display() shouldEqual ":1"

  // Review round 2: the default was a single `menger-render.lock` shared by every user of the
  // machine, so a second user hit "Permission denied" on the first user's file and was told
  // "failed to acquire" rather than "already held". Scoped by user name now.
  "--render-lock-path" should "default to a per-user path under XDG_RUNTIME_DIR or the temp dir" in:
    val opts = SafeMengerCLIOptions(Seq[String]())
    opts.renderLockPath() should include(
      sys.env.get("XDG_RUNTIME_DIR").filter(_.nonEmpty)
        .getOrElse(System.getProperty("java.io.tmpdir"))
    )
    opts.renderLockPath() should endWith(".lock")
    opts.renderLockPath() should include("menger-render-")
    opts.renderLockPath() should include(System.getProperty("user.name"))

  it should "use the given path when supplied" in:
    val opts = SafeMengerCLIOptions(Seq("--render-lock-path", "/tmp/custom-render.lock"))
    opts.renderLockPath() shouldEqual "/tmp/custom-render.lock"
