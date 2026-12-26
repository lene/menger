package menger.tools

import menger.dsl.Ambient
import menger.dsl.Caustics
import menger.dsl.DenoiseMode
import menger.dsl.RenderSettings
import menger.dsl.Scene
import menger.dsl.Sphere
import menger.dsl.TransparentShadows
import org.scalatest.flatspec.AnyFlatSpec
import org.scalatest.matchers.should.Matchers
import upickle.default.write

/** The JSON shape of a snapshot's `caustics` and `render` (validator result schema 3.0.0). They
  * were the DSL case classes' `toString`, so a new DSL field changed a string the agent compares
  * with a recording and no schema version noticed (menger#66, the agent's nightly contract run).
  * Named keys make a new field a visible addition. */
class SceneSnapshotShapeSuite extends AnyFlatSpec with Matchers:

  private val Time = 0f

  private def snapshotJson(scene: Scene): ujson.Obj =
    val snapshot = SceneSnapshot.of(Time, scene).getOrElse(fail("the scene did not convert"))
    ujson.read(write(snapshot)).obj

  private val busyScene = Scene(
    objects = List(Sphere()),
    caustics = Some(Caustics(
      photonsPerIteration = 500000, iterations = 20, initialRadius = Some(1.0f),
      radiusReduction = 0.8f, intensity = 2.5f)),
    render = Some(RenderSettings(
      transparentShadows = TransparentShadows.On, antialiasing = true, aaMaxDepth = 3,
      aaThreshold = 0.05f, maxRayDepth = Some(4), accumulation = 4, denoise = DenoiseMode.Final,
      ambient = Some(Ambient.Occlusion(samples = 8, radius = 2.5f))))
  )

  "A snapshot's caustics" should "be an object with a named key for each Caustics field" in:
    val caustics = snapshotJson(busyScene)("caustics").obj
    caustics.keySet shouldBe Caustics().productElementNames.toSet
    caustics("enabled").bool shouldBe true
    caustics("photonsPerIteration").num shouldBe 500000
    caustics("iterations").num shouldBe 20
    caustics("initialRadius").num shouldBe 1.0
    caustics("radiusReduction").num.toFloat shouldBe 0.8f
    caustics("intensity").num shouldBe 2.5

  it should "carry an automatic radius as null, and be null when the scene has no caustics" in:
    val auto = Scene(objects = List(Sphere()), caustics = Some(Caustics()))
    snapshotJson(auto)("caustics")("initialRadius") shouldBe ujson.Null
    snapshotJson(Scene(objects = List(Sphere())))("caustics") shouldBe ujson.Null

  "A snapshot's render settings" should "be an object with a named key for each field" in:
    val render = snapshotJson(busyScene)("render").obj
    render.keySet shouldBe RenderSettings().productElementNames.toSet
    render("transparentShadows").str shouldBe "On"
    render("antialiasing").bool shouldBe true
    render("aaMaxDepth").num shouldBe 3
    render("aaThreshold").num.toFloat shouldBe 0.05f
    render("maxRayDepth").num shouldBe 4
    render("accumulation").num shouldBe 4
    render("denoise").str shouldBe "Final"

  it should "describe the ambient as a kind with its parameters, null for the default" in:
    val ambient = snapshotJson(busyScene)("render")("ambient").obj
    ambient.keySet shouldBe Set("kind", "samples", "radius")
    ambient("kind").str shouldBe "occlusion"
    ambient("samples").num shouldBe 8
    ambient("radius").num shouldBe 2.5

  it should "leave an unlimited occlusion radius null, as JSON has no infinity" in:
    val unlimited = Scene(
      objects = List(Sphere()),
      render = Some(RenderSettings(ambient = Some(Ambient.Occlusion()))))
    val ambient = snapshotJson(unlimited)("render")("ambient").obj
    ambient("radius") shouldBe ujson.Null
    ambient("samples").num shouldBe Ambient.Occlusion.DefaultSamples

  it should "name a constant ambient without parameters" in:
    val constant = Scene(
      objects = List(Sphere()),
      render = Some(RenderSettings(ambient = Some(Ambient.Constant))))
    val render = snapshotJson(constant)("render").obj
    render("ambient")("kind").str shouldBe "constant"
    snapshotJson(Scene(objects = List(Sphere()), render = Some(RenderSettings())))("render")(
      "ambient") shouldBe ujson.Null
