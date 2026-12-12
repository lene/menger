package menger.dsl

import menger.config.CausticsSettings
import org.scalatest.flatspec.AnyFlatSpec
import org.scalatest.matchers.should.Matchers

class RenderSettingsSuite extends AnyFlatSpec with Matchers:

  "RenderSettings" should "have correct defaults" in:
    val rs = RenderSettings()
    rs.transparentShadows shouldBe TransparentShadows.Auto
    rs.antialiasing shouldBe false
    rs.aaMaxDepth shouldBe 2
    rs.aaThreshold shouldBe 0.1f
    rs.maxRayDepth shouldBe None
    rs.denoise shouldBe DenoiseMode.Off
    rs.ambient shouldBe None

  it should "be constructible with all fields" in:
    val rs = RenderSettings(
      transparentShadows = true,
      antialiasing = true,
      aaMaxDepth = 3,
      aaThreshold = 0.05f,
      denoise = DenoiseMode.Final
    )
    rs.transparentShadows shouldBe TransparentShadows.On
    rs.antialiasing shouldBe true
    rs.aaMaxDepth shouldBe 3
    rs.aaThreshold shouldBe 0.05f
    rs.denoise shouldBe DenoiseMode.Final

  // Decided by user 2026-11-20: shadows are always on, there is no setting for them (menger#196).
  it should "have no shadows setting" in:
    RenderSettings().productElementNames.toList should not contain "shadows"
    assertDoesNotCompile("RenderSettings(shadows = true)")
    assertDoesNotCompile("RenderSettings(shadows = false)")

  it should "validate aaMaxDepth range" in:
    an[IllegalArgumentException] should be thrownBy RenderSettings(aaMaxDepth = 0)
    an[IllegalArgumentException] should be thrownBy RenderSettings(aaMaxDepth = 5)

  it should "validate aaThreshold range" in:
    an[IllegalArgumentException] should be thrownBy RenderSettings(aaThreshold = -0.1f)
    an[IllegalArgumentException] should be thrownBy RenderSettings(aaThreshold = 1.1f)

  it should "reject maxRayDepth out of range" in:
    an[IllegalArgumentException] should be thrownBy RenderSettings(maxRayDepth = Some(0))
    an[IllegalArgumentException] should be thrownBy RenderSettings(maxRayDepth = Some(100))

  it should "carry the ambient model it is given" in:
    RenderSettings(ambient = Some(Ambient.Constant)).ambient shouldBe Some(Ambient.Constant)
    RenderSettings(ambient = Some(Ambient.Occlusion(32, 0.5f))).ambient shouldBe
      Some(Ambient.Occlusion(32, 0.5f))

  it should "reject an ambient model whose values are out of range when it is built" in:
    an[IllegalArgumentException] should be thrownBy
      RenderSettings(ambient = Some(Ambient.Occlusion(samples = 65)))
    an[IllegalArgumentException] should be thrownBy
      RenderSettings(ambient = Some(Ambient.Occlusion(radius = 0f)))

  "RenderSettings.toRenderConfig" should "map all fields to RenderConfig" in:
    val rs = RenderSettings(
      transparentShadows = true,
      antialiasing = true,
      aaMaxDepth = 3,
      aaThreshold = 0.05f
    )
    val config = rs.toRenderConfig
    config.transparentShadows shouldBe true
    config.antialiasing shouldBe true
    config.aaMaxDepth shouldBe 3
    config.aaThreshold shouldBe 0.05f

  it should "pass maxRayDepth through to RenderConfig" in:
    val config = RenderSettings(maxRayDepth = Some(3)).toRenderConfig
    config.maxRayDepth shouldBe 3

  it should "use RenderConfig default for maxRayDepth when None" in:
    val config = RenderSettings().toRenderConfig
    config.maxRayDepth shouldBe menger.common.RenderConfig.Default.maxRayDepth

  it should "map defaults correctly" in:
    val config = RenderSettings().toRenderConfig
    config.transparentShadows shouldBe false
    config.antialiasing shouldBe false
    config.aaMaxDepth shouldBe 2
    config.aaThreshold shouldBe 0.1f

  // Usability review 2026-10, session 5 (F111, menger#128): coloured glass, grey shadow.
  "TransparentShadows.Auto" should "turn coloured shadows on for a coloured transparent object" in:
    RenderSettings().toRenderConfigFor(colouredTransparent = true).transparentShadows shouldBe true
    RenderSettings().toRenderConfigFor(colouredTransparent = false).transparentShadows shouldBe false
    RenderSettings(transparentShadows = false)
      .toRenderConfigFor(colouredTransparent = true).transparentShadows shouldBe false

  "SceneConverter.isColouredTransparent" should "take tinted or patterned glass, not clear glass" in:
    import menger.engines.SceneConverter.isColouredTransparent
    def glass(colour: Option[Color], procedural: Int = 0) =
      Sphere(material = Some(Material.Glass), color = colour, proceduralType = procedural)
        .toObjectSpec
    isColouredTransparent(glass(None)) shouldBe false
    isColouredTransparent(glass(Some(Color(1f, 0.1f, 0.1f, 0.02f)))) shouldBe true
    isColouredTransparent(glass(None, procedural = 11)) shouldBe true
    isColouredTransparent(Sphere(color = Some(Color(1f, 0f, 0f))).toObjectSpec) shouldBe false

  // Decided by user 2026-10-23: "caustics should always imply transparent shadows".
  "SceneConverter" should "turn transparent shadows on whenever caustics are" in:
    import menger.engines.SceneConverter
    val caustics = CausticsSettings(menger.common.CausticsConfig(enabled = true))
    val scene = Scene(objects = List(Sphere()))
    SceneConverter.convert(scene, caustics).render.map(_.transparentShadows) shouldBe Some(true)
    val off = scene.copy(render = Some(RenderSettings(transparentShadows = false)))
    SceneConverter.convert(off, caustics).render.map(_.transparentShadows) shouldBe Some(true)
    val noCaustics = CausticsSettings(menger.common.CausticsConfig())
    SceneConverter.convert(off, noCaustics).render.map(_.transparentShadows) shouldBe Some(false)

  // Decided by user 2026-10-23: "yes" to Auto for a scene without render settings (menger#128).
  it should "turn transparent shadows on for coloured glass in a scene without render settings" in:
    import menger.engines.SceneConverter
    val noCaustics = CausticsSettings(menger.common.CausticsConfig())
    def shadowsOf(sphere: Sphere) =
      SceneConverter.convert(Scene(objects = List(sphere)), noCaustics).render
        .map(_.transparentShadows)
    shadowsOf(Sphere(material = Some(Material.Glass), color = Some(Color(1f, 0.1f, 0.1f, 0.02f))))
      .shouldBe(Some(true))
    // Clear glass leaves the scene without render settings, so the command line's stay in force.
    shadowsOf(Sphere(material = Some(Material.Glass))) shouldBe None

  "RenderSettings.Default" should "match no-arg constructor" in:
    RenderSettings.Default shouldBe RenderSettings()

  "RenderSettings.HighQuality" should "have elevated settings" in:
    val hq = RenderSettings.HighQuality
    hq.antialiasing shouldBe true
    hq.aaMaxDepth shouldBe 3
    hq.aaThreshold shouldBe 0.05f
    hq.denoise shouldBe DenoiseMode.Off
