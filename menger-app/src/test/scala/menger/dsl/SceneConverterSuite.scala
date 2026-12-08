package menger.dsl

import scala.language.implicitConversions

import org.scalatest.flatspec.AnyFlatSpec
import org.scalatest.matchers.should.Matchers
import menger.config.CausticsSettings
import menger.engines.SceneConverter

class SceneConverterSuite extends AnyFlatSpec with Matchers:

  private val fallbackCaustics = CausticsSettings(Caustics.Disabled.toCausticsConfig)

  "SceneConverter.convert" should "convert a basic sphere scene" in:
    val scene = Scene(Camera.Default, Sphere(Material.Glass))
    val result = SceneConverter.convert(scene, fallbackCaustics)
    result.lights shouldBe empty
    result.background shouldBe None
    result.planes shouldBe empty
    result.caustics shouldBe fallbackCaustics

  it should "include caustics from the scene if set" in:
    val scene = Scene(Camera.Default, List(Sphere(Material.Glass)), List.empty, Caustics.Default)
    val result = SceneConverter.convert(scene, fallbackCaustics)
    result.caustics should not be fallbackCaustics

  it should "carry the intensity of the scene's caustics" in:
    val scene = Scene(
      Camera.Default, List(Sphere(Material.Glass)), List.empty, Caustics(intensity = 5f))
    SceneConverter.convert(scene, fallbackCaustics).caustics.intensity shouldBe 5f

  it should "use the fallback intensity for a scene without caustics" in:
    val scene = Scene(Camera.Default, Sphere(Material.Glass))
    SceneConverter.convert(scene, fallbackCaustics).caustics.intensity shouldBe 1f
    SceneConverter.convert(scene, fallbackCaustics.copy(intensity = 3f))
      .caustics.intensity shouldBe 3f

  it should "prefer the scene's intensity over the fallback" in:
    val scene = Scene(
      Camera.Default, List(Sphere(Material.Glass)), List.empty, Caustics(intensity = 5f))
    SceneConverter.convert(scene, fallbackCaustics.copy(intensity = 3f))
      .caustics.intensity shouldBe 5f

  it should "include lights from the scene" in:
    val light = Directional(Vec3(1f, -1f, -1f))
    val scene = Scene(Camera.Default, Sphere(Material.Glass), List(light))
    val result = SceneConverter.convert(scene, fallbackCaustics)
    result.lights should have length 1

  it should "include background color if set" in:
    val scene = Scene(Camera.Default, Sphere(Material.Glass)).copy(background = Some(Color(0.2f, 0.3f, 0.4f)))
    val result = SceneConverter.convert(scene, fallbackCaustics)
    result.background shouldBe defined

  it should "include planes if set" in:
    val plane = Plane(Y at -1f, Color(0.5f, 0.5f, 0.5f))
    val scene = Scene(Camera.Default, Sphere(Material.Glass)).copy(planes = List(plane))
    val result = SceneConverter.convert(scene, fallbackCaustics)
    result.planes should have length 1

  "SceneConverter.validateSceneMaterials" should "accept all object types without error" in:
    val sphere = Sphere(Material.Glass)
    val cube = Cube(Material.Gold)
    val sponge = Sponge(SpongeType.Mesh, 2f, Material.Copper)
    val tesseract = Tesseract(material = Some(Material.Glass), edgeMaterial = Some(Material.Gold))
    val tesseractSponge = TesseractSponge(
      level = 1f,
      material = Some(Material.Copper), edgeMaterial = Some(Material.Copper)
    )
    val scene = Scene(Camera.Default, List(sphere, cube, sponge, tesseract, tesseractSponge))
    noException should be thrownBy SceneConverter.convert(scene, fallbackCaustics)

  it should "default render to None when scene has no render field" in:
    val scene = Scene(Camera.Default, Sphere(Material.Glass))
    val result = SceneConverter.convert(scene, fallbackCaustics)
    result.render shouldBe None
    result.denoiseMode shouldBe DenoiseMode.Off

  it should "include render config when scene has render set" in:
    val scene = Scene(Camera.Default, Sphere(Material.Glass)).copy(render = Some(RenderSettings(antialiasing = true)))
    val result = SceneConverter.convert(scene, fallbackCaustics)
    result.render shouldBe defined
    result.render.get.antialiasing shouldBe true

  it should "forward denoise mode from render settings" in:
    val scene = Scene(Camera.Default, Sphere(Material.Glass))
      .copy(render = Some(RenderSettings(denoise = DenoiseMode.Final)))
    val result = SceneConverter.convert(scene, fallbackCaustics)
    result.denoiseMode shouldBe DenoiseMode.Final

  it should "leave the ambient model unset when the scene does not choose one" in:
    val scene = Scene(Camera.Default, Sphere(Material.Glass))
    SceneConverter.convert(scene, fallbackCaustics).ambient shouldBe None
    val withRender = scene.copy(render = Some(RenderSettings()))
    SceneConverter.convert(withRender, fallbackCaustics).ambient shouldBe None

  it should "forward the ambient model from render settings" in:
    val scene = Scene(Camera.Default, Sphere(Material.Glass))
      .copy(render = Some(RenderSettings(ambient = Some(Ambient.Occlusion(64, 0.5f)))))
    SceneConverter.convert(scene, fallbackCaustics).ambient shouldBe
      Some(Ambient.Occlusion(64, 0.5f))

  it should "default envMap to None when scene has no envMap set" in:
    val scene = Scene(Camera.Default, Sphere(Material.Glass))
    val result = SceneConverter.convert(scene, fallbackCaustics)
    result.envMap shouldBe None

  it should "propagate envMap from scene to SceneConfigs" in:
    val scene = Scene(Camera.Default, Sphere(Material.Glass)).copy(envMap = Some("panorama.hdr"))
    val result = SceneConverter.convert(scene, fallbackCaustics)
    result.envMap shouldBe Some("panorama.hdr")

  it should "default toneMappingOperator to 0 (none) when scene has no toneMapping set" in:
    val scene = Scene(Camera.Default, Sphere(Material.Glass))
    val result = SceneConverter.convert(scene, fallbackCaustics)
    result.toneMappingOperator shouldBe 0
    result.toneMappingExposure shouldBe 1.0f

  it should "propagate Reinhard toneMapping to operator=1 and correct exposure" in:
    val scene = Scene(Camera.Default, Sphere(Material.Glass)).copy(toneMapping = ToneMapping.Reinhard(2.0f))
    val result = SceneConverter.convert(scene, fallbackCaustics)
    result.toneMappingOperator shouldBe 1
    result.toneMappingExposure shouldBe 2.0f

  it should "propagate ACES toneMapping to operator=2 and correct exposure" in:
    val scene = Scene(Camera.Default, Sphere(Material.Glass)).copy(toneMapping = ToneMapping.ACES(1.5f))
    val result = SceneConverter.convert(scene, fallbackCaustics)
    result.toneMappingOperator shouldBe 2
    result.toneMappingExposure shouldBe 1.5f

  // Usability review 2026-09 (T2#8): RenderSettings.toRenderConfig alone never carried tone
  // mapping (a separate top-level Scene field), so any consumer that applied configs.render
  // directly to the renderer (an animation frame after the first, --preview, the F5 live-
  // reload path) reset tone mapping to off. SceneConfigs.toneMappingOperator/Exposure (tested
  // above) were always right; the RenderConfig embedded in .render was not.
  it should "fold the scene's toneMapping into the embedded RenderConfig, not just the top-level fields" in:
    val scene = Scene(Camera.Default, Sphere(Material.Glass))
      .copy(render = Some(RenderSettings.Default), toneMapping = ToneMapping.ACES(1.5f))
    val result = SceneConverter.convert(scene, fallbackCaustics)
    result.render.map(_.toneMappingOperator) shouldBe Some(2)
    result.render.map(_.toneMappingExposure) shouldBe Some(1.5f)

  it should "embed toneMappingOperator=0 in RenderConfig when the scene has no toneMapping" in:
    val scene = Scene(Camera.Default, Sphere(Material.Glass)).copy(render = Some(RenderSettings.Default))
    val result = SceneConverter.convert(scene, fallbackCaustics)
    result.render.map(_.toneMappingOperator) shouldBe Some(0)

  it should "handle objects without materials" in:
    val sphere = Sphere()
    val cube = Cube()
    val sponge = Sponge(SpongeType.Mesh, 2f)
    val tesseract = Tesseract()
    val tesseractSponge = TesseractSponge(level = 1f)
    val scene = Scene(Camera.Default, List(sphere, cube, sponge, tesseract, tesseractSponge))
    noException should be thrownBy SceneConverter.convert(scene, fallbackCaustics)
