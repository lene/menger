package menger.engines

import menger.common.CausticsConfig
import menger.config.CameraConfig
import menger.config.CausticsSettings
import menger.config.SceneConfig
import menger.config.TAnimationConfig
import menger.engines.scene.TrackedMesh4D
import menger.spec.ObjectSpec
import menger.spec.Projection4DSpec
import menger.video.EnvMapVideo
import menger.video.VideoTexture
import org.scalatest.flatspec.AnyFlatSpec
import org.scalatest.matchers.should.Matchers

class WithAnimationSuite extends AnyFlatSpec with Matchers:

  "TAnimationConfig" should "compute tForFrame correctly for 10 frames over [0,1]" in:
    val config =
      TAnimationConfig(startT = 0f, endT = 1f, frames = 10, savePattern = "frame_%04d.png")
    config.tForFrame(0) shouldBe 0f
    config.tForFrame(9) shouldBe (1f +- 0.001f)

  it should "compute tForFrame correctly for 5 frames over [0.5, 1.5]" in:
    val config = TAnimationConfig(startT = 0.5f, endT = 1.5f, frames = 5, savePattern = "f_%d.png")
    config.tForFrame(0) shouldBe (0.5f +- 0.001f)
    config.tForFrame(4) shouldBe (1.5f +- 0.001f)

  "frame completion predicate" should "be true when frame >= animConfig.frames" in:
    val config = TAnimationConfig(startT = 0f, endT = 1f, frames = 3, savePattern = "f_%d.png")
    (3 >= config.frames) shouldBe true
    (2 >= config.frames) shouldBe false

  "save name formatting" should "format frame index with %04d pattern" in:
    val pattern = "animation_%04d.png"
    String.format(pattern, Integer.valueOf(0))   shouldBe "animation_0000.png"
    String.format(pattern, Integer.valueOf(42))  shouldBe "animation_0042.png"
    String.format(pattern, Integer.valueOf(999)) shouldBe "animation_0999.png"

  it should "format frame index with %d pattern" in:
    val pattern = "frame_%d.png"
    String.format(pattern, Integer.valueOf(7)) shouldBe "frame_7.png"

  // --- GPU 4D projection animation fast-path eligibility helpers -----------

  private val tess0 = ObjectSpec(
    "tesseract", projection = Some(Projection4DSpec(rotXW = 0f, rotYW = 0f, rotZW = 0f))
  )
  private val tessRotated = ObjectSpec(
    "tesseract", projection = Some(Projection4DSpec(rotXW = 30f, rotYW = 0f, rotZW = 0f))
  )
  private val tessMoved = tess0.copy(x = 1f)

  // menger#191: the tracked build takes every triangle-mesh scene, not the 4D ones only.
  "TrackedMesh4D.isTrackable" should "accept a tesseract-only scene" in:
    TrackedMesh4D.isTrackable(List(tess0, tessRotated)) shouldBe true

  it should "accept a scene of meshes of several types, and a mesh beside a sphere" in:
    val cube = ObjectSpec("cube")
    TrackedMesh4D.isTrackable(List(tess0, cube)) shouldBe true
    TrackedMesh4D.isTrackable(List(cube, ObjectSpec("sphere"))) shouldBe true

  it should "reject an empty scene, and one without a mesh" in:
    TrackedMesh4D.isTrackable(List.empty) shouldBe false
    TrackedMesh4D.isTrackable(List(ObjectSpec("sphere"))) shouldBe false

  it should "reject a scene with a recursive-IAS sponge, which is nested instances" in:
    val nested = ObjectSpec("sponge-recursive-ias", level = Some(2f))
    TrackedMesh4D.isTrackable(List(ObjectSpec("cube"), nested)) shouldBe false

  // Usability review 2026-10, session 4 (F97): the in-place mesh path has no edge tubes, so an
  // animated window showed none.
  it should "reject a scene with edge-rendered objects" in:
    TrackedMesh4D.isTrackable(List(tess0.copy(edgeRadius = Some(0.02f)))) shouldBe false

  "specsDifferAtMostIn4DProjection" should "be true when only projection4D differs" in:
    WithAnimation.specsDifferAtMostIn4DProjection(List(tess0), List(tessRotated)) shouldBe true

  it should "be false when a non-projection field differs" in:
    WithAnimation.specsDifferAtMostIn4DProjection(List(tess0), List(tessMoved)) shouldBe false

  // Session 6 (menger#129): an animation's hold phase rebuilt every unchanged frame.
  it should "be true when no spec changed, so an unchanged frame is not rebuilt" in:
    WithAnimation.specsDifferAtMostIn4DProjection(List(tess0), List(tess0)) shouldBe true

  it should "be false when lengths differ" in:
    WithAnimation.specsDifferAtMostIn4DProjection(
      List(tess0),
      List(tess0, tessRotated)
    ) shouldBe false

  "specsCanReuseVideoTextureSlots" should "be true for identical video-textured specs" in:
    val videoTexture = VideoTexture("clips/checker.mov")
    val texturedCube = ObjectSpec("cube", videoTexture = Some(videoTexture))

    WithAnimation.specsCanReuseVideoTextureSlots(List(texturedCube), List(texturedCube)) shouldBe
      true

  it should "be false when specs changed" in:
    val videoTexture = VideoTexture("clips/checker.mov")
    val texturedCube = ObjectSpec("cube", videoTexture = Some(videoTexture))

    WithAnimation.specsCanReuseVideoTextureSlots(
      List(texturedCube),
      List(texturedCube.copy(x = 1f))
    ) shouldBe false

  it should "be false when unchanged specs have no video texture" in:
    val cube = ObjectSpec("cube")

    WithAnimation.specsCanReuseVideoTextureSlots(List(cube), List(cube)) shouldBe false

  "configsCanReuseEnvMapVideoSlot" should "be true for unchanged specs and video" in:
    val cube = ObjectSpec("cube")
    val envMapVideo = EnvMapVideo("clips/panorama.mov")

    WithAnimation.configsCanReuseEnvMapVideoSlot(
      List(cube),
      List(cube),
      envMapVideo,
      envMapVideo
    ) shouldBe true

  it should "be false when specs changed" in:
    val cube = ObjectSpec("cube")
    val envMapVideo = EnvMapVideo("clips/panorama.mov")

    WithAnimation.configsCanReuseEnvMapVideoSlot(
      List(cube),
      List(cube.copy(x = 1f)),
      envMapVideo,
      envMapVideo
    ) shouldBe false

  it should "be false when the environment-map video changed" in:
    val cube = ObjectSpec("cube")

    WithAnimation.configsCanReuseEnvMapVideoSlot(
      List(cube),
      List(cube),
      EnvMapVideo("clips/first.mov"),
      EnvMapVideo("clips/second.mov")
    ) shouldBe false

  "hasVideoSources" should "detect object video textures" in:
    val videoTexture = VideoTexture("clips/checker.mov")
    val texturedCube = ObjectSpec("cube", videoTexture = Some(videoTexture))

    WithAnimation.hasVideoSources(emptyConfigs, List(texturedCube)) shouldBe true

  it should "detect environment-map videos" in:
    val configs = emptyConfigs.copy(envMapVideo = Some(EnvMapVideo("clips/panorama.mov")))

    WithAnimation.hasVideoSources(configs, List(ObjectSpec("cube"))) shouldBe true

  it should "be false without video sources" in:
    WithAnimation.hasVideoSources(emptyConfigs, List(ObjectSpec("cube"))) shouldBe false

  private def emptyConfigs: SceneConverter.SceneConfigs =
    SceneConverter.SceneConfigs(
      scene = SceneConfig.Default,
      camera = CameraConfig.Default,
      lights = List.empty,
      caustics = CausticsSettings(CausticsConfig())
    )
