package menger.engines

import menger.common.Axis
import menger.common.Color
import menger.common.Const
import menger.common.Material
import menger.common.PlaneSpec
import menger.config.PlaneConfig
import menger.spec.ObjectRotation
import menger.spec.ObjectSpec
import menger.spec.Radians
import org.scalatest.flatspec.AnyFlatSpec
import org.scalatest.matchers.should.Matchers

// menger#86: a frame whose objects did not change was rebuilt from scratch anyway.
class FrameChangeSuite extends AnyFlatSpec with Matchers:

  private val sponge = ObjectSpec("sponge", level = Some(2f))
  private def geometry(
    specs: List[ObjectSpec] = List(sponge),
    planes: List[PlaneConfig] = Nil,
    envMap: Option[String] = None,
    animatedTextures: Boolean = false
  ) = FrameChange.Geometry(specs, planes, envMap, animatedTextures)

  "FrameChange.classify" should "rebuild the first frame" in:
    FrameChange.classify(None, geometry()) shouldBe FrameChange.Rebuild

  it should "leave a frame with the same objects, planes and environment map alone" in:
    FrameChange.classify(Some(geometry()), geometry()) shouldBe FrameChange.Unchanged

  it should "rebuild when an object changes its level" in:
    val deeper = sponge.copy(level = Some(3f))
    FrameChange.classify(Some(geometry()), geometry(List(deeper))) shouldBe FrameChange.Rebuild

  // menger#191: the meshes and acceleration structures stay, only instance data changes.
  private val fractional = sponge.copy(level = Some(2.3f), material = Some(Material.Chrome))

  it should "rebuild a frame that could be moved in place when moving is not allowed" in:
    val before = Some(geometry(List(fractional)))
    val after = geometry(List(fractional.copy(level = Some(2.8f))))
    FrameChange.classify(before, after) shouldBe FrameChange.InPlace
    FrameChange.classify(before, after, allowInPlace = false) shouldBe FrameChange.Rebuild

  private def classifyFrames(before: ObjectSpec, after: ObjectSpec) =
    FrameChange.classify(Some(geometry(List(before))), geometry(List(after)))

  it should "update in place when an object turns or moves" in:
    val turned = sponge.copy(rotation = ObjectRotation(y = Radians(0.5f)))
    FrameChange.classify(Some(geometry()), geometry(List(turned))) shouldBe FrameChange.InPlace
    classifyFrames(fractional, fractional.copy(x = 1f)) shouldBe FrameChange.InPlace

  it should "update in place when the fraction of a level changes within its integer" in:
    classifyFrames(fractional, fractional.copy(level = Some(2.8f))) shouldBe FrameChange.InPlace

  it should "update in place when the material changes within its class" in:
    val bronze = Material(color = Color(0.8f, 0.5f, 0.2f), metallic = 1f)
    classifyFrames(fractional, fractional.copy(material = Some(bronze))) shouldBe
      FrameChange.InPlace

  it should "rebuild when the integer level is crossed, or a whole level becomes fractional" in:
    classifyFrames(fractional, fractional.copy(level = Some(3.1f))) shouldBe FrameChange.Rebuild
    classifyFrames(fractional, fractional.copy(level = Some(2f))) shouldBe FrameChange.Rebuild

  it should "rebuild when the material changes how the fractional level is drawn" in:
    val glass = fractional.copy(material = Some(Material.Glass))
    classifyFrames(fractional, glass) shouldBe FrameChange.Rebuild
    val inBand = fractional.copy(material = Some(Material.Glass.copy(ior = 1.07f)))
    classifyFrames(fractional, inBand) shouldBe FrameChange.Rebuild
    classifyFrames(glass, inBand) shouldBe FrameChange.Rebuild
    classifyFrames(glass, glass.copy(level = Some(2.9f))) shouldBe FrameChange.InPlace

  it should "rebuild when something that shapes the mesh changes" in:
    classifyFrames(fractional, fractional.copy(size = 2f)) shouldBe FrameChange.Rebuild

  it should "rebuild when an object other than a mesh changes" in:
    val ball = ObjectSpec("sphere")
    FrameChange.classify(Some(geometry(List(ball))), geometry(List(ball.copy(x = 1f)))) shouldBe
      FrameChange.Rebuild

  it should "update in place the meshes beside a sphere that stays" in:
    val ball = ObjectSpec("sphere")
    FrameChange.classify(
      Some(geometry(List(ball, fractional))),
      geometry(List(ball, fractional.copy(level = Some(2.4f))))
    ) shouldBe FrameChange.InPlace

  // menger#192: a colouring holds a function, which compares by reference.
  it should "leave a frame whose coloured object uses the same colouring instance alone" in:
    val colouring = menger.dsl.Colouring.eyeDistances(_ => menger.dsl.Color.White)
    def frame = geometry(List(menger.dsl.Tesseract(colouring = Some(colouring)).toObjectSpec))
    FrameChange.classify(Some(frame), frame) shouldBe FrameChange.Unchanged

  it should "rebuild a frame whose coloured object has a colouring made anew" in:
    def frame = geometry(List(menger.dsl.Tesseract(colouring =
      Some(menger.dsl.Colouring.eyeDistances(_ => menger.dsl.Color.White))).toObjectSpec))
    FrameChange.classify(Some(frame), frame) shouldBe FrameChange.Rebuild

  it should "rebuild when an object is added or removed" in:
    FrameChange.classify(Some(geometry()), geometry(List(sponge, sponge))) shouldBe
      FrameChange.Rebuild
    FrameChange.classify(Some(geometry()), geometry(Nil)) shouldBe FrameChange.Rebuild

  it should "rebuild when a plane changes" in:
    val floor = PlaneConfig(PlaneSpec(Axis.Y, false, Const.defaultFloorPlaneY), colorSpec = None)
    FrameChange.classify(Some(geometry()), geometry(planes = List(floor))) shouldBe
      FrameChange.Rebuild
    FrameChange.classify(
      Some(geometry(List(fractional))),
      geometry(List(fractional.copy(level = Some(2.4f))), planes = List(floor))
    ) shouldBe FrameChange.Rebuild

  it should "rebuild when the environment map changes" in:
    FrameChange.classify(Some(geometry()), geometry(envMap = Some("sky.hdr"))) shouldBe
      FrameChange.Rebuild

  it should "always rebuild a frame with a video texture" in:
    val video = geometry(animatedTextures = true)
    FrameChange.classify(Some(video), video) shouldBe FrameChange.Rebuild
