package menger.optix

import io.github.lene.optix._
import menger.common.ImageSize
import menger.common.Vector
import menger.config.CameraConfig
import org.scalamock.scalatest.MockFactory
import org.scalatest.flatspec.AnyFlatSpec
import org.scalatest.matchers.should.Matchers

class CameraStateSuite extends AnyFlatSpec with Matchers with MockFactory:

  private val pos    = Vector[3](0f, 0f, 5f)
  private val lookAt = Vector[3](0f, 0f, 0f)
  private val up     = Vector[3](0f, 1f, 0f)

  "updateCamera" should "apply the given camera on the renderer" in:
    val renderer = mock[OptiXRenderer]
    (renderer.setCamera _).expects(pos, lookAt, up, *).once()
    new CameraState(pos, lookAt, up).updateCamera(renderer, pos, lookAt, up)

  "updateCameraAspectRatio" should "update dimensions then re-apply the cached camera" in:
    val renderer = mock[OptiXRenderer]
    inSequence {
      (renderer.updateImageDimensions(_: ImageSize)).expects(ImageSize(800, 600)).once()
      (renderer.setCamera _).expects(pos, lookAt, up, *).once()
    }
    new CameraState(pos, lookAt, up).updateCameraAspectRatio(renderer, ImageSize(800, 600))

  it should "re-apply the most recently set camera, not the initial one" in:
    val renderer = mock[OptiXRenderer]
    val newEye = Vector[3](1f, 2f, 3f)
    inSequence {
      (renderer.setCamera _).expects(newEye, lookAt, up, *).once()
      (renderer.updateImageDimensions(_: ImageSize)).expects(*).once()
      (renderer.setCamera _).expects(newEye, lookAt, up, *).once()
    }
    val state = new CameraState(pos, lookAt, up)
    state.updateCamera(renderer, newEye, lookAt, up)
    state.updateCameraAspectRatio(renderer, ImageSize(640, 480))

  "the horizontal field of view" should "be 45 degrees unless given" in:
    val renderer = mock[OptiXRenderer]
    (renderer.setCamera _).expects(pos, lookAt, up, 45f).once()
    new CameraState(pos, lookAt, up).updateCamera(renderer, pos, lookAt, up)

  it should "be the one the state was built with" in:
    val renderer = mock[OptiXRenderer]
    (renderer.setCamera _).expects(pos, lookAt, up, 35f).once()
    new CameraState(pos, lookAt, up, 35f).updateCamera(renderer, pos, lookAt, up)

  it should "follow a frame's own, and stay for the updates that give none" in:
    val renderer = mock[OptiXRenderer]
    val newEye = Vector[3](1f, 2f, 3f)
    inSequence {
      (renderer.setCamera _).expects(pos, lookAt, up, 60f).once()
      (renderer.setCamera _).expects(newEye, lookAt, up, 60f).once()
      (renderer.updateImageDimensions(_: ImageSize)).expects(*).once()
      (renderer.setCamera _).expects(newEye, lookAt, up, 60f).once()
    }
    val state = new CameraState(pos, lookAt, up)
    state.updateCamera(renderer, pos, lookAt, up, 60f)
    state.updateCamera(renderer, newEye, lookAt, up)
    state.updateCameraAspectRatio(renderer, ImageSize(640, 480))

  // The per-frame path of an animated scene (WithAnimation, and WithPreview's default camera):
  // every frame's own angle reaches the renderer, a frame that sets none gives back the 45.
  "applySceneCamera" should "give each frame's own field of view to the renderer" in:
    val renderer = mock[OptiXRenderer]
    inSequence {
      (renderer.setCamera _).expects(pos, lookAt, up, 30f).once()
      (renderer.setCamera _).expects(pos, lookAt, up, 50f).once()
      (renderer.setCamera _).expects(pos, lookAt, up, 45f).once()
    }
    val state = new CameraState(pos, lookAt, up)
    def frame(fov: Float) = CameraConfig(pos, lookAt, up, fov)
    state.applySceneCamera(renderer, frame(30f))
    state.applySceneCamera(renderer, frame(50f))
    state.applySceneCamera(renderer, CameraConfig(pos, lookAt, up))

  // The reload path of InteractiveEngine: the mouse handler's setCamera ends in an updateCamera
  // that gives no angle, so the file's angle has to be in the state before it runs.
  "adoptFileCamera" should "draw the file's view with the file's field of view" in:
    val renderer = mock[OptiXRenderer]
    val newEye = Vector[3](1f, 2f, 3f)
    (renderer.setCamera _).expects(newEye, lookAt, up, 35f).once()
    val state = new CameraState(pos, lookAt, up)
    state.adoptFileCamera(CameraConfig(newEye, lookAt, up, 35f))((e, l, u) =>
      state.updateCamera(renderer, e, l, u)
    )

  it should "give back 45 degrees when the reloaded file drops its angle" in:
    val renderer = mock[OptiXRenderer]
    inSequence {
      (renderer.setCamera _).expects(pos, lookAt, up, 35f).once()
      (renderer.setCamera _).expects(pos, lookAt, up, 45f).once()
    }
    val state = new CameraState(pos, lookAt, up)
    def reload(camera: CameraConfig) =
      state.adoptFileCamera(camera)((e, l, u) => state.updateCamera(renderer, e, l, u))
    reload(CameraConfig(pos, lookAt, up, 35f))
    reload(CameraConfig(pos, lookAt, up))

  it should "keep the angle for the mouse updates that follow a reload" in:
    val renderer = mock[OptiXRenderer]
    val orbited = Vector[3](3f, 0f, 4f)
    inSequence {
      (renderer.setCamera _).expects(pos, lookAt, up, 35f).once()
      (renderer.setCamera _).expects(orbited, lookAt, up, 35f).once()
    }
    val state = new CameraState(pos, lookAt, up)
    state.adoptFileCamera(CameraConfig(pos, lookAt, up, 35f))((e, l, u) =>
      state.updateCamera(renderer, e, l, u)
    )
    state.updateCamera(renderer, orbited, lookAt, up)
