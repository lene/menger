package menger.engines

import java.util.concurrent.atomic.AtomicReference

import menger.engines.scene.TrackedEdges4D
import menger.engines.scene.TrackedMixed4D

/** The 4D scene an animated engine tracks to move it in place instead of rebuilding it: its
  * triangle meshes (`Mesh`, which differs between the animation and the preview), its
  * edge-rendered cylinders (menger#129), or a mix with edges on some objects only (session 6).
  * At most one is set; all three go whenever the scene they track is cleared, which is the one
  * thing [[BaseEngine.clearSceneForgetting]] does with them (menger#138). */
final class TrackedStates[Mesh]:
  val mesh: AtomicReference[Option[Mesh]] = new AtomicReference(None)
  val edges: AtomicReference[Option[TrackedEdges4D.State]] = new AtomicReference(None)
  val mixed: AtomicReference[Option[TrackedMixed4D.State]] = new AtomicReference(None)

  def forgetAll(): Unit =
    mesh.set(None)
    edges.set(None)
    mixed.set(None)
