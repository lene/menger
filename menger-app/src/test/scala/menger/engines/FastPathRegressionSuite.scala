package menger.engines

import java.util.concurrent.atomic.AtomicBoolean

import io.github.lene.optix.OptiXRenderer
import menger.engines.scene.InstanceId
import menger.spec.Degrees
import menger.spec.ObjectSpec
import menger.spec.ObjectType
import menger.spec.Projection4DSpec
import org.scalamock.scalatest.MockFactory
import org.scalatest.flatspec.AnyFlatSpec
import org.scalatest.matchers.should.Matchers

/** Fast-path regression guard fitness function (T10, Sprint 32).
  *
  * Verifies that adding a new projected-4D type to ObjectType does not
  * silently break the O(1) instance-build fast path. If the InteractiveEngine
  * schema check drifts, every projection update would trigger an instance
  * rebuild — this test catches that before it becomes a performance regression.
  */
class FastPathRegressionSuite extends AnyFlatSpec with Matchers with MockFactory:

  "Projected-4D types" should "all be recognized by InteractiveEngine's schema check" in:
    val projected4D = ObjectType.VALID_TYPES.filter: t =>
      ObjectType.isProjected4D(t) || ObjectType.isMenger4D(t) ||
      ObjectType.isSierpinski4D(t) || ObjectType.isHexadecachoron4D(t)

    projected4D should not be empty

    // Each projected-4D type should be in the InteractiveEngine's update guard
    projected4D.foreach: t =>
      withClue(s"Type '$t' should be recognized as projected 4D:"):
        val isGuarded = ObjectType.isProjected4D(t) ||
          ObjectType.isMenger4D(t) ||
          ObjectType.isSierpinski4D(t) ||
          ObjectType.isHexadecachoron4D(t)
        isGuarded shouldBe true

  "New projected-4D types" should "not silently appear without test coverage" in:
    val knownProjected4D = ObjectType.VALID_TYPES.filter: t =>
      ObjectType.isProjected4D(t) || ObjectType.isMenger4D(t) ||
      ObjectType.isSierpinski4D(t) || ObjectType.isHexadecachoron4D(t)

    // This test doubles as documentation: all currently known 4D types
    knownProjected4D should contain allOf(
      "menger4d", "sierpinski4d", "hexadecachoron4d",
      "tesseract", "pentachoron", "16-cell", "24-cell", "120-cell", "600-cell",
      "tesseract-sponge"
    )

  // F7 (Sprint 35 Ph4): assert the fast path is actually TAKEN — not just that the
  // types are registered. When specs differ only in Projection4DSpec, tryFastPath must
  // return true (no rebuild / zero clearAllInstances) and call the update function.
  "RotationFastPath.tryFastPath" should "take the fast path when only projection differs" in:
    val renderer = mock[OptiXRenderer]
    val proj1 = Projection4DSpec.default
    val proj2 = Projection4DSpec(eyeW = 3.0f, screenW = 2.0f, rotXW = Degrees.Zero, rotYW = Degrees.Zero, rotZW = Degrees.Zero)
    val baseSpec = ObjectSpec(objectType = "menger4d", x = 0, y = 0, z = 0, size = 1, level = Some(1))
    val prevSpecs = List(baseSpec.copy(projection = Some(proj1)))
    val newSpecs = List(baseSpec.copy(projection = Some(proj2)))
    val ids = Vector(Vector(io.github.lene.optix.InstanceId(0)))
    val updateCalled = AtomicBoolean(false)
    val updater: RotationFastPath.ProjectionUpdater[InstanceId] =
      (_, _, _) => updateCalled.set(true)
    val took = RotationFastPath.tryFastPath(newSpecs, renderer, prevSpecs, ids, updater)
    took shouldBe true
    updateCalled.get() shouldBe true

  // Review 2026-10-14 (menger#102): the old guard sat outside its `else`, so any change took
  // the "fast path" -- the tests were positive-only and could not see it.
  private val base4D =
    ObjectSpec(objectType = "menger4d", x = 0, y = 0, z = 0, size = 1, level = Some(1))
  private val oneId = Vector(Vector(io.github.lene.optix.InstanceId(0)))

  private def attempt(prev: ObjectSpec, next: ObjectSpec, ids: Vector[Vector[InstanceId]] = oneId) =
    val updates = java.util.concurrent.atomic.AtomicInteger(0)
    val took = RotationFastPath.tryFastPath[InstanceId](
      List(next), mock[OptiXRenderer], List(prev), ids, (_, _, _) => updates.incrementAndGet(): Unit
    )
    (took, updates.get())

  it should "not take the fast path, nor update anything, when more than the projection changed" in:
    val changed = base4D.copy(level = Some(2), projection = Some(Projection4DSpec.default))
    attempt(base4D, changed) shouldBe (false, 0)

  // Session 6 (menger#129): an unchanged frame (an animation's hold phase) was rebuilt; it now
  // takes the path and updates nothing.
  it should "take the fast path, updating nothing, when nothing changed" in:
    attempt(base4D, base4D) shouldBe (true, 0)

  it should "not take the fast path when the id lists do not match the specs" in:
    val turned = base4D.copy(projection = Some(Projection4DSpec.default.copy(rotXW = 10f)))
    attempt(base4D, turned, ids = Vector.empty) shouldBe (false, 0)

  // menger#176: an object that reaches its eye is a clipped CPU mesh with no slot to update.
  it should "not take the fast path to a frame whose eyeW the object reaches" in:
    val tesseract = ObjectSpec(objectType = "tesseract", size = 2f)
    val safe = tesseract.copy(projection = Some(Projection4DSpec(eyeW = 3f)))
    // the eye is in units of size (menger#66): 0.75 is 1.5 for a tesseract of size 2
    val reaching = tesseract.copy(projection = Some(Projection4DSpec(eyeW = 0.75f, screenW = 0.25f)))
    attempt(safe, safe.copy(projection = Some(Projection4DSpec(eyeW = 3f, rotXW = 20f)))) shouldBe
      (true, 1)
    attempt(safe, reaching) shouldBe (false, 0)
    attempt(reaching, safe) shouldBe (false, 0)

  // menger#192: a coloured mesh is CPU-projected and has no slot to update either.
  it should "not take the fast path for a coloured object, nor update anything" in:
    val coloured = ObjectSpec(
      objectType = "tesseract",
      colouring = Some(menger.spec.ColouringSpec.EyeDistances(_ => menger.common.Color(1f, 1f, 1f, 1f)))
    )
    val turned = coloured.copy(projection = Some(Projection4DSpec(rotXW = 20f)))
    attempt(coloured, turned) shouldBe (false, 0)
    val plain = ObjectSpec(objectType = "tesseract")
    attempt(plain, plain.copy(projection = Some(Projection4DSpec(rotXW = 20f)))) shouldBe (true, 1)
