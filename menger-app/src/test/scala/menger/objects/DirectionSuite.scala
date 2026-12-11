package menger.objects

import menger.common.InvalidDirectionException
import menger.objects.Direction.X
import menger.objects.Direction.Y
import menger.objects.Direction.Z
import menger.objects.Direction.negX
import menger.objects.Direction.negY
import menger.objects.Direction.negZ
import org.scalatest.flatspec.AnyFlatSpec
import org.scalatest.matchers.should.Matchers

class DirectionSuite extends AnyFlatSpec with Matchers:

  "instantiating from valid values" should "work" in:
    Direction(1, 0, 0) should be (X)
    Direction(0, 1, 0) should be (Y)
    Direction(0, 0, 1) should be (Z)
    Direction(-1, 0, 0) should be (negX)
    Direction(0, -1, 0) should be (negY)
    Direction(0, 0, -1) should be (negZ)

  "instantiating from invalid values" should "throw InvalidDirectionException for zero vector" in:
    an [InvalidDirectionException] should be thrownBy Direction(0, 0, 0)

  it should "throw InvalidDirectionException for non-unit vectors" in:
    an [InvalidDirectionException] should be thrownBy Direction(1, 1, 0)
    an [InvalidDirectionException] should be thrownBy Direction(2, 0, 0)
    an [InvalidDirectionException] should be thrownBy Direction(-1, -1, 0)
    an [InvalidDirectionException] should be thrownBy Direction(-2, 0, 0)

  "accessing components of a Direction" should "return correct values" in:
    X.x should be (1)
    X.y should be (0)
    X.z should be (0)
    Y.x should be (0)
    Y.y should be (1)
    Y.z should be (0)
    Z.x should be (0)
    Z.y should be (0)
    Z.z should be (1)

  "sign" should "be correct for X" in:
    X.sign should be (1)
  it should "be correct for Y" in:
    Y.sign should be (1)
  it should "be correct for Z" in:
    Z.sign should be (1)
  it should "be correct for -X" in:
    negX.sign should be (-1)
  it should "be correct for -Y" in:
    negY.sign should be (-1)
  it should "be correct for -Z" in:
    negZ.sign should be (-1)
