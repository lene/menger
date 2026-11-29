package menger.geometry

import org.scalatest.flatspec.AnyFlatSpec
import org.scalatest.matchers.should.Matchers

class Ifs4dLevelsSuite extends AnyFlatSpec with Matchers:

  "Ifs4dLevels.requireWithinCeiling" should "accept level 0 and the ceiling" in:
    noException should be thrownBy Ifs4dLevels.requireWithinCeiling(0)
    noException should be thrownBy Ifs4dLevels.requireWithinCeiling(Ifs4dLevels.Max)

  it should "refuse a level above the ceiling, whose subtrees the shader stacks would drop" in:
    an[IllegalArgumentException] should be thrownBy
      Ifs4dLevels.requireWithinCeiling(Ifs4dLevels.Max + 1)

  it should "refuse a negative level" in:
    an[IllegalArgumentException] should be thrownBy Ifs4dLevels.requireWithinCeiling(-1)
