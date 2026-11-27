package menger.objects

import menger.common.ProfilingConfig
import org.scalatest.flatspec.AnyFlatSpec
import org.scalatest.matchers.should.Matchers

class ProfilingIntegrationSuite extends AnyFlatSpec with Matchers:

  "Geometry objects" should "accept ProfilingConfig via using parameter" in:
    given ProfilingConfig = ProfilingConfig.disabled

    // Should compile and instantiate without error
    val cube = Cube()

    cube shouldBe a[Cube]

  "Different ProfilingConfigs" should "not interfere with each other in different scopes" in:
    val result1 = {
      given ProfilingConfig = ProfilingConfig.disabled
      val c = Cube()
      c.toString
    }

    val result2 = {
      given ProfilingConfig = ProfilingConfig.enabled(100)
      val c = Cube()
      c.toString
    }

    // Both should work correctly despite different configs
    result1 shouldBe "Cube"
    result2 shouldBe "Cube"
