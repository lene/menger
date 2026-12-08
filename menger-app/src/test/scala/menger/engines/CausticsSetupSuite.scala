package menger.engines

import io.github.lene.optix.OptiXRenderer
import menger.common.CausticsConfig
import menger.config.CausticsSettings
import org.scalamock.scalatest.MockFactory
import org.scalatest.flatspec.AnyFlatSpec
import org.scalatest.matchers.should.Matchers

class CausticsSetupSuite extends AnyFlatSpec with Matchers with MockFactory:

  private val config = CausticsConfig(enabled = true)

  "CausticsSetup" should "set the caustics config and then the intensity" in:
    val renderer = mock[OptiXRenderer]
    inSequence:
      (renderer.setCausticsConfig _).expects(config).once()
      (renderer.setCausticsIntensity _).expects(5f).once()

    CausticsSetup(renderer, CausticsSettings(config, 5f))

  it should "set the default intensity too, so a reload back to it is not left at the old one" in:
    val renderer = mock[OptiXRenderer]
    (renderer.setCausticsConfig _).expects(CausticsConfig.Disabled).once()
    (renderer.setCausticsIntensity _).expects(1f).once()

    CausticsSetup(renderer, CausticsSettings.Disabled)
