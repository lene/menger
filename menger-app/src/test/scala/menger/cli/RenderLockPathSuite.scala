package menger.cli

import org.scalatest.flatspec.AnyFlatSpec
import org.scalatest.matchers.should.Matchers

/** The app's default render lock is the file `docker/scene-validator/run-render-window.sh` locks
  * on the host (menger#140): a sandboxed window and a `menger-app` run directly must contend
  * (SA-AD-16), which they cannot if they lock two different files. `test-containment.sh flags`
  * holds the wrapper to the same name. */
class RenderLockPathSuite extends AnyFlatSpec with Matchers:

  "MengerCLIOptions.renderLockPath" should "be in XDG_RUNTIME_DIR when it is set" in:
    MengerCLIOptions.renderLockPath(Some("/run/user/1000"), "/tmp", "lene") shouldBe
      "/run/user/1000/menger-render-lene.lock"

  it should "fall back to the temp directory when XDG_RUNTIME_DIR is not set" in:
    MengerCLIOptions.renderLockPath(None, "/tmp", "lene") shouldBe "/tmp/menger-render-lene.lock"

  it should "ignore an empty XDG_RUNTIME_DIR" in:
    MengerCLIOptions.renderLockPath(Some(""), "/tmp", "lene") shouldBe
      "/tmp/menger-render-lene.lock"

  "MengerCLIOptions.defaultRenderLockPath" should "be the path of this process's environment" in:
    val runtimeDir = sys.env.get("XDG_RUNTIME_DIR")
    val user = Option(System.getProperty("user.name")).filter(_.nonEmpty).getOrElse("unknown")
    MengerCLIOptions.defaultRenderLockPath shouldBe MengerCLIOptions.renderLockPath(
      runtimeDir, System.getProperty("java.io.tmpdir"), user
    )
