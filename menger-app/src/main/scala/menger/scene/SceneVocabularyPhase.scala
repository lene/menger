package menger.scene

import dotty.tools.dotc.ast.tpd
import dotty.tools.dotc.ast.untpd.ImportSelector
import dotty.tools.dotc.core.Constants.ClazzTag
import dotty.tools.dotc.core.Contexts.Context
import dotty.tools.dotc.core.Contexts.ctx
import dotty.tools.dotc.core.Flags
import dotty.tools.dotc.core.Phases.Phase
import dotty.tools.dotc.core.Symbols.Symbol
import dotty.tools.dotc.report
import dotty.tools.dotc.util.SourcePosition

/** A compiler phase right after the typer that reports every symbol a scene references outside
  * [[ScenePolicy]], as a compile error with its line. It reads the typed tree, where each name is
  * already resolved to the symbol the compiler picked, so the agent's text check (which can only
  * list spellings it knows) has nothing to evade: renamed imports, exports, aliases, givens,
  * splices and member calls all lead to the symbol they name (menger#135). Symbols the scene
  * itself defines are its own and pass.
  *
  * Skipped by the compiler when the typer reported errors: there is no complete typed tree then. */
final class SceneVocabularyPhase extends Phase:
  override def phaseName: String = SceneVocabularyPhase.Name

  override def description: String = "reject symbols outside the scene vocabulary"

  override def run(using Context): Unit =
    SceneVocabularyPhase.violations(ctx.compilationUnit.tpdTree).foreach: violation =>
      report.error(violation.message, violation.position)

object SceneVocabularyPhase:
  val Name = "sceneVocabulary"

  final case class Violation(symbolName: String, position: SourcePosition):
    def message: String = s"${readable(symbolName)} is not allowed in a scene. " +
      ScenePolicy.Description

  /** The compiler's own `<special-ops>.throw` is a `throw`. */
  private def readable(symbolName: String): String = symbolName.stripPrefix("<special-ops>.")

  /** Each distinct symbol once per line, in source order. */
  def violations(tree: tpd.Tree)(using Context): List[Violation] =
    References(Vector.empty, tree).toList.distinctBy(v => (v.position.line, v.symbolName))

  private object References extends tpd.TreeAccumulator[Vector[Violation]]:

    def apply(found: Vector[Violation], tree: tpd.Tree)(using Context): Vector[Violation] =
      tree match
        case imported: tpd.Import =>
          foldOver(found ++ importedViolations(imported.expr, imported.selectors), tree)
        case exported: tpd.Export =>
          foldOver(found ++ importedViolations(exported.expr, exported.selectors), tree)
        case select: tpd.Select =>
          val own = violationOf(select.symbol, select)
          if own.isEmpty || !isStablePath(select.qualifier) then
            foldOver(found ++ own, tree)
          else found ++ own
        case ident: tpd.Ident => found ++ violationOf(ident.symbol, ident)
        case inlined: tpd.Inlined => apply(foldOver(found, tree), inlined.call)
        case call: tpd.Apply if call.fun.symbol.exists
            && nameOf(call.fun.symbol) == ClassTagFactory =>
          call.args.foldLeft(apply(found, call.fun))(classTagArgument)
        case literal: tpd.Literal if literal.const.tag == ClazzTag =>
          found :+ Violation(ClassOf, literal.sourcePos)
        case _ => foldOver(found, tree)

    /** An implicit `ClassTag` is summoned as `ClassTag(classOf[T])`: the `classOf` is the
      * compiler's, and only the class it names has to be one a scene may use. */
    private def classTagArgument(found: Vector[Violation], argument: tpd.Tree)(
      using Context
    ): Vector[Violation] =
      argument match
        case literal: tpd.Literal if literal.const.tag == ClazzTag =>
          val named = nameOf(literal.const.typeValue.classSymbol)
          found ++ Option.when(!ScenePolicy.isAllowed(named))(Violation(named, literal.sourcePos))
        case other => apply(found, other)

    private def isStablePath(qualifier: tpd.Tree)(using Context): Boolean =
      qualifier.symbol.is(Flags.Package) || qualifier.symbol.is(Flags.Module)

    private def violationOf(symbol: Symbol, tree: tpd.Tree)(using Context): Option[Violation] =
      if symbol.exists && !symbol.is(Flags.Package) && !symbol.isDefinedInCurrentRun then
        Some(nameOf(symbol)).filterNot(ScenePolicy.isAllowed).map(Violation(_, tree.sourcePos))
      else None

    /** `import a.b.C`, `import a.b.*` and `export a.b.c as d`: the names an import brings in
      * are checked even when nothing uses them, as are those of a wildcard (the package). */
    private def importedViolations(expr: tpd.Tree, selectors: List[ImportSelector])(
      using Context
    ): Vector[Violation] =
      val owner = expr.symbol
      if !owner.exists || owner.isDefinedInCurrentRun then Vector.empty
      else
        val ownerName = nameOf(owner)
        val imported =
          if selectors.exists(s => s.isWildcard || s.isGiven) then List(ownerName)
          else Nil
        val named = selectors.filterNot(s => s.isWildcard || s.isGiven)
          .map(s => s"$ownerName.${s.name}")
        (imported ++ named).filterNot(ScenePolicy.isAllowed)
          .map(Violation(_, expr.sourcePos)).toVector

    private def nameOf(symbol: Symbol)(using Context): String =
      symbol.fullName.toString.replace("$.", ".").stripSuffix("$")

    private val ClassOf = "scala.Predef.classOf"
    private val ClassTagFactory = "scala.reflect.ClassTag.apply"
