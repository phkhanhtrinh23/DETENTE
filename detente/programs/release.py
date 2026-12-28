"""`Upper` finds the cheapest layers for which recipes are known."""

from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, replace

from detente.evidence.facts import SafeView
from detente.evidence.recipes import CheckedRecipe
from detente.model import Definition, Placement, Problem, Recipe
from detente.programs.bounds import TIME_LIMIT, add_placement
from detente.programs.linear import LinearProgram


@dataclass(frozen=True)
class Release:
    """Layers with a recipe for every needing goal that is not given up."""

    placement: Placement
    degrees: Mapping[str, int]
    recipes: Mapping[str, Recipe]
    cost: float

    def with_recipes_of(self, goals: Collection[str]) -> "Release":
        """A copy that can be shown to the owners of some goals, without the recipes of others."""
        return replace(self, recipes={name: r for name, r in self.recipes.items() if name in goals})


def upper_bound(
    problem: Problem,
    catalog: Mapping[str, Definition],
    options: Sequence[CheckedRecipe],
    safe: Sequence[SafeView],
    without: Collection[str] = (),
) -> Release:
    """The cheapest layers that serve every goal by a known recipe or give it up.

    A protecting goal is kept only if its audience sees nothing beyond a view that was shown to
    be safe. Definitions in `without` are not used.
    """
    offered = {name: d for name, d in catalog.items() if name not in without}
    usable = [o for o in options if o.recipe.reads <= offered.keys()]
    program = LinearProgram()
    add_placement(program, problem, offered)
    for goal in problem.needs:
        _serve(program, problem, goal, usable)
    for goal in problem.protections:
        _protect(program, problem, goal, safe, offered)
    chosen, _ = program.solve_whole(TIME_LIMIT)
    return _read(problem, catalog, usable, safe, chosen)


def _serve(program: LinearProgram, problem: Problem, goal, options: Sequence[CheckedRecipe]) -> None:
    program.variable(("give up", goal.name), goal.degrees[-1].loss)
    choices = [(("give up", goal.name), 1)]
    for k, option in enumerate(options):
        if option.recipe.goal != goal.name or option.degree == goal.given_up:
            continue
        use = ("use", k)
        program.variable(use, _recipe_cost(problem, option.recipe) + goal.degrees[option.degree].loss)
        choices.append((use, 1))
        for name in option.recipe.reads:
            shown = [(("offer", name, level), 1) for level in problem.levels_of(goal)]
            program.at_least([*shown, (use, -1)], 0)
    program.at_least(choices, 1)


def _protect(
    program: LinearProgram, problem: Problem, goal, safe: Sequence[SafeView], offered: Collection[str]
) -> None:
    program.variable(("give up", goal.name), goal.degrees[-1].loss)
    choices = [(("give up", goal.name), 1)]
    for k, view in enumerate(safe):
        if view.goal != goal.name:
            continue
        keep = ("keep", k)
        program.variable(keep, goal.degrees[view.degree].loss)
        choices.append((keep, 1))
        for name in offered:
            if name not in view.definitions:
                for level in problem.levels_of(goal):
                    program.at_least([(keep, -1), (("offer", name, level), -1)], -1)
    program.at_least(choices, 1)


def _recipe_cost(problem: Problem, recipe: Recipe) -> float:
    return round(problem.prices.recipe(recipe), 2)  # in cents, so that a least cost exists


def _read(
    problem: Problem,
    catalog: Mapping[str, Definition],
    options: Sequence[CheckedRecipe],
    safe: Sequence[SafeView],
    chosen: set,
) -> Release:
    used = [options[name[1]] for name in chosen if name[0] == "use"]
    placement = frozenset(name[1:] for name in chosen if name[0] == "offer")
    degrees = {g.name: g.given_up for g in (*problem.needs, *problem.protections)}
    recipes = {}
    for option in used:
        degrees[option.recipe.goal] = option.degree
        recipes[option.recipe.goal] = option.recipe
    for name in chosen:
        if name[0] == "keep":
            degrees[safe[name[1]].goal] = safe[name[1]].degree
    return Release(placement, degrees, recipes, cost(problem, catalog, placement, degrees, recipes))


def cost(
    problem: Problem,
    catalog: Mapping[str, Definition],
    placement: Placement,
    degrees: Mapping[str, int],
    recipes: Mapping[str, Recipe],
) -> float:
    """The total cost: prices of definitions and recipes, and losses of relaxed goals."""
    refresh = sum(problem.prices.refresh(catalog[name]) for name in {name for name, _ in placement})
    offers = sum(problem.prices.offer(catalog[name], level) for name, level in placement)
    losses = sum(g.degrees[degrees[g.name]].loss for g in (*problem.needs, *problem.protections))
    return refresh + offers + sum(_recipe_cost(problem, r) for r in recipes.values()) + losses
