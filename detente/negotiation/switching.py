"""Releases side by side with the recipes in use, and upkeep of memories after changes."""

from detente.evidence.facts import Doubt
from detente.evidence.search import PairSearch
from detente.model import Database, Definition
from detente.negotiation.memory import Memories
from detente.programs import Release


def failures(memories: Memories, release: Release) -> list[tuple[str, Database]]:
    """The recent days on which a new recipe exceeds its degree, one per goal."""
    found = []
    for goal in memories.problem.needs:
        recipe = release.recipes.get(goal.name)
        if recipe is None:
            continue
        for day in memories.problem.recent_days:
            if memories.tests.degree_on(goal, recipe, memories.catalog, day) > release.degrees[goal.name]:
                found.append((goal.name, day))
                break
    return found


def reopen(
    memories: Memories,
    search: PairSearch,
    answered: set[tuple[str, frozenset[str], int]],
    goal: str,
    day: Database,
    seed: tuple,
) -> None:
    """Adds a failed day to the tests, and settles again what the failed recipe had answered."""
    memories.add_day(goal, day)
    need = memories.problem.need(goal)
    for name, seen, degree in sorted(answered, key=repr):
        if name != goal or memories.reaches(goal, seen, degree):
            continue
        visible = [memories.catalog[o] for o in sorted(seen)]
        pair = search.refute(need, visible, degree, seed, thorough=True, failed_on=day)
        if pair:
            memories.add_pair(search.sharpen_pair(need, pair, memories.catalog, seed))
        else:
            memories.add_verdict(Doubt(goal, seen, degree, protecting=False))


def definition_changed(memories: Memories, definition: Definition) -> list[str]:
    """Replaces a definition of the same name, and returns the goals that lost a recipe by it.

    Only recipes that read the definition are tested again, and pairs are kept, since their
    facts are computed anew. Leaks and safe views that contain the definition have to be shown
    again. No step needs a language model; only the agents of the returned goals do.
    """
    name = definition.name
    before = [r for r in memories.recipes if name in r.recipe.reads]
    memories.catalog[name] = definition
    for goal in {r.recipe.goal for r in before}:
        memories.retest(goal, reading=name)
    memories.leaks = {leak for leak in memories.leaks if name not in leak.definitions}
    memories.safe = [view for view in memories.safe if name not in view.definitions]
    memories.doubts = {d for d in memories.doubts if name not in d.seen}
    return sorted({r.recipe.goal for r in before if r not in memories.recipes})


def language_model_changed(memories: Memories) -> None:
    """Deletes the doubts. Pairs and recipes do not depend on the language model."""
    memories.doubts.clear()
