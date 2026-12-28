# DETENTE

Code for *Disagree to Agree: Co-Evolving Semantic Layers and Memories for Data Agents with
Conflicting Goals*.

Data agents of different teams read the definitions of a shared semantic layer and keep their own
recipes in private memories. Their goals conflict: they give one word several meanings, need
different levels of detail, or want to hide what others need. DETENTE lets the layer and the
memories evolve together. In every round, an integer program proposes the cheapest layers that
agree with everything learned so far. Every agent then reaches its goal with a tested recipe or
refutes the proposal with a pair, i.e., two small databases that look the same through the layer
but need different answers. The worth of the pairs guides counter-offers, and the total cost
decides which definitions are shared, which coexist, and which goals are relaxed.

## Install

```bash
uv sync
uv run pytest -q
```

## Data

The repository has no data. A problem is described by a schema with its constraints, today's rows,
the goals with their reference queries, the levels, and the prices. The running example of the
paper is in `detente/example.py`; random legal databases for the tests are drawn from the domains
of the columns with a fixed seed.

## Use

```python
from detente import Detente, Settings
from detente.example import scripted_agents, shop_problem

problem = shop_problem()
outcome = Detente(problem, scripted_agents(), settings=Settings(random_databases=20)).run()

print(outcome.in_use.cost, sorted(outcome.in_use.placement))  # the layers in use at the end
print(outcome.in_use.recipes["Marketing"].program)  # what Marketing remembers
print(outcome.lower)  # no recipes over this catalog cost less
```

This takes about half a minute on a laptop and ends at a cost of 17, down from 31. The search is random,
so other seeds may need more rounds than the default of eight. The agents of the example follow
a script. For a language model, pass a function that sends a prompt and returns the text with
its number of tokens:

```python
from detente import LanguageModelAgent, LanguageModelPlanner, Reply


def complete(prompt: str) -> Reply:
    text, tokens = ...  # call any model here
    return Reply(text, tokens)


agents = {goal.name: LanguageModelAgent(problem.schema, complete) for goal in problem.needs}
planner = LanguageModelPlanner(problem.schema, complete)  # plans for goals with disclosed=True
outcome = Detente(problem, agents, planner).run()
```

## Layout

```
detente/
  model/               databases, definitions, recipes, goals, levels, and prices (Section 3)
    database.py        legal databases, and the answers of queries on them
    answers.py         distances between answers, and the least error of two right answers
    definitions.py     definitions of a layer and recipes of agents
    goals.py           needing and protecting goals with their degrees and losses
    problem.py         levels, prices, and the layers in use today
    sums.py            linear descriptions of goals and definitions that are sums
  evidence/            what agents can prove or test (Sections 4.2 and 4.3)
    facts.py           pairs, leaks and doubts, and the facts that follow from them
    recipes.py         tests of recipes on today's data, random databases, and pairs
    edits.py           random legal databases and small edits
    search.py          best-first search for pairs, and their sharpening
    sums.py            linear programs that settle questions about sums
    protection.py      checks of protecting goals
  programs/            the integer programs (Section 4.3)
    bounds.py          Lower and Target
    release.py         Upper
    worth.py           net worth of definitions, and shares of the cost
    linear.py          builder for linear and integer programs
  negotiation/         the loop (Algorithm 1, Sections 4.2, 4.4 and 4.5)
    agents.py          what the loop asks of agents, and what it shows them
    answers.py         reach or refute
    memory.py          memories of all agents
    loop.py            rounds, complete plans, counter-offers, and releases
    switching.py       checks before a switch, and upkeep of memories after changes
    language_model.py  agents and a planner that ask a language model for SQL
  example.py           the running example of the paper
```

## Scope

- Goals and definitions are SQL queries that DuckDB runs. A recipe is SQL, too, or a Python
  function over the answers that its agent sees.
- Recipes over sums of amounts with finite bounds are proved correct by linear programs. All others are tested on today's data,
  random legal databases, and all stored pairs. The equivalence prover and the bounded checker
  that the paper mentions are external tools and not included.
- The search for pairs edits tables. The edits that the paper leaves to the agent for general code
  are not included.
- What an audience knows besides the layer, such as copies of earlier answers, has to be listed in
  `ProtectingGoal.known`.
- Generated queries run in DuckDB without access to files. This is no sandbox for Python code.

## License

MIT. See [LICENSE](LICENSE).
