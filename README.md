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
from detente.trace import paper_trace

outcome = paper_trace()
for r in outcome.rounds:
    print(r.number, r.offers, r.lower, r.upper)
print(outcome.in_use.cost)
```

Figure 1 uses Case A today (Ann 100/75, Bob 60/10, Cy 50/0). Case B changes Ann to
70/45. Both have net revenue 125. Case B demonstrates information insufficiency for
Marketing. Its total refunds of 55 and Ann's bucket starting at 40 imply a midpoint
error of at most 7.5, below Privacy's threshold of 10. The protection witness for A
instead changes Ann and Bob's refunds from 75 and 10 to 46 and 39.

The Table 3 replay uses hand-picked pairs, definition-only offers and a preference for
domain levels among equally cheap feasible targets. It solves each round and yields
lower bounds 0, 4, 12, 17 and upper costs 31, 31, 31, 17. For ordinary randomized
search use `Detente(shop_problem(), scripted_agents()).run()` with the imports below.
The eight-round search can finish with a higher cost and an open gap. SQL observations preserve doubles including signed zero,
and decimals are exact fractions. Round and final checks stop on L > U + 1e-9.

### Reference SQL Promotion

Run `uv run python -m detente.baseline` for a JSON comparison with scripted DETENTE.
Both use the same shop prices, tests, hand-picked evidence, Upper and release rules.
Each disclosed needing goal supplies a candidate view and a direct read recipe.
The optimizer can select virtual or stored copies. Set prices using
`Definition.materialized` and recipe reads to model refresh and execution costs.
Both modes use temporary tables for validation. The shop charges the same for either.

| Goals disclosed | Method | Best candidate | Cost in use |
|---|---|---:|---:|
| None | Scripted DETENTE | 17 | 17 |
| None | Reference SQL Promotion | 31 | 31 |
| All | Scripted DETENTE | 17 | 17 |
| All | Reference SQL Promotion | 30 | 31 |

The minimum saving to switch is 2. Neither method here calls a model. These are
example costs only. The full benchmark and equal-token comparisons remain pending.

### Language models

Recipe and counter-offer prompts include the owner's approved SQL. Planning prompts
include the references of disclosed goals. This evaluates rewriting with access to
reference programs. The shop defaults to no disclosure.

```python
from detente import Detente, LanguageModelAgent, LanguageModelPlanner, Reply
from detente.example import scripted_agents, shop_problem

problem = shop_problem()

def count_tokens(prompt: str) -> int:
    return provider.count_input(prompt)  # include the full request template

def complete(prompt: str, max_output_tokens: int) -> Reply:
    result = provider.generate(prompt, max_output_tokens=max_output_tokens)
    return Reply(result.text, result.input_tokens, result.output_tokens)

agents = {g.name: LanguageModelAgent(problem.schema, complete, count_tokens) for g in problem.needs}
planner = LanguageModelPlanner(problem.schema, complete, count_tokens)
outcome = Detente(problem, agents, planner).run()
print(outcome.token_report())
```

Supply a provider adapter with an exact or conservative input count, a hard output cap
including reasoning, accurate usage and no hidden retries. Each agent has 24,000 tokens
across eight rounds by default. The planner divides each call equally among disclosed
needing agents, assigning remainder tokens in name order. The smallest remaining
balance limits the call. A malformed response can trigger one separately charged retry.
A provider that exceeds either reservation has its reply rejected and its actual usage
recorded. Provider-side spending cannot be undone. Exclude runs with rejected calls,
unknown usage or overshoot from fair comparisons.

Use fresh clients per method, group and seed. Save `token_report()` with those identifiers
for every run, including repeats. It records per-call input, output, cap, operation,
attempt and agent charges, plus group totals and per-agent overshoot. Sum group totals
across repeats once, since planner charges are already included.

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
  trace.py             deterministic Table 3 replay
  baseline.py          Reference SQL Promotion and shop comparison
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
