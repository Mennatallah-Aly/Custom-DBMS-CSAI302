"""Time the declared TPC-H subset (Q1, Q3, Q6) on both storage layouts.

Run: python -m benchmarks.tpch.bench_tpch --scale 10 --runs 5
"""

import argparse
import json
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory

from benchmarks.charts import bar_chart
from benchmarks.protocol import environment, summary, timed, write_csv
from benchmarks.tpch import queries
from benchmarks.tpch.generate import generate
from query.catalog import Catalog
from query.engine import QueryEngine
from query.orm import ORM
from storage.layouts import ColumnLayout, RowLayout


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scale", type=float, default=10.0)
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--seed", type=int, default=302)
    parser.add_argument("--output", type=Path, default=Path("benchmark_results/m3"))
    args = parser.parse_args()
    tables = generate(args.scale, args.seed)
    expected = {"Q1": queries.reference_q1(tables), "Q3": queries.reference_q3(tables),
                "Q6": queries.reference_q6(tables)}
    raw, rows = [], []
    with TemporaryDirectory() as temp:
        for layout in (RowLayout, ColumnLayout):
            stack, catalog = ExitStack(), Catalog()
            for name, (columns, data) in tables.items():
                store = stack.enter_context(layout(Path(temp) / f"{layout.__name__}_{name}.db", columns))
                for row in data:
                    store.insert(row)
                catalog.register_table(name, store)
            engine = QueryEngine(catalog)
            orm = ORM(engine)
            runs = {"Q1": lambda: queries.q1(orm), "Q3": lambda: queries.q3(orm, engine),
                    "Q6": lambda: queries.q6(orm)}
            for query, function in runs.items():
                result, times = timed(function, args.runs)
                if query == "Q6":
                    correct = abs(result - expected[query]) <= 1e-6 * max(1.0, abs(expected[query]))
                else:
                    correct = len(result) == len(expected[query])
                raw += [{"layout": layout.__name__, "query": query, "run": i + 1, "ms": t}
                        for i, t in enumerate(times)]
                rows.append({"layout": layout.__name__, "query": query, "correct": correct,
                             "rows": len(tables["lineitem"][1]), **summary(times)})
            stack.close()
    args.output.mkdir(parents=True, exist_ok=True)
    write_csv(args.output / "tpch_raw.csv", raw)
    write_csv(args.output / "tpch_summary.csv", rows)
    (args.output / "tpch_environment.json").write_text(
        json.dumps(environment(args.seed, f"tpch-style scale={args.scale}"), indent=2))
    bar_chart(args.output / "tpch_latency.svg", "TPC-H subset latency", "ms",
              [(f"{r['layout']} {r['query']}", r["mean_ms"], r["sd_ms"]) for r in rows])
    for row in rows:
        print(row)


if __name__ == "__main__":
    main()
