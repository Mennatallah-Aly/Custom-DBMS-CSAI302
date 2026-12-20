"""Seeded TPC-H-style data for the declared subset Q1, Q3 and Q6 (not dbgen; same column semantics)."""

import random
from datetime import date, timedelta

SEGMENTS = ("AUTOMOBILE", "BUILDING", "FURNITURE", "HOUSEHOLD", "MACHINERY")
START, END = date(1992, 1, 1), date(1998, 8, 2)
CURRENT = 19950617  # TPC-H "current date" that splits returnflag/linestatus


def _int(day: date) -> int:
    return day.year * 10000 + day.month * 100 + day.day


def generate(scale: float = 1.0, seed: int = 302) -> dict[str, tuple[list[str], list[tuple]]]:
    """scale 1.0 = 150 customers, 1,500 orders, 6,000 lineitems."""
    rng = random.Random(seed)
    n_customers, n_orders = max(1, round(150 * scale)), max(1, round(1500 * scale))
    customers = [(key, rng.choice(SEGMENTS)) for key in range(1, n_customers + 1)]
    orders, lineitems = [], []
    span = (END - START).days
    for key in range(1, n_orders + 1):
        ordered = START + timedelta(days=rng.randrange(span))
        orders.append((key, rng.randint(1, n_customers), _int(ordered), 0))
        for _ in range(4):
            quantity = rng.randint(1, 50)
            shipdate = _int(ordered + timedelta(days=rng.randint(1, 121)))
            flag = rng.choice("RA") if shipdate <= CURRENT else "N"
            lineitems.append((
                key, quantity, round(quantity * rng.uniform(900, 2000), 2),
                rng.randint(0, 10) / 100, rng.randint(0, 8) / 100,
                flag, "F" if shipdate <= CURRENT else "O", shipdate,
            ))
    return {
        "customer": (["c_custkey", "c_mktsegment"], customers),
        "orders": (["o_orderkey", "o_custkey", "o_orderdate", "o_shippriority"], orders),
        "lineitem": (["l_orderkey", "l_quantity", "l_extendedprice", "l_discount", "l_tax",
                      "l_returnflag", "l_linestatus", "l_shipdate"], lineitems),
    }
