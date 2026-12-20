"""Declared TPC-H subset on the ORM, with plain-Python references for correctness.

Q1 omits sum_charge (needs a three-way product; the engine has no expressions).
Revenue terms use SUM(p) - SUM(p*d), which equals SUM(p*(1-d)).
"""

from collections import defaultdict

from query.catalog import Catalog
from query.engine import QueryEngine
from query.memory_table import MemoryTable
from query.orm import ORM

Q1_DATE = 19980902
Q3_SEGMENT, Q3_DATE = "BUILDING", 19950315
Q6_FROM, Q6_TO = 19940101, 19950101


def q1(orm):
    rows = (orm.table("lineitem").filter("l_shipdate", "<=", Q1_DATE)
            .group_by("l_returnflag", "l_linestatus")
            .aggregate(("sum", "l_quantity", "sum_qty"), ("sum", "l_extendedprice", "sum_base"),
                       ("sum_product", ("l_extendedprice", "l_discount"), "sum_pd"),
                       ("avg", "l_quantity", "avg_qty"), ("avg", "l_extendedprice", "avg_price"),
                       ("avg", "l_discount", "avg_disc"), ("count", "*", "count_order")))
    return [(f, s, qty, base, base - pd, aq, ap, ad, n) for f, s, qty, base, pd, aq, ap, ad, n in rows]


def q3(orm, engine):
    customer = MemoryTable(("c_custkey", "c_mktsegment"),
                           orm.table("customer").filter("c_mktsegment", "==", Q3_SEGMENT).all())
    orders = MemoryTable(("o_orderkey", "o_custkey", "o_orderdate", "o_shippriority"),
                         orm.table("orders").filter("o_orderdate", "<", Q3_DATE).all())
    lineitem = MemoryTable(("l_orderkey", "l_extendedprice", "l_discount"),
                           orm.table("lineitem").filter("l_shipdate", ">", Q3_DATE)
                           .select("l_orderkey", "l_extendedprice", "l_discount").all())
    scratch = Catalog()
    for name, table in (("c", customer), ("o", orders), ("l", lineitem)):
        scratch.register_table(name, table)
    joiner = QueryEngine(scratch)
    co = MemoryTable(customer.columns + orders.columns, joiner.join("c", "o", "c_custkey", "o_custkey", "hash"))
    scratch.register_table("co", co)
    col = MemoryTable(co.columns + lineitem.columns, joiner.join("co", "l", "o_orderkey", "l_orderkey", "hash"))
    scratch.register_table("col", col)
    rows = (ORM(joiner).table("col").group_by("l_orderkey", "o_orderdate", "o_shippriority")
            .aggregate(("sum", "l_extendedprice", "base"),
                       ("sum_product", ("l_extendedprice", "l_discount"), "pd")))
    result = [(key, base - pd, day, prio) for key, day, prio, base, pd in rows]
    return sorted(result, key=lambda r: (-r[1], r[2]))[:10]


def q6(orm):
    return (orm.table("lineitem").filter("l_shipdate", ">=", Q6_FROM).filter("l_shipdate", "<", Q6_TO)
            .filter("l_discount", ">=", 0.05).filter("l_discount", "<=", 0.07)
            .filter("l_quantity", "<", 24).sum_product("l_extendedprice", "l_discount"))


def reference_q1(tables):
    groups = defaultdict(list)
    for row in tables["lineitem"][1]:
        if row[7] <= Q1_DATE:
            groups[(row[5], row[6])].append(row)
    out = []
    for (flag, status), rows in sorted(groups.items()):
        n = len(rows)
        base = sum(r[2] for r in rows)
        out.append((flag, status, sum(r[1] for r in rows), base,
                    base - sum(r[2] * r[3] for r in rows), sum(r[1] for r in rows) / n,
                    base / n, sum(r[3] for r in rows) / n, n))
    return out


def reference_q3(tables):
    custs = {c for c, seg in tables["customer"][1] if seg == Q3_SEGMENT}
    orders = {o[0]: o for o in tables["orders"][1] if o[1] in custs and o[2] < Q3_DATE}
    base, pd = defaultdict(float), defaultdict(float)
    for row in tables["lineitem"][1]:
        if row[0] in orders and row[7] > Q3_DATE:
            base[row[0]] += row[2]
            pd[row[0]] += row[2] * row[3]
    result = [(k, base[k] - pd[k], orders[k][2], orders[k][3]) for k in base]
    return sorted(result, key=lambda r: (-r[1], r[2]))[:10]


def reference_q6(tables):
    return sum(r[2] * r[3] for r in tables["lineitem"][1]
               if Q6_FROM <= r[7] < Q6_TO and 0.05 <= r[3] <= 0.07 and r[1] < 24)
