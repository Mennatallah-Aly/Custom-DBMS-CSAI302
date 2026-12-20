"""Warehouse domain (placeholder until the team names its declared domain): seeded data + loader.

Swap this module to change domain; nothing else depends on its contents beyond SCHEMA/INDEXES.
"""

import random

SCHEMA = {
    "warehouse": ("id", "city"),
    "product": ("id", "name", "category", "description", "price"),
    "stock": ("product_id", "warehouse_id", "qty"),
    "shipment": ("id", "product_id", "warehouse_id", "qty", "status", "day"),
}
INDEXES = {"product": ("category",), "stock": ("product_id",), "shipment": ("status",)}
EMBED_COLUMN = ("product", "description")

CITIES = ("Cairo", "Giza", "Alexandria", "Mansoura", "Tanta", "Aswan", "Luxor", "Suez", "Ismailia", "Zagazig")
STATUSES = ("pending", "shipped", "delivered", "returned")
COLORS = ("black", "red", "blue", "green", "grey", "white", "orange", "navy")
EXTRAS = ("Easy to clean.", "Comes with a two-year warranty.", "Great as a gift.", "Folds flat for storage.",
          "Made from recycled materials.", "Popular with families.", "Designed for daily use.", "")
VOCAB = {
    "outdoor": (("tent", "backpack", "rain jacket", "sleeping bag"), ("waterproof", "lightweight", "insulated"),
                "for hiking, camping and rainy weather"),
    "kitchen": (("frying pan", "knife set", "blender", "kettle"), ("non-stick", "stainless steel", "electric"),
                "for cooking and preparing meals at home"),
    "electronics": (("headphones", "charger", "speaker", "tablet"), ("wireless", "bluetooth", "fast-charging"),
                    "with long battery life for music and calls"),
    "office": (("desk lamp", "notebook", "stapler", "office chair"), ("ergonomic", "adjustable", "compact"),
               "for working and studying at a desk"),
    "toys": (("puzzle", "building blocks", "doll", "board game"), ("colorful", "educational", "wooden"),
             "for children to play and learn"),
    "garden": (("hose", "shovel", "plant pots", "seed kit"), ("durable", "flexible", "organic"),
               "for growing plants and flowers outdoors"),
    "sports": (("football", "yoga mat", "dumbbells", "running shoes"), ("breathable", "non-slip", "professional"),
               "for training, fitness and the gym"),
    "tools": (("drill", "screwdriver set", "toolbox", "tape measure"), ("cordless", "heavy-duty", "precision"),
              "for home repairs and building projects"),
}


def generate(n_products: int, seed: int = 302) -> dict[str, list[tuple]]:
    rng = random.Random(seed)
    warehouses = [(i, city) for i, city in enumerate(CITIES, start=1)]
    products, stock, shipments = [], [], []
    for pid in range(1, n_products + 1):
        category = rng.choice(sorted(VOCAB))
        nouns, adjectives, purpose = VOCAB[category]
        noun, adjective = rng.choice(nouns), rng.choice(adjectives)
        color = rng.choice(COLORS)
        description = f"A {adjective} {color} {noun} {purpose}. {rng.choice(EXTRAS)}".strip()
        products.append((pid, f"{adjective} {noun} #{pid}", category, description, round(rng.uniform(5, 500), 2)))
        for wid in rng.sample(range(1, len(CITIES) + 1), 3):
            stock.append((pid, wid, rng.randint(0, 200)))
        for _ in range(2):
            shipments.append((len(shipments) + 1, pid, rng.randint(1, len(CITIES)), rng.randint(1, 20),
                              rng.choice(STATUSES), rng.randint(1, 365)))
    return {"warehouse": warehouses, "product": products, "stock": stock, "shipment": shipments}


def load(idb, data: dict[str, list[tuple]], batch: int = 500, table_options: dict | None = None) -> None:
    """Create the domain tables (with their indexes) and insert `data` in transactions of `batch` rows."""
    for table, columns in SCHEMA.items():
        options = (table_options or {}).get(table, {})
        idb.create_table(table, columns, index_on=INDEXES.get(table, ()), **options)
        insert_rows(idb, table, data[table], batch)


def insert_rows(idb, table: str, rows: list[tuple], batch: int = 500) -> None:
    """Insert `rows` in transactions of `batch` rows."""
    for start in range(0, len(rows), batch):
        with idb.transaction() as tx:
            for row in rows[start:start + batch]:
                tx.insert(table, row)
