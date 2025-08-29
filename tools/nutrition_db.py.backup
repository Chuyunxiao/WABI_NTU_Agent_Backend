"""
In-memory nutrition database wrapper (Milestone 3).

This initial implementation keeps data in a plain ``dict`` so that
higher-level LangGraph nodes can rely on a side-effect-free API.
A real deployment may later swap this class for SQLite, DynamoDB,
or a REST client while preserving the public interface.

Example
-------
```python
from langgraph_app.tools import NutritionDB, NutritionRecord

db = NutritionDB()
db.store(
    NutritionRecord(food="apple", calories=52, protein=0.3, fat=0.2, carbs=14.0)
)

facts = db.lookup("apple")
print(facts)
```
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict, Optional


@dataclass(slots=True)
class NutritionRecord:
    """Macro-nutrient facts per 100 g."""

    food: str
    calories: float  # kcal
    protein: float   # g
    fat: float       # g
    carbs: float     # g


class NutritionDB:
    """Tiny nutrition lookup & persistence layer (not thread-safe)."""

    def __init__(self) -> None:
        self._db: Dict[str, NutritionRecord] = {}

    # ------------------------------------------------------------------ #
    # CRUD operations
    # ------------------------------------------------------------------ #
    def lookup(self, food: str) -> Optional[NutritionRecord]:
        """Return a record if present; case-insensitive key."""
        return self._db.get(food.lower())

    def store(self, record: NutritionRecord) -> None:
        """Insert or overwrite a nutrition entry keyed by *food*."""
        self._db[record.food.lower()] = record

    # ------------------------------------------------------------------ #
    # Convenience helpers
    # ------------------------------------------------------------------ #
    def upsert_from_dict(self, **kwargs) -> NutritionRecord:
        """Create a NutritionRecord from **kwargs and persist it."""
        record = NutritionRecord(**kwargs)  # type: ignore[arg-type]
        self.store(record)
        return record

    def as_dict(self) -> Dict[str, Dict]:
        """Return a deep-copy of the DB as a plain dict for JSON export."""
        return {k: asdict(v) for k, v in self._db.items()}


__all__: list[str] = ["NutritionDB", "NutritionRecord"]