# MCP Server Schemas

## nutrition-db
| Tool   | Parameters                   | Returns                |
|--------|-----------------------------|------------------------|
| lookup | `name: str`                 | `NutritionRecord`      |
| insert | `name: str`, `record: NutritionRecord` | `None` |

## vision-api
| Tool        | Parameters               | Returns      |
|-------------|--------------------------|--------------|
| detect_food | `image: bytes \| str`    | `List[str]`  |

## claude-llm
| Tool    | Parameters                         | Returns |
|---------|------------------------------------|---------|
| complete| `prompt: str`, `max_tokens: int`   | `str`   |
| stream  | `prompt: str`                      | `Iterator[str]` |