"""Read the bundled declarative lexical rules without executing resource data."""
from importlib.resources import files
import json

LEXICAL_RULES = json.loads(
    files(__package__).joinpath("lexical_rules.json").read_text(encoding="utf-8")
)
