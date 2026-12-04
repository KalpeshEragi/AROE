# Question profiling

| File | Purpose |
| --- | --- |
| `__init__.py` | Marks the profiling package. |
| `intent.py` | Defines the supported complexity categories and the submission-deadline lookup rule. |
| `preferences.py` | Extracts explicit answer length, format, and citation instructions. |
| `README.md` | Explains the profiler and its functions. |

`classify_intent()` matches a normalized task against explicit rules and returns a category, a reason, and the narrow lookup identifier when a full deadline question matches.

`extract_preferences()` separates recognized response clauses from the task. `parse_instruction()` applies one supported clause and preserves the other preferences. If a request repeats an instruction for the same preference, the last recognized instruction wins.
