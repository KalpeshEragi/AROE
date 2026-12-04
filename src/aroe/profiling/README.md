# Question profiling

| File | Purpose |
| --- | --- |
| `__init__.py` | Marks the profiling package. |
| `intent.py` | Defines the supported complexity categories and the submission-deadline lookup rule. |
| `README.md` | Explains the profiler and its functions. |

`classify_intent()` matches a normalized task against explicit rules and returns a category, a reason, and the narrow lookup identifier when a full deadline question matches.
