# Question profiling

| File | Purpose |
| --- | --- |
| `__init__.py` | Exposes `profile_question()` and `QuestionProfile` to callers. |
| `intent.py` | Defines the supported complexity categories and the submission-deadline lookup rule. |
| `preferences.py` | Extracts explicit answer length, format, and citation instructions. |
| `question.py` | Combines the classification and response preferences into one typed profile. |
| `README.md` | Explains the profiler and its functions. |

| Function | What it does |
| --- | --- |
| `profile_question()` | Takes the original question and returns the profile that the planner can read. |
| `extract_preferences()` | Separates recognized response clauses from the task. |
| `parse_instruction()` | Applies one supported clause while preserving the other preferences. If a preference is repeated, the last recognized instruction wins. |
| `classify_intent()` | Returns a category, a reason, and a lookup identifier when the whole task matches a supported deadline question. |
| `is_conditional_question()` | Looks for applicability or eligibility language in supported yes-or-no questions. |

Recognized output instructions can be separate sentences or clauses. An explicit count preserves its unit and qualifier. Otherwise the default estimate is short for a direct lookup, long for synthesis, and medium for conditional or unknown questions. The buckets are estimates for planning. A citation preference of `None` means the question gave no recognized citation instruction.

## Try it

From the repository root, use your installed project environment or set `PYTHONPATH` to `src` in the current PowerShell window.

```powershell
$env:PYTHONPATH = "src"
@'
from aroe.profiling import profile_question

for question in (
    "What's the submission deadline? Answer in two sentences. Cite the relevant pages.",
    "Does the amendment extend the deadline for final-year teams?",
    "List every deadline, including extensions and exceptions.",
    "Can you help me?",
):
    print(profile_question(question))
'@ | python -
```

Expect `direct_lookup` with a `submission_deadline` match, two sentences, and citations on the first example. Expect `conditional_reasoning`, `evidence_synthesis`, and `unknown` on the next three, each without a narrow match. Try adding `Answer in bullet points.` to the first question to check the format field.

To profile a question accepted by Module 2, pass `store.load_manifest(run_id).question` to `profile_question()`. The profiler works from text alone. The lookup identifier is one input to Module 4's retrieval-threshold check.
