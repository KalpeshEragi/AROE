# Execution plan

## Shared starting point

At commit `52a9477`, main includes resource snapshots, text/PDF intake, and an internal rules/configurable Ollama question profiler. The API stores accepted inputs. Audio intake, Gemini integration, token budgeting, answer execution and live graph traces require integration or verification. After the other contributor publishes Modules 1–3, pull their commit and reconcile these contracts before changing shared code.

## Implementation and acceptance

| Module | First implementation and acceptance check |
| --- | --- |
| 1 | Read a snapshot before submission. Exercise a telemetry failure and recovery. Check installed versus loaded models and probe each configured tool. |
| 2 | Reopen original text, PDF, and audio by run and item ID. Reject a malformed second upload without publishing a partial run. |
| 3 | Compare classifier accuracy, macro F1 and latency on held-out questions. For the service, check that explicit requirements survive classification, including all 20 items or 12 slides with final-slide citations. Record fallback on classifier failure. |
| 4 | Use page-tagged PDF text and timestamped transcripts. For retrieval, estimate from the evidence budget, then recount the assembled prompt. Estimate output from deliverable units and calibrate against observed generation. Sum prompt plus expected output across calls. Take the maximum prompt plus cap for individual context fit. |
| 5 | Replay a candidate against warm, cold, busy and insufficient-memory snapshots. Explain the wait-versus-switch choice. Track observed load, queue and inference time separately to refine estimates. |
| 6 | Generate and display the three graphs below through the same planner. Verify that tool selection depends on requested evidence and input type. |
| 7 | Execute each graph, record actual usage and verify supporting evidence. Trigger a missing-evidence retry and a bounded escalation. Inject a second request with a tighter deadline and record whether queued work moves or waits. |

## Demo and comparison

| Case | Inputs and expected behavior | Correctness check |
| --- | --- | --- |
| Simple | Ask for a fee explicitly stated in text. Use a direct answer call. | Correct amount and unit. |
| Medium | Ask for the submission deadline in a policy PDF. Retrieve evidence and cite the page. | Correct date and supporting page. |
| Complex | Ask whether an audio amendment changes the PDF deadline for final-year teams. Gather both sources, synthesize, and check applicability. | Correct date, eligible group, page and timestamp, or an explicit unresolved point when evidence is insufficient. |

Run a fixed strong-model pipeline and the adaptive pipeline on identical inputs and hardware. Give both access to PDF text and audio transcription. Specify the fixed context and overflow policy before measuring. Alternate paired trials, separate cold and warm runs, and include all preprocessing and verification time. Report rubric correctness, evidence coverage, median latency, calls, tokens, and priced usage where applicable. Record retries and failed runs. Use held-out variants alongside the three stage examples. Publish measured deltas after execution.
