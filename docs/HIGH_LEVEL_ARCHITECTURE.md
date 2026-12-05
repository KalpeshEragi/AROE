# AROE implementation architecture

AROE builds one execution graph per request. All graphs share the deployment’s workers, memory, models, and tools. The first demonstration supports text, text PDFs, and audio. Each node records its dependencies, selected resource, decision reason, timing, and outcome.

| Module | Responsibility | Output consumed downstream |
| --- | --- | --- |
| 1. Observe resources | Refresh available RAM, VRAM, worker slots, model residency, and tool readiness. Timestamp observations and preserve stale or unknown status. | Shared snapshot for feasibility and dispatch. |
| 2. Accept inputs | Validate each item and retain the original under its run and item IDs. | Question and typed references to text, PDFs, or audio. |
| 3. Understand the request | Estimate intent and complexity. Extract coverage, output format, length and citation requirements. Evaluate tuned MiniLM, local Qwen and cloud Gemini on the same labeled queries. Gemini is the proposed initial classifier. | Structured requirements and candidate capabilities, with classifier provenance. |
| 4. Estimate workload | Profile source sizes and estimate each candidate call’s prompt tokens, expected output tokens, and generation cap. Recount assembled prompts as evidence arrives. | Per-call estimates, route total expected tokens, and largest reserved context. |
| 5. Check feasibility | Compare allowed tools, context limits, worker capacity, memory including KV cache, and model residency. Compare waiting for a resident model with loading or switching to another. | Feasible candidates with estimated queue, switch/load and execution times, plus reasons for rejected candidates. |
| 6. Generate the plan | Choose capabilities, model and device per node. Use Module 4 and 5 again when a candidate graph changes the workload. | A typed dependency graph with selected routes, alternatives, and decision reasons for the UI. |
| 7. Execute and adapt | Dispatch ready nodes after an atomic capacity check and reservation. Apply deadlines and queue aging. Release reservations after execution. Verify evidence, retry, escalate, or stop within budget. | Answer, partial answer, or failure with a trace of actual execution and graph revisions. |

A priority change affects queued work. Running calls retain their reservations until completion or confirmed cancellation. Replanning preserves completed results whose inputs and settings still match. A missing clause can trigger broader retrieval. Contradictory reasoning with sufficient evidence can trigger a stronger model. Record the triggering check and remaining budget.

See the [execution plan](EXECUTION_PLAN.md) and [technology stack](TECH_STACK.md).
