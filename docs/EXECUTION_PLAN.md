# Execution plan

Build and refine one AROE service. Each checkpoint adds a capability to the same application. Runtime dependencies and routing decisions are specified in the [architecture](HIGH_LEVEL_ARCHITECTURE.md). Environment checks belong in the [technology stack](TECH_STACK.md).

| Order | Implement | Verify through the normal entry point |
| --- | --- | --- |
| 1 | Set up FastAPI and application resource configuration. Accept a question and individually identifiable files through POST /runs. | Submit a question and two PDFs. Inspect the run ID and item metadata. Exercise a malformed input. |
| 2 | Connect the retriever and model runtime. Capture page references, usage and timings. Establish the fixed-pipeline baseline. | Obtain a real cited answer and save the input and configuration for replay. |
| 3 | Profile requests and build typed task graphs. Implement dependency readiness, context budgeting and candidate selection. | A rewrite, a deadline lookup and a policy comparison produce different graphs with reasons. |
| 4 | Add shared worker state, atomic admission, scheduling and execution events. | Submit three overlapping requests. Observe CPU retrieval overlapping GPU work and tasks queuing when combined reservations exceed capacity. |
| 5 | Implement evidence checks, graph revision, bounded escalation, partial recovery and stopping. | Missing applicability evidence widens one lookup. Reuse completed evidence. Exercise stronger-model escalation and a budget-limited partial result. |
| 6 | Connect the dashboard to actual run events. Implement worker-availability replanning. | After GPU selection, inject a labeled worker outage. Observe the scheduler choose and execute a feasible CPU fallback within budget. |
| 7 | Evaluate and prepare developer access. | Test authorization before public live use. Replay identical workloads and resource conditions through fixed and adaptive systems. |

## Demo sequence

Configure the application through the API, show its backend submitting a run, then submit three overlapping user requests. Inspect resource contention. Show both an evidence-driven graph revision and a resource-driven reassignment. Finish with measured baseline results.

## Acceptance evidence

Demonstrate at least three working computational components, dynamic routing, confidence estimates evaluated against labeled examples, cost and latency tracking, automatic escalation, and measured improvement against the fixed pipeline. Report correctness, per-user latency, total workload time and token usage together. Include monetary cost where pricing applies and report regressions alongside gains.

All checkpoints are planned. Update their status with a test, trace or benchmark when verified.
