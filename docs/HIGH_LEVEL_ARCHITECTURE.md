# AROE high-level architecture

AROE is developer-facing infrastructure for adaptive AI inference. Developers configure resources per application. Each request has its own graph and shares scheduler capacity with other active runs.

## Architecture

User Input → Input Profiling → Pipeline Selection & Planning → Resource Management & Scheduling → Runtime Execution & Optimization → Output Processing & Response

## Phase 1 — User Input

**Objective.** Identify each input and pass a standardized representation to Input Profiling with minimal overhead.

**Input and output contract.** Treat a request as a collection of input items. For each item, pass its detected category and format when available, lightweight metadata, and access to the original input. The contract supports multiple inputs in the same request, including mixed categories. Field names and error payloads remain implementation details.

| Category | Examples | Lightweight metadata |
| --- | --- | --- |
| Text | Direct text or strings | Character and byte counts |
| Image | Image files | Format, byte size, dimensions |
| Audio | Audio files | Format, byte size, duration, sample rate |
| Video | Video files | Format, byte size, resolution, duration, frame rate |
| Document | PDF, DOCX, PPTX | Filename, format, byte size, page count when cheap to obtain |
| Structured Data | JSON, CSV, XLSX | Format, byte size, dimensions or schema when cheap to obtain |

**Implementation.** Use Python libraries to detect and validate input types and extract readily available metadata. Prefer existing metadata and lightweight inspection. Keep the original input accessible without unnecessary copies. Phase 1 runs without an LLM, GPU, deep content processing, or a custom storage layer.

**Dependency.** Phase 1 has no upstream phase dependencies. It starts when user input becomes available. Items in a mixed request can be validated independently. For example, the question can be validated in parallel with the PDF upload size check. Once an item is accepted, downstream operations that only need that item can start. If the interface exposes the question before the PDF upload finishes, Phase 2 can begin an initial task complexity estimate from the question alone. Operations that need the PDF wait until it is accepted and available.

**Acceptance criteria.** A request can carry any supported category or a mixture of them. Input Profiling receives a consistent representation with original access and the metadata obtainable cheaply for each item.

## Phase 2 — Input Profiling

### 2.1 Context inflation detection

Help the planner identify document requests where trying retrieval could reduce the context sent to the model.

- For v1, apply the check to document lookups with an available document token estimate. Requests without document context skip this check. Image, audio, video, and structured-data inputs still go through profiling for routing.
- Match the question against a small set of supported narrow lookup patterns drawn from the demo workload. Start with the final submission deadline. Match the request as a whole so broad questions such as “List every deadline, including extensions and exceptions” do not trigger on a shared keyword.
- If the document meets the configurable retrieval threshold and the question matches a supported lookup, emit `consider_retrieval`. For an evaluated document request that fails either check, emit `unknown`.
- The retrieval threshold is the minimum document size in tokens at which the profiler starts suggesting retrieval for supported lookups. Determine the value by comparing full-context and retrieval routes across document sizes. The planner uses the hint when choosing a route and can widen the search when the retrieved evidence is insufficient.
- Benchmark answer correctness and supporting evidence, model input tokens, and end-to-end latency including retrieval. Use both a narrow lookup and a broad request against the same document to demonstrate that input size alone does not determine the route.

**Dependency.** Stage 1 supplies the accepted question and document reference. The question can be checked against supported narrow lookups while 2.2 estimates the document token count. Once a lookup matches, 2.1 uses the document token estimate from 2.2 to check whether it meets the configured retrieval threshold. Both conditions must pass to emit `consider_retrieval`.

Stage 5 can supply measurements from offline benchmark runs to help set the threshold. During a live request, 2.1 reads the configured threshold directly.

### 2.2 Input and output cost estimation

Give the planner early estimates of the amount of text a model may read and generate, starting with text and documents.

- **Input.** Tokenize the available user question and document text to estimate the full-context input. Once the planner assembles a candidate prompt, refine the count with that model's tokenizer where available, including system instructions and the selected passages for a retrieval route.
- **Output.** Use explicit length or format instructions when available. Otherwise estimate a `short`, `medium`, or `long` output from the request. When the request gives little guidance, use a default range. Calibrate the bucket ranges against observed output token counts on sample requests.
- **Planner handoff.** Return the full-context input token estimate and an estimated output length or bucket. The planner can combine route-specific token estimates with candidate model pricing to estimate monetary cost.

**Dependency.** Stage 1 supplies the accepted question, including any length or format instructions, and access to the original document. The early output length estimate can run while document text is extracted for input token estimation. Section 2.1 can use the document token estimate as soon as it is available, and 2.2 can compute its early estimates independently of the other profiling checks.

Stage 3 uses the early estimates to propose a candidate model and assemble a prompt. Section 2.2 then uses that model and prompt to refine the input token count, including system instructions and any selected passages.

**Calibration.** Use output token counts observed during Stage 5 benchmark runs to calibrate the output length ranges offline. Live estimates use the configured ranges. Stages 4 and 6 have no required inputs for 2.2.

### 2.3 Task complexity estimation

Classify the work requested so the planner can use it alongside input size and modality when choosing models, tools, and budget. Start with concrete categories such as direct lookup, applying conditions, and combining evidence. Use `unknown` when the required work is unclear.

- **Rules-only baseline.** Use lightweight Python rules for supported cases, such as a direct deadline lookup. Return `unknown` when the rules cannot classify the request.
- **Hybrid variant.** Run the same rules first. For unresolved requests, make one constrained call to a small model using the same rubric. Require a category and a short reason grounded in the request, or `unknown` if it is unclear.
- **Testing and benchmark.** Run both variants on the same labeled requests, including straightforward cases, paraphrases, and ambiguous cases. Check classification and downstream routing decisions, verify answer correctness, and record end-to-end latency and cost including the classifier call. Keep the hybrid only if the routing or answer-quality gains justify its overhead.

### 2.4 Preliminary resource estimation

Give Stage 3 a provisional resource estimate when it can help compare candidate routes. Start with input modality and size from Stage 1 and token estimates from 2.2. Refine the estimate when Stage 3 supplies a candidate model, quantization, prompt length, and generation cap. The estimate can flag likely memory pressure or remain unknown when model-specific information is missing.

**Dependency and handoff.** Workload metadata can be collected alongside other profiling checks. Candidate-specific estimates use Stage 3's configuration and any available measurements from Stage 5. Stage 4 uses current capacity to make the admission decision.

**First-build scope.** Use the conservative, supported-model estimate in 4.1 for the document demo. A separate calibrated resource estimator can follow after runtime measurements are available.

## Phase 3 — Pipeline Selection & Planning

### 3.1 Adaptive context budgeting

Determine how much document text a candidate model can receive. Start with the model's context limit, account for the capacity available on the target device, and reserve tokens for the question, prompt instructions, and expected answer. Return the document token budget and whether the full document fits.

**Dependency.**

- **Stage 1 · User Input.** Supplies the accepted question, document reference, and any explicit answer-length requirement.
- **Stage 2 · Input Profiling.** Section 2.2 supplies the document token estimate and expected answer length. Section 2.1 provides a retrieval hint for the route decision, including when the full document fits.
- **Stage 3 · Planning.** Supplies each candidate model's context limit and the space required for prompt instructions. Budgets can be compared across candidates before model selection.
- **Stage 4 · Resource Management.** Supplies a resource snapshot to estimate the context capacity available on the target device. Stage 4 checks availability again when admitting the task.
- **Stages 5 and 6.** Supply no inputs to the initial budget.

**Parallel work.** Stage 3 can calculate a provisional budget from the model limit and available prompt estimates while 2.2 estimates document tokens and Stage 4 monitors resources. Once the resource snapshot is available, adjust the budget for the target device. Compare that budget with the document token estimate to determine whether the full document fits.

### 3.2 Model residency-aware routing

Prefer an already loaded model when it can handle the request and is expected to be available sooner than loading another suitable model. Return the preferred model and target device, with a short reason for the choice.

**Dependency.**

- **Stage 2 · Input Profiling.** Supplies the request modality and, when available, the complexity estimate.
- **Stage 3 · Planning.** Supplies candidate model capabilities and the context-fit check from 3.1 for document requests.
- **Stage 4 · Resource Management.** Supplies which models are loaded, their devices, and expected availability when they are busy.

**Parallel work.** Stage 4 can track model residency and availability while Stages 2 and 3 identify suitable candidates. The routing decision uses both results. If a loaded model is busy and loading another suitable model would make it available sooner, the planner can prefer the other model.

### 3.3 Model-switching cost optimization

Compare estimated completion times for suitable model and device candidates. For a loaded model, include queue wait and inference time. For a switch, also include any required unload and load time. Return a recommendation to keep, wait for, or switch models, with estimated completion times for the options considered.

**Dependency.**

- **Stage 2 · Input Profiling.** Section 2.2 supplies estimated input and output token counts for estimating inference time.
- **Stage 3 · Planning.** Supplies suitable candidates and their context-fit results from 3.1. Section 3.2 uses the completion-time comparison when choosing among loaded and unloaded candidates.
- **Stage 4 · Resource Management.** Supplies model residency, expected queue wait, and whether loading a candidate requires freeing memory.
- **Stage 5 · Runtime Execution.** Records unload, load, and inference timings from completed operations. Record queue wait separately so it does not inflate model load estimates.

**Local calibration.** Keep timing history per installation, keyed by model, quantization, runtime, and device. For v1, use a rolling median of observed timings. Use a configured default when history is unavailable. If switching time is still unknown, prefer a suitable model that is already loaded and ready when one is available.

**Parallel work.** Gather token estimates and the resource snapshot in parallel with reading timing history. Live routing uses previously collected measurements. Runtime observations update estimates for future decisions.

### 3.4 Quantization and model selection

Choose a model and quantization variant that can handle the task within the available memory and context budget. A 4-bit variant may fit on a device where a higher-precision variant requires more memory. Compare estimated completion times among suitable variants.

**Dependency.** Stage 2 supplies modality, complexity, and token estimates. Stage 3 supplies the model catalog and context-fit checks from 3.1. Stage 4 supplies the resource snapshot. Use residency and availability from 3.2 and switching-cost estimates from 3.3 to compare feasible options.

**Output.** The selected model and quantization variant, with the reason for the choice.

### 3.5 Complexity-aware planning depth

Choose the steps needed to fulfill the request. A direct lookup may require retrieval and one answer call. A policy comparison may require independent evidence lookups followed by synthesis.

**Dependency.** Stage 1 supplies the requested outcome. Section 2.3 supplies a provisional complexity label. If new evidence causes 2.3 to revise that label, Stage 3 can reconsider the remaining work.

**Output.** A task graph that records each step's inputs and prerequisites.

### 3.6 Critical path optimization

Identify the longest chain of dependent tasks by estimated duration and look for ways to shorten it. For example, schedule independent evidence lookups to overlap when capacity permits, then start synthesis once both results are available.

**Dependency.** Section 3.5 supplies the draft task graph. Stage 3 supplies duration estimates using available runtime measurements, and Stage 4 supplies resource constraints. Stage 5 can report actual durations or failures so the planner can update the remaining graph.

**Output.** A task graph that identifies parallel execution opportunities and gives Stage 4 a priority hint. Stage 4 decides which ready tasks can run together.

**Parallel work.** Sections 3.4 and 3.5 can start in parallel. Section 3.6 can analyze dependencies once 3.5 produces a draft graph, then refine its timing estimates as model and device options become known.

### 3.7 Pipeline strategy selection

Select and combine execution strategies based on the requested outcome and the available inputs. A request can use multiple strategies in the same task graph.

| Strategy | Selection criteria | Implementation status |
| --- | --- | --- |
| Direct LLM | The prompt can contain enough information to answer the question or transform the input directly. | Unverified |
| Multimodal | The task requires interpreting an image, audio, or video. | Unverified |
| RAG | The task needs evidence from a document or knowledge source, and retrieval can bring the relevant evidence into the prompt. | Unverified |
| Agentic | The next action or tool call must be chosen based on an intermediate result. | Unverified |
| Generative | The requested output requires a dedicated generator, such as an image generator. | Unverified |
| Specialized ML | A dedicated model can perform the requested prediction, classification, or extraction. | Unverified |

**Dependency.** Stage 1 supplies the requested outcome and available inputs. Stage 2 supplies modality, complexity, token estimates, and any retrieval hint. Stage 3 uses these signals with the context budget from 3.1 and model and tool availability to select viable operations.

**Output.** The selected strategies and their operations for the task graph. For a request to compare a chart with a handbook, the graph can interpret the chart using a multimodal model and retrieve relevant handbook passages in parallel. A final LLM operation combines the two results.

**Execution order.** Strategy selection can contribute to the draft graph in 3.5 before 3.6 analyzes its critical path. Mark a strategy supported once its execution path has been verified in the hackathon build.

## Phase 4 — Resource Management & Scheduling

### 4.1 KV cache and memory-aware admission control

Before dispatching an inference task, check whether it fits on the target device alongside active work. Account conservatively for model weights that still need to be loaded, runtime overhead, and the task's KV cache through its generation cap. Even a loaded model needs additional memory to serve another request.

**Dependency.**

- **Stage 2 · Input Profiling.** Section 2.2 supplies token estimates.
- **Stage 3 · Planning.** Supplies the proposed model, quantization, device, prompt token count when available, and generation cap.
- **Stage 4 · Resource Management.** Tracks available memory, loaded models, and outstanding reservations independently of request planning. Recheck capacity just before dispatch.
- **Stage 5 · Runtime Execution.** Reports task completion or failure so Stage 4 can release the reservation after the task stops using the memory.

**Output.** Admit and reserve memory when the task fits now. Queue it when active work must finish first. Return it to Stage 3 for replanning when it cannot fit even after active work clears.

**Concurrency.** Check capacity and commit the reservation atomically so concurrent requests cannot claim the same memory. Account for resident weights and active allocations only once when reconciling telemetry with reservations.

**V1 demo.** Use one local runtime and a supported model with a conservative memory estimate. Show two concurrent short requests running together when both fit, then show the second request queueing when their combined memory would exceed the budget. Confirm that it can proceed after the first task releases its reservation.

### 4.2 Deadline-aware scheduling

**Proposed v1 rule.** Among ready tasks that fit, prioritize the least slack. Slack is the time until the request deadline minus the estimated time to finish the remaining work. Use FIFO among requests without a deadline. If a request is predicted to miss its deadline, flag it to Stage 3 so the planner can consider a faster viable route.

**Dependency.** Use a caller deadline or a configured service target when available, Stage 3's graph and remaining duration estimates, Stage 5's observed timings, and the admission check in 4.1.

**Output.** Dispatch priority for ready work and a predicted deadline-miss signal when applicable.

### 4.3 Resource-constrained graph scheduling

Identify tasks whose prerequisites are complete and dispatch the subset that can run together within current capacity. For example, CPU retrieval and GPU image interpretation can overlap when both fit. A comparison that uses both results becomes ready after both tasks finish.

**Dependency.** Use Stage 3's task graph and priority hints, Stage 5's task completion events, 4.1's admission decisions, 4.2 and 4.4's scheduling priorities, and 4.5's available capacity.

**Output.** The tasks selected for dispatch. Reevaluate readiness and resource fit as prerequisites complete or resources become available.

### 4.4 Batching, aging, and backpressure

- **Batching.** Group compatible tasks when the runtime supports batching, the combined workload fits, and the wait to form a batch does not jeopardize a deadline.
- **Aging.** Raise the priority of tasks as they wait to prevent newer work from indefinitely delaying them.
- **Backpressure.** Bound the queue and signal overload upstream when it fills so callers can slow down or retry.

**Dependency.** Use queue depth and wait times, deadlines and urgency from 4.2, runtime batching capabilities, and the memory fit check from 4.1.

**Output.** Updated dispatch priorities, eligible batches, and an overload signal when applicable. For v1, implement aging and a bounded queue first. Add batching where the runtime supports it.

### 4.5 CPU, GPU, RAM, and VRAM allocation

Track available capacity continuously and assign admitted tasks to compatible workers. For v1, track CPU and GPU worker slots and maintain RAM and VRAM reservations in the scheduler.

**Dependency.** Use device and runtime telemetry, task requirements from Stage 3, the admission estimate from 4.1, and completion or failure events from Stage 5.

**Output.** A worker assignment and resource reservation. Commit the assignment and reservation with the admission check, and release resources after execution stops.

## Phase 5 — Runtime Execution & Optimization

### 5.1 Safe computation reuse

Reuse a completed result when the task inputs, access scope, and processing settings match. Use Stage 3's task definition to look up the result. Return a cache hit with the reusable result or a miss that leaves the task ready to execute.

### 5.2 SLO-aware execution

Monitor live progress against the request deadline or service target from 4.2. Use remaining-work estimates and observed progress to report status or signal deadline risk to Stage 3 so it can consider a faster viable route.

### 5.3 Runtime graph rewriting

When completed tasks surface evidence that changes the request's needs, use the current graph and results to ask Stage 3 for a revised plan. Use 2.3 to revisit complexity when appropriate. Pass the revised graph to Stage 4 and carry forward completed results that remain valid.

### 5.4 Partial execution recovery

Use the failed task's error, the retry or fallback policy, and successful results from other branches to retry only the affected work or request a fallback. If no recovery is available, pass the terminal failure and any usable results to Stage 6.

### 5.5 Expected-cost-based model cascading

Use candidate models, cost estimates from Stage 3, and the estimated probability of escalation to compare the expected cost of a cheaper first attempt plus possible escalation with the cost of starting with a stronger model. If 5.6 flags the first result and the remaining budget permits escalation, submit the stronger-model task to Stage 4. Otherwise, pass the verdict and available result to 5.7.

### 5.6 Calibrated quality estimation

Check results against the task's success criteria and evidence requirements. For a document lookup, verify that the supplied passage supports the answer. Use labeled examples offline to measure how well the checks predict correctness. Emit an accept, retry, or escalate verdict with a reason.

### 5.7 Adaptive stopping criteria

Use the quality verdict, remaining work, and time, cost, and retry budgets to decide whether to finalize, continue, or return a partial result with its limitation. Pass the terminal outcome to Stage 6.

## Phase 6 — Output Processing & Response

Format and deliver the terminal outcome. Use the caller's requested format from Stage 1 and the result, evidence, and terminal reason from Stage 5. Include references to supporting evidence when available and relevant to the answer.

| Outcome | What the caller receives |
| --- | --- |
| Success | The answer in the requested format with available supporting references. |
| Partial | The supported portion of the result and a clear explanation of what could not be resolved. |
| Failure | A clear failure reason when there is no usable result. |

**Dependency.** Formatting preferences can be prepared as soon as Stage 1 supplies them. Final delivery waits for the terminal outcome from Stage 5.

## First-build demonstration

Run a document question that begins with narrow retrieval. If the initial evidence is insufficient, widen retrieval once and reuse the document extraction. The demo passes when AROE returns a supported answer with its evidence or, if usable evidence remains incomplete, a clear partial result. If no usable result remains, return a clear failure. The execution record should show why it continued or stopped and whether it reused completed work.

## Runtime example and routing decisions

The policy comparison below illustrates dependencies. Each branch can advance when its inputs and resources are available.

| As soon as this is available | What AROE does | What can overlap or must wait |
| --- | --- | --- |
| **1. The service starts** | **4.5 · Resource tracking** monitors CPU/GPU worker slots, RAM, VRAM, and loaded models. | This runs across requests. The planner can read a snapshot immediately. **4.1** checks capacity again before dispatch. |
| **2. A request arrives** | **Stage 1 · Input intake** accepts the question and each PDF as individual items. It identifies their formats, collects lightweight metadata, and preserves access to the originals. | Each accepted item can feed its own downstream work. With ordinary multipart parsing, this overlap starts once the handler has access to the parsed inputs. |
| **3. The question is available** | **2.3** estimates task complexity. **2.2** estimates answer length. **2.1** checks whether the whole question matches a supported narrow lookup. **Stage 6** can record the requested output format, such as citations. | These checks can proceed while the PDFs are inspected. For this comparison, the word “deadline” alone is insufficient to select narrow retrieval. |
| **4. Either PDF is available** | Extract that PDF’s text. **2.2** estimates its input tokens. **2.1** can now apply the document-size threshold if the question matched a narrow lookup. **2.4** starts a provisional resource estimate from modality, size, and tokens. | Each PDF advances independently. The final model-specific memory estimate needs a candidate model, prompt, and generation cap. |
| **5. The goal, input types, and provisional complexity are known** | **3.5** drafts the graph: gather policy evidence and amendment evidence independently, then compare. **3.7** identifies applicable strategies. **3.6** examines dependencies and identifies the branches that could overlap. | This can begin alongside row 4. The planner can identify the two evidence branches before deciding how each one will obtain its evidence. |
| **6. A branch has token estimates and candidate models** | **3.1** checks context fit. **3.7** settles full context or retrieval. **2.2** refines the candidate prompt cost and **2.4** refines memory estimates. **3.3** compares queue, load, and inference times. **3.2/3.4** select a suitable model, device, and quantization using those estimates and current residency. **5.5** compares a cheaper-first route with starting on a stronger model when both are viable. | Evaluate each viable candidate with its own prompt and settings. **3.6** can refine scheduling priorities once duration estimates exist. |
| **7. A node’s prerequisites are complete** | **4.3** identifies ready work. **5.1** checks for a reusable result. On a miss, **4.2** prioritizes ready tasks using deadline slack when available. **4.4** manages queue limits, aging, and compatible batches. **4.1/4.5** jointly check capacity, reserve resources, and assign a worker before **Stage 5** executes the task. | A cache hit can satisfy the node immediately. Independent lookups can run together if both fit. Synthesis waits for both evidence branches. |
| **8. Tasks are running or returning results** | **5.2** monitors deadline risk. **5.4** handles execution failures, such as a retrieval timeout. **5.3** revises remaining work when new evidence or a runtime signal warrants a different plan. Completed tasks release their reservations and can unlock more nodes through row 7. | A failure in the amendment branch can be retried while preserving valid policy evidence. A routine success simply unlocks its dependents. |
| **9. A candidate answer is available** | **5.6** checks whether the cited passages support the answer. **5.7** combines that verdict with remaining work and time, cost, and retry budgets. It can stop, request wider retrieval through **5.3**, or escalate through **5.5**. | Any new work returns to row 7 for scheduling. A stronger model is useful when reasoning is the issue; an absent applicability clause calls for finding more evidence. |
| **10. A terminal decision exists** | **Stage 6 · Output** returns the answer and supporting references, a partial result explaining what remains unresolved, or a failure reason. | Final delivery waits for the stopping decision. |

| What the PS asks | How AROE answers it |
| --- | --- |
| **“Which model should run?”** | **3.2–3.4** select among feasible models using task requirements, context fit, available memory, and expected completion time. The trace records why the chosen model won. |
| **“Whether retrieval is necessary”** | **2.1, 3.1, 3.7** decide whether to add a retrieval node. The same PDF might need one passage for a deadline lookup or broader context for a summary. |
| **“Whether vision/audio processing is required”** | **Stage 1** identifies the inputs. **3.7** uses the requested outcome to decide whether an image or audio processor belongs in the graph. Detecting an attachment alone doesn’t demonstrate that decision. |
| **“Whether an external tool should be invoked”** | **3.5/3.7** can add a tool node when the task calls for it. For example, if a request asks for a total from a CSV, AROE could invoke a table-processing tool and pass its computed result to the answer model. |
| **“Whether another model should verify the result”** | **5.6** checks the answer against the evidence. **One detail to make explicit:** when that check leaves a material uncertainty, the planner can add a verifier-model node if budget permits. Verification checks an existing answer. **5.5** escalation can instead ask a stronger model to produce a better one. |
| **“How much computational budget should be allocated”** | **2.2/2.4** estimate demand, **3.1/3.5** set context and planning depth, and **4.1** admits work that fits. Record the budget decision and actual usage so we can show why an easy request consumed less. |
| **“When the system should stop reasoning”** | **5.7** stops when the answer meets its evidence criteria or further work exceeds budget. If the evidence remains insufficient, **Stage 6** returns a partial answer that identifies the gap. |

| Request or condition | What the evaluator should see |
| --- | --- |
| A short question the small model can answer directly | One model call, a quality check, then stop. |
| “What is the deadline in this PDF?” | Retrieve the relevant passage, answer with a citation, then stop if supported. |
| “Does the amendment extend that deadline for final-year teams?” | Gather evidence from both documents and synthesize it. If the date is present but the applicability clause is missing, widen **only the amendment search**, reuse the policy evidence, and check again. |

Related: [Technology stack](TECH_STACK.md) · [Execution plan](EXECUTION_PLAN.md)
