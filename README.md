# opus-genai-platform-poc

**GenAI Application Platform — GCP AI Engineer POC**

Demonstrates end-to-end GenAI platform engineering skills for a GCP/startup environment: RAG-based LLM pipeline with safety guardrails, Pub/Sub event dispatcher with dead-letter handling, and GKE workload autoscaler with cost optimisation signals.

---

## Modules

### 1. `genai_pipeline.py` — GenAI Application Pipeline
Orchestrates a production-style RAG pipeline:
- **RAG retrieval** from a mock document index (keyword-overlap scoring)
- **Prompt context assembly** with system prompt injection and retrieved doc context
- **Safety classification** — PII detection (`ssn:`, `@`, `passport:`), harmful content blocking (`weapon`, `exploit`, `illegal`)
- **Mock LLM generation** (deterministic, suitable for unit testing)
- **Response validation** — length and query-overlap coherence score (threshold: 0.5)
- **Step-by-step audit log** — every pipeline stage emits a structured log entry

```python
pipeline = GenAIPipeline(index)
result = pipeline.run("p1", "machine learning deployment pipeline")
# result.status → GenerationStatus.SUCCESS
# result.retrieved_doc_count → 3
# result.validation_score → 0.72
```

### 2. `pubsub_dispatcher.py` — GCP Pub/Sub Event Dispatcher
Pub/Sub-style event routing with production reliability features:
- **Topic management** — create topics, subscribe with filter types
- **Message deduplication** — per-topic `message_id` tracking; duplicate publishes return `False`
- **Subscription routing** — `ALL`, `BY_TYPE`, `BY_ATTRIBUTE` filter modes
- **Retry + dead letter** — configurable `max_delivery_attempts`; undeliverable messages go to DLQ
- **Delivery metrics** — `success_rate_pct`, `dead_letter_count`, `deduplicated_count`

```python
dispatcher = PubSubDispatcher()
dispatcher.create_topic("ml-events")
dispatcher.subscribe(Subscription("sub-infer", "ml-events", SubscriptionFilter.BY_TYPE, "inference"))
dispatcher.publish(PubSubMessage("m1", "ml-events", {...}, message_type="inference"))
results = dispatcher.dispatch(msg)
# results[0].status → MessageStatus.DELIVERED
```

### 3. `gke_autoscaler.py` — GKE Workload Autoscaler
HPA-style autoscaling with resource budget enforcement and cost signals:
- **CPU-driven scaling** — scale up at >75% CPU (uses `desired_replicas_hpa`), scale down at <40%
- **Latency-driven emergency scale** — p95 ≥ 2000ms triggers `EMERGENCY_SCALE` (+3 replicas)
- **Resource budget enforcement** — cluster-level cap on total replicas and CPU cores
- **Scale-down stabilisation** — removes at most 1 replica per evaluation (prevents thrashing)
- **Cost optimisation signals** — `"reduce"` / `"maintain"` / `"increase"` for FinOps dashboards
- **Resource pressure levels** — LOW / MEDIUM / HIGH / CRITICAL

```python
scaler = GKEAutoscaler()
decision = scaler.evaluate(WorkloadMetrics(..., cpu_utilisation_pct=82.0, desired_replicas_hpa=5))
# decision.action → ScalingAction.SCALE_UP
# decision.recommended_replicas → 5
# decision.cost_signal → "increase"
```

---

## Tests

```bash
pytest test_platform.py -v
```

**28 tests — all passing:**

| Suite | Tests | Coverage |
|---|---|---|
| `TestGenAIPipeline` | 8 | Safety blocking, RAG retrieval, step log, call log, validation |
| `TestPubSubDispatcher` | 10 | Deduplication, subscription filtering, dead letter, metrics |
| `TestGKEAutoscaler` | 10 | Scale up/down, emergency scale, budget cap, pressure levels |

---

## Tech Stack

- **Language:** Python 3.11 (stdlib only — no runtime dependencies)
- **Test framework:** pytest
- **GCP services demonstrated:** Pub/Sub patterns, GKE autoscaling, Vertex AI GenAI pipeline patterns
- **Design patterns:** RAG pipeline, event-driven routing, HPA controller logic, dead-letter queue

---

## Skills Demonstrated

| Skill | Evidence |
|---|---|
| GenAI / LLM pipeline engineering | `genai_pipeline.py` — RAG + safety + validation orchestration |
| GCP Pub/Sub architecture | `pubsub_dispatcher.py` — topic/subscription/DLQ patterns |
| GKE autoscaling | `gke_autoscaler.py` — HPA logic + resource budget enforcement |
| Python engineering | Dataclasses, enums, type hints, clean separation of concerns |
| MLOps / production ML | Safety gates, audit logging, cost signals, metrics APIs |
| Test-driven development | 28 tests with edge-case coverage (deduplication, budget caps, latency SLA) |
