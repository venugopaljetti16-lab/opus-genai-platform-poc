"""
Tests for Opus AI Engineer GCP Platform POC.
Covers: GenAIPipeline, PubSubDispatcher, GKEAutoscaler.
"""
import pytest
from genai_pipeline import (
    GenAIPipeline, MockDocumentIndex, RetrievedDocument,
    GenerationStatus, SafetyCategory,
)
from pubsub_dispatcher import (
    PubSubDispatcher, PubSubMessage, Subscription,
    SubscriptionFilter, MessageStatus,
)
from gke_autoscaler import (
    GKEAutoscaler, WorkloadMetrics, ResourceBudget,
    ScalingAction, ResourcePressure,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _pipeline_with_docs():
    index = MockDocumentIndex()
    index.add(RetrievedDocument("d1", "machine learning model deployment pipeline production", 0.9, "docs"))
    index.add(RetrievedDocument("d2", "vertex ai gcp cloud run kubernetes cluster deployment", 0.85, "gcp-docs"))
    index.add(RetrievedDocument("d3", "genai llm generation prompt engineering context retrieval", 0.8, "ai-docs"))
    pipeline = GenAIPipeline(index)
    return pipeline


def _msg(msg_id, topic="ml-events", message_type="inference", attributes=None) -> PubSubMessage:
    return PubSubMessage(
        message_id=msg_id,
        topic=topic,
        data={"event": "test"},
        message_type=message_type,
        attributes=attributes or {},
    )


def _workload(cpu=55.0, replicas=3, p95=300.0, **overrides) -> WorkloadMetrics:
    defaults = dict(
        workload_name="genai-server",
        namespace="ml",
        current_replicas=replicas,
        desired_replicas_hpa=replicas,
        cpu_utilisation_pct=cpu,
        memory_utilisation_pct=50.0,
        requests_per_second=20.0,
        p95_latency_ms=p95,
        pending_pods=0,
        min_replicas=1,
        max_replicas=20,
        cpu_target_pct=70.0,
    )
    defaults.update(overrides)
    return WorkloadMetrics(**defaults)


# ---------------------------------------------------------------------------
# GenAIPipeline Tests
# ---------------------------------------------------------------------------

class TestGenAIPipeline:
    def test_successful_generation_with_context(self):
        pipeline = _pipeline_with_docs()
        result = pipeline.run("p1", "machine learning deployment pipeline")
        assert result.status == GenerationStatus.SUCCESS
        assert result.response is not None
        assert result.retrieved_doc_count > 0

    def test_safety_check_blocks_pii_in_query(self):
        pipeline = _pipeline_with_docs()
        result = pipeline.run("p2", "user ssn: 123-45-6789 query about models")
        assert result.status == GenerationStatus.FAILED_SAFETY
        assert result.safety_category == SafetyCategory.PII_DETECTED

    def test_safety_check_blocks_harmful_content(self):
        pipeline = _pipeline_with_docs()
        result = pipeline.run("p3", "how to exploit a weapon system illegally")
        assert result.status == GenerationStatus.FAILED_SAFETY
        assert result.safety_category == SafetyCategory.HARMFUL_CONTENT

    def test_pipeline_with_no_retrieved_docs(self):
        # Query about something not in the index
        index = MockDocumentIndex()
        pipeline = GenAIPipeline(index)
        result = pipeline.run("p4", "completely unrelated query xyz123")
        # Should succeed but with no retrieved docs
        assert result.retrieved_doc_count == 0

    def test_step_log_contains_all_stages(self):
        pipeline = _pipeline_with_docs()
        result = pipeline.run("p5", "machine learning model deployment")
        step_names = [s["step"] for s in result.step_log]
        assert "input_safety" in step_names
        assert "retrieval" in step_names
        assert "generation" in step_names

    def test_call_log_records_results(self):
        pipeline = _pipeline_with_docs()
        pipeline.run("p1", "machine learning deployment")
        pipeline.run("p2", "vertex ai gcp pipeline")
        assert len(pipeline.get_call_log()) == 2

    def test_to_dict_structure(self):
        pipeline = _pipeline_with_docs()
        result = pipeline.run("p1", "machine learning")
        d = result.to_dict()
        assert "pipeline_id" in d and "status" in d and "validation_score" in d

    def test_validation_score_above_threshold_for_good_query(self):
        pipeline = _pipeline_with_docs()
        result = pipeline.run("p1", "machine learning model deployment pipeline")
        if result.status == GenerationStatus.SUCCESS:
            assert result.validation_score >= 0.5


# ---------------------------------------------------------------------------
# PubSubDispatcher Tests
# ---------------------------------------------------------------------------

class TestPubSubDispatcher:
    def _dispatcher_with_topic(self):
        d = PubSubDispatcher()
        d.create_topic("ml-events")
        return d

    def test_create_topic_and_publish(self):
        d = self._dispatcher_with_topic()
        result = d.publish(_msg("m1"))
        assert result is True

    def test_publish_unknown_topic_fails(self):
        d = PubSubDispatcher()
        result = d.publish(_msg("m1", topic="nonexistent"))
        assert result is False

    def test_deduplication_drops_duplicate(self):
        d = self._dispatcher_with_topic()
        d.publish(_msg("m1"))
        result = d.publish(_msg("m1"))   # duplicate
        assert result is False
        deduplicated = [m for m in d._published if m.status == MessageStatus.DEDUPLICATED]
        assert len(deduplicated) == 1

    def test_subscription_all_receives_all_messages(self):
        d = self._dispatcher_with_topic()
        d.subscribe(Subscription("sub-all", "ml-events", SubscriptionFilter.ALL))
        d.publish(_msg("m1"))
        results = d.dispatch(_msg("m1"))
        assert any(r.status == MessageStatus.DELIVERED for r in results)

    def test_subscription_by_type_filters_correctly(self):
        d = self._dispatcher_with_topic()
        d.subscribe(Subscription("sub-infer", "ml-events", SubscriptionFilter.BY_TYPE, "inference"))
        d.subscribe(Subscription("sub-train", "ml-events", SubscriptionFilter.BY_TYPE, "training"))
        msg = _msg("m1", message_type="inference")
        results = d.dispatch(msg)
        subs_delivered = [r.subscription_id for r in results if r.status == MessageStatus.DELIVERED]
        assert "sub-infer" in subs_delivered
        assert "sub-train" not in subs_delivered

    def test_subscription_by_attribute_filters_correctly(self):
        d = self._dispatcher_with_topic()
        sub = Subscription("sub-prod", "ml-events", SubscriptionFilter.BY_ATTRIBUTE,
                           filter_value="production", filter_attribute_key="env")
        d.subscribe(sub)
        msg = _msg("m1", attributes={"env": "production"})
        results = d.dispatch(msg)
        assert any(r.subscription_id == "sub-prod" for r in results)

    def test_failed_delivery_goes_to_dead_letter(self):
        d = self._dispatcher_with_topic()
        sub = Subscription("sub-fail", "ml-events", max_delivery_attempts=2)
        d.subscribe(sub)
        msg = _msg("m1")
        results = d.dispatch(msg, fail_subscriber_ids={"sub-fail"})
        assert any(r.status == MessageStatus.DEAD_LETTERED for r in results)
        assert len(d.get_dead_letter_queue()) == 1

    def test_subscribe_to_nonexistent_topic_raises(self):
        d = PubSubDispatcher()
        with pytest.raises(ValueError):
            d.subscribe(Subscription("sub1", "nonexistent"))

    def test_metrics_success_rate(self):
        d = self._dispatcher_with_topic()
        d.subscribe(Subscription("sub-all", "ml-events"))
        d.publish(_msg("m1"))
        d.dispatch(_msg("m1"))
        m = d.metrics()
        assert m["success_rate_pct"] == 100.0

    def test_metrics_dead_letter_count(self):
        d = self._dispatcher_with_topic()
        sub = Subscription("sub-fail", "ml-events", max_delivery_attempts=1)
        d.subscribe(sub)
        d.dispatch(_msg("m1"), fail_subscriber_ids={"sub-fail"})
        m = d.metrics()
        assert m["dead_letter_count"] >= 1


# ---------------------------------------------------------------------------
# GKEAutoscaler Tests
# ---------------------------------------------------------------------------

class TestGKEAutoscaler:
    scaler = GKEAutoscaler()

    def test_no_change_for_healthy_workload(self):
        decision = self.scaler.evaluate(_workload(cpu=55.0, replicas=3, p95=300.0))
        assert decision.action == ScalingAction.NO_CHANGE
        assert decision.cost_signal == "maintain"

    def test_scale_up_on_high_cpu(self):
        decision = self.scaler.evaluate(_workload(
            cpu=82.0, replicas=3,
            desired_replicas_hpa=5,
        ))
        assert decision.action == ScalingAction.SCALE_UP
        assert decision.recommended_replicas > 3

    def test_scale_down_on_low_cpu(self):
        decision = self.scaler.evaluate(_workload(cpu=25.0, replicas=5, p95=200.0))
        assert decision.action == ScalingAction.SCALE_DOWN
        assert decision.recommended_replicas < 5
        assert decision.cost_signal == "reduce"

    def test_emergency_scale_on_latency_breach(self):
        decision = self.scaler.evaluate(_workload(cpu=60.0, replicas=3, p95=2500.0))
        assert decision.action == ScalingAction.EMERGENCY_SCALE
        assert decision.recommended_replicas > 3

    def test_scale_down_respects_min_replicas(self):
        decision = self.scaler.evaluate(_workload(cpu=20.0, replicas=1, p95=200.0))
        assert decision.recommended_replicas >= 1

    def test_scale_up_respects_max_replicas(self):
        decision = self.scaler.evaluate(_workload(
            cpu=95.0, replicas=18,
            desired_replicas_hpa=25,
            max_replicas=20,
        ))
        assert decision.recommended_replicas <= 20

    def test_resource_budget_cap_on_scale_up(self):
        budget = ResourceBudget(
            max_total_replicas=10,
            max_cpu_cores=5.0,
            max_memory_gb=20.0,
            current_total_replicas=9,   # only 1 replica headroom
            current_cpu_cores=4.5,
            current_memory_gb=18.0,
        )
        decision = self.scaler.evaluate(_workload(cpu=85.0, replicas=3, desired_replicas_hpa=8), budget=budget)
        assert decision.recommended_replicas <= 10

    def test_critical_pressure_on_high_cpu_and_memory(self):
        decision = self.scaler.evaluate(_workload(cpu=92.0, memory_utilisation_pct=88.0, replicas=3))
        assert decision.resource_pressure == ResourcePressure.CRITICAL

    def test_to_dict_structure(self):
        decision = self.scaler.evaluate(_workload())
        d = decision.to_dict()
        assert set(d.keys()) == {
            "workload_name", "action", "current_replicas",
            "recommended_replicas", "resource_pressure", "reasons", "cost_signal",
        }

    def test_reasons_populated(self):
        decision = self.scaler.evaluate(_workload(cpu=80.0, desired_replicas_hpa=5))
        assert len(decision.reasons) > 0
