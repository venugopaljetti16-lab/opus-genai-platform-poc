"""
GKE Workload Autoscaler
Demonstrates: pod scaling decisions, resource budget enforcement,
cost optimisation signals, and HPA-style logic — Opus AI Engineer POC.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional


class ScalingAction(Enum):
    SCALE_UP = "scale_up"
    SCALE_DOWN = "scale_down"
    NO_CHANGE = "no_change"
    EMERGENCY_SCALE = "emergency_scale"   # critical — queue or latency threshold breached


class ResourcePressure(Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


@dataclass
class WorkloadMetrics:
    """GKE workload snapshot for autoscaling decisions."""
    workload_name: str
    namespace: str
    current_replicas: int
    desired_replicas_hpa: int       # what HPA would suggest based on CPU target
    cpu_utilisation_pct: float      # average across pods
    memory_utilisation_pct: float
    requests_per_second: float
    p95_latency_ms: float
    pending_pods: int               # pods waiting to be scheduled (node pressure)
    min_replicas: int = 1
    max_replicas: int = 20
    cpu_target_pct: float = 70.0    # HPA target CPU utilisation


@dataclass
class ScalingDecision:
    """Result of one autoscaling evaluation."""
    workload_name: str
    action: ScalingAction
    current_replicas: int
    recommended_replicas: int
    resource_pressure: ResourcePressure
    reasons: list[str]
    cost_signal: str = ""           # "reduce" | "maintain" | "increase"

    def to_dict(self) -> dict:
        return {
            "workload_name": self.workload_name,
            "action": self.action.value,
            "current_replicas": self.current_replicas,
            "recommended_replicas": self.recommended_replicas,
            "resource_pressure": self.resource_pressure.value,
            "reasons": self.reasons,
            "cost_signal": self.cost_signal,
        }


@dataclass
class ResourceBudget:
    """Cluster-wide resource budget constraints."""
    max_total_replicas: int         # across all workloads
    max_cpu_cores: float
    max_memory_gb: float
    current_total_replicas: int = 0
    current_cpu_cores: float = 0.0
    current_memory_gb: float = 0.0

    @property
    def replica_headroom(self) -> int:
        return self.max_total_replicas - self.current_total_replicas

    @property
    def cpu_headroom(self) -> float:
        return self.max_cpu_cores - self.current_cpu_cores

    def can_scale_up(self, additional_replicas: int, cpu_per_replica: float = 0.5) -> bool:
        return (
            self.replica_headroom >= additional_replicas
            and self.cpu_headroom >= additional_replicas * cpu_per_replica
        )


class GKEAutoscaler:
    """
    GKE workload autoscaler implementing HPA-style logic:
    - CPU, memory, and latency-driven scaling decisions
    - Resource budget enforcement (cluster-level cap)
    - Emergency scale for latency SLA breaches
    - Scale-down with stabilisation to avoid thrashing
    - Cost optimisation signals (over-provisioned detection)
    """

    CPU_SCALE_UP_THRESHOLD = 75.0       # > 75% CPU → consider scale up
    CPU_SCALE_DOWN_THRESHOLD = 40.0     # < 40% CPU → consider scale down
    MEMORY_CRITICAL_THRESHOLD = 85.0
    LATENCY_WARNING_MS = 800.0
    LATENCY_EMERGENCY_MS = 2000.0
    SCALE_DOWN_COOLDOWN_REPLICAS = 1    # max replicas to remove in one step (stability)

    def evaluate(
        self,
        metrics: WorkloadMetrics,
        budget: Optional[ResourceBudget] = None,
    ) -> ScalingDecision:
        reasons: list[str] = []
        resource_pressure = ResourcePressure.LOW

        # Assess resource pressure
        if metrics.cpu_utilisation_pct > 90 or metrics.memory_utilisation_pct > self.MEMORY_CRITICAL_THRESHOLD:
            resource_pressure = ResourcePressure.CRITICAL
        elif metrics.cpu_utilisation_pct > self.CPU_SCALE_UP_THRESHOLD or metrics.p95_latency_ms > self.LATENCY_WARNING_MS:
            resource_pressure = ResourcePressure.HIGH
        elif metrics.cpu_utilisation_pct > 55:
            resource_pressure = ResourcePressure.MEDIUM

        # Emergency scale: latency SLA breach
        if metrics.p95_latency_ms >= self.LATENCY_EMERGENCY_MS:
            target = min(metrics.max_replicas, metrics.current_replicas + 3)
            reasons.append(f"p95 latency {metrics.p95_latency_ms:.0f}ms >= emergency threshold {self.LATENCY_EMERGENCY_MS:.0f}ms.")
            if budget and not budget.can_scale_up(target - metrics.current_replicas):
                reasons.append("Resource budget insufficient for emergency scale — scaling to budget cap.")
                target = metrics.current_replicas + budget.replica_headroom
            return ScalingDecision(
                workload_name=metrics.workload_name,
                action=ScalingAction.EMERGENCY_SCALE,
                current_replicas=metrics.current_replicas,
                recommended_replicas=max(metrics.min_replicas, min(metrics.max_replicas, target)),
                resource_pressure=resource_pressure,
                reasons=reasons,
                cost_signal="increase",
            )

        # Pending pods → node pressure, suggest scale up
        if metrics.pending_pods > 0:
            reasons.append(f"{metrics.pending_pods} pending pods — node capacity pressure.")
            resource_pressure = max(resource_pressure, ResourcePressure.HIGH, key=lambda r: list(ResourcePressure).index(r))

        # CPU-driven scale up
        if metrics.cpu_utilisation_pct > self.CPU_SCALE_UP_THRESHOLD:
            target = min(metrics.max_replicas, metrics.desired_replicas_hpa)
            if target > metrics.current_replicas:
                reasons.append(f"CPU {metrics.cpu_utilisation_pct:.1f}% > {self.CPU_SCALE_UP_THRESHOLD}% — scale up to {target} replicas.")
                if budget and not budget.can_scale_up(target - metrics.current_replicas):
                    reasons.append("Budget constrained: scaling to headroom limit.")
                    target = metrics.current_replicas + budget.replica_headroom
                return ScalingDecision(
                    workload_name=metrics.workload_name,
                    action=ScalingAction.SCALE_UP,
                    current_replicas=metrics.current_replicas,
                    recommended_replicas=max(metrics.min_replicas, min(metrics.max_replicas, target)),
                    resource_pressure=resource_pressure,
                    reasons=reasons,
                    cost_signal="increase",
                )

        # Scale down: CPU well below target and no latency concerns
        if (
            metrics.cpu_utilisation_pct < self.CPU_SCALE_DOWN_THRESHOLD
            and metrics.p95_latency_ms < self.LATENCY_WARNING_MS
            and metrics.current_replicas > metrics.min_replicas
        ):
            target = max(metrics.min_replicas, metrics.current_replicas - self.SCALE_DOWN_COOLDOWN_REPLICAS)
            reasons.append(f"CPU {metrics.cpu_utilisation_pct:.1f}% < {self.CPU_SCALE_DOWN_THRESHOLD}% — scale down to {target} (cost saving).")
            return ScalingDecision(
                workload_name=metrics.workload_name,
                action=ScalingAction.SCALE_DOWN,
                current_replicas=metrics.current_replicas,
                recommended_replicas=target,
                resource_pressure=resource_pressure,
                reasons=reasons,
                cost_signal="reduce",
            )

        # No change
        reasons.append(f"CPU {metrics.cpu_utilisation_pct:.1f}%, p95 {metrics.p95_latency_ms:.0f}ms — within thresholds.")
        return ScalingDecision(
            workload_name=metrics.workload_name,
            action=ScalingAction.NO_CHANGE,
            current_replicas=metrics.current_replicas,
            recommended_replicas=metrics.current_replicas,
            resource_pressure=resource_pressure,
            reasons=reasons,
            cost_signal="maintain",
        )
