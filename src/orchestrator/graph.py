"""Multi-Agent State Machine / LangGraph Orchestrator connecting all 6 specialized agents."""

from __future__ import annotations

from contextlib import nullcontext
import logging
from pathlib import Path
from typing import Any, TypedDict

from src.agents.compliance_guard import ComplianceGuardAgent
from src.agents.creative_studio import CreativeStudioAgent
from src.agents.fb_distributor import FacebookDistributorAgent
from src.agents.optimizer import AttributionOptimizerAgent
from src.agents.product_scout import ProductScoutAgent
from src.agents.strategist import CustomerStrategistAgent
from src.core.lock import ProcessFileLock
from src.orchestrator.circuit_breaker import CircuitBreaker

logger = logging.getLogger(__name__)


class AffiliateWorkflowState(TypedDict, total=False):
    page_id: str | None
    max_posts: int
    publish: bool
    qualified_products: list[dict[str, Any]]
    content_plans: list[dict[str, Any]]
    produced_items: list[dict[str, Any]]
    approved_items: list[dict[str, Any]]
    rejected_items: list[dict[str, Any]]
    published_results: list[dict[str, Any]]
    optimization_summary: dict[str, Any]
    circuit_breaker_status: str


class AffiliateOrchestratorGraph:
    """LangGraph StateGraph orchestrating Agents 1 -> 2 -> 3 <-> 4 (rewrite loop max 2) -> 5 -> 6."""

    def __init__(
        self,
        product_scout: ProductScoutAgent,
        strategist: CustomerStrategistAgent,
        creative_studio: CreativeStudioAgent,
        compliance_guard: ComplianceGuardAgent,
        fb_distributor: FacebookDistributorAgent,
        optimizer: AttributionOptimizerAgent,
        circuit_breaker: CircuitBreaker,
        max_rewrite_attempts: int = 2,
        pipeline_lock_path: Path | None = None,
    ):
        self.scout = product_scout
        self.strategist = strategist
        self.creative = creative_studio
        self.compliance = compliance_guard
        self.distributor = fb_distributor
        self.optimizer = optimizer
        self.circuit_breaker = circuit_breaker
        self.max_rewrite_attempts = max_rewrite_attempts
        self.pipeline_lock_path = Path(pipeline_lock_path) if pipeline_lock_path else None
        self._compiled_graph = self._compile_langgraph()

    def _compile_langgraph(self) -> Any:
        """Compiles the workflow as a native LangGraph StateGraph when langgraph is installed."""
        try:
            from langgraph.graph import END, START, StateGraph

            builder = StateGraph(AffiliateWorkflowState)
            builder.add_node("scout_products", self.node_scout_products)
            builder.add_node("plan_strategy", self.node_plan_strategy)
            builder.add_node("produce_and_validate", self.node_produce_and_validate)
            builder.add_node("distribute", self.node_distribute)
            builder.add_node("optimize", self.node_optimize)

            def _check_cb(state: AffiliateWorkflowState) -> str:
                return END if self.circuit_breaker.is_open else "scout_products"

            def _should_publish(state: AffiliateWorkflowState) -> str:
                return "distribute" if state.get("publish", True) else "optimize"

            builder.add_conditional_edges(START, _check_cb, {"scout_products": "scout_products", END: END})
            builder.add_edge("scout_products", "plan_strategy")
            builder.add_edge("plan_strategy", "produce_and_validate")
            builder.add_conditional_edges(
                "produce_and_validate",
                _should_publish,
                {"distribute": "distribute", "optimize": "optimize"},
            )
            builder.add_edge("distribute", "optimize")
            builder.add_edge("optimize", END)
            return builder.compile()
        except Exception:
            return None

    def node_scout_products(self, state: AffiliateWorkflowState) -> AffiliateWorkflowState:
        products = self.scout.run(page_id=state.get("page_id"))
        return {**state, "qualified_products": products}

    def node_plan_strategy(self, state: AffiliateWorkflowState) -> AffiliateWorkflowState:
        products = state.get("qualified_products", [])
        max_posts = int(state.get("max_posts", 3))
        plans = self.strategist.create_content_plan(products, max_items=max_posts)
        return {**state, "content_plans": plans}

    def node_produce_and_validate(self, state: AffiliateWorkflowState) -> AffiliateWorkflowState:
        """Runs Agent 3 (Creative) and Agent 4 (Compliance) with up to 2 automatic rewrites on failure."""
        plans = state.get("content_plans", [])
        produced: list[dict[str, Any]] = []
        approved: list[dict[str, Any]] = []
        rejected: list[dict[str, Any]] = []

        fallback_angles = ["compare", "review", "painpoint", "deal"]

        for seq, plan in enumerate(plans, start=1):
            attempt = 0
            feedback: str | None = None
            content_id: str | None = None
            current_plan = dict(plan)

            while attempt <= self.max_rewrite_attempts:
                item = self.creative.produce_content(
                    plan=current_plan,
                    seq=seq,
                    existing_content_id=content_id,
                    rewrite_attempt=attempt,
                    compliance_feedback=feedback,
                )
                content_id = str(item["content_id"])
                eval_result = self.compliance.evaluate(item)
                item["compliance_status"] = eval_result["status"]
                item["compliance_notes"] = eval_result["notes"]

                if eval_result["passed"]:
                    produced.append(item)
                    if eval_result["status"] in ("APPROVED", "NEEDS_HUMAN"):
                        approved.append(item)
                    break

                attempt += 1
                feedback = eval_result["notes"]
                if not current_plan.get("is_value_post"):
                    current_plan["angle"] = fallback_angles[attempt % len(fallback_angles)]
                logger.info(
                    "Compliance failed for %s (attempt %d/%d): %s",
                    content_id,
                    attempt,
                    self.max_rewrite_attempts,
                    feedback,
                )
            else:
                produced.append(item)
                rejected.append(item)

        return {
            **state,
            "produced_items": produced,
            "approved_items": approved,
            "rejected_items": rejected,
        }

    def node_distribute(self, state: AffiliateWorkflowState) -> AffiliateWorkflowState:
        """Runs Agent 5 (Facebook Distributor) for items with status APPROVED (or in shadow mode)."""
        results: list[dict[str, Any]] = []
        for item in state.get("approved_items", []):
            if (
                item.get("compliance_status") == "NEEDS_HUMAN"
                and self.distributor.operation_mode != "shadow"
            ):
                results.append(
                    {
                        "published": False,
                        "content_id": item["content_id"],
                        "reason": "awaiting_hitl_approval",
                    }
                )
                continue
            res = self.distributor.publish_content_item(item)
            results.append(res)
        return {**state, "published_results": results}

    def node_optimize(self, state: AffiliateWorkflowState) -> AffiliateWorkflowState:
        """Runs Agent 6 (Attribution & Self-Optimization)."""
        summary = self.optimizer.sync_and_attribute()
        return {
            **state,
            "optimization_summary": summary,
            "circuit_breaker_status": self.circuit_breaker.status,
        }

    def run_pipeline(
        self,
        page_id: str | None = None,
        max_posts: int = 3,
        publish: bool = True,
    ) -> AffiliateWorkflowState:
        """Executes the full closed-loop Multi-Agent state graph (via LangGraph if available)."""
        initial_state: AffiliateWorkflowState = {
            "page_id": page_id,
            "max_posts": max_posts,
            "publish": publish,
            "circuit_breaker_status": self.circuit_breaker.status,
        }
        if self.circuit_breaker.is_open:
            logger.warning(
                "Pipeline halted before execution: Circuit Breaker is PAUSED (%s)",
                self.circuit_breaker.trip_reason,
            )
            return initial_state

        lock_ctx = (
            ProcessFileLock(self.pipeline_lock_path, purpose="pipeline")
            if self.pipeline_lock_path is not None
            else nullcontext()
        )
        with lock_ctx:
            if self._compiled_graph is not None:
                return self._compiled_graph.invoke(initial_state)

            state = self.node_scout_products(initial_state)
            state = self.node_plan_strategy(state)
            state = self.node_produce_and_validate(state)
            if publish:
                state = self.node_distribute(state)
            state = self.node_optimize(state)
            return state
