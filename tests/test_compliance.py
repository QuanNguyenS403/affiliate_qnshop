"""Unit tests for Compliance Guard (Meta Policies 2026, Cosine Similarity < 0.82, Shopee live check) & Circuit Breaker."""

from __future__ import annotations

from pathlib import Path
import shutil

from src.agents.compliance_guard import ComplianceGuardAgent
from src.brain import BrainLoader
from src.config import PROJECT_ROOT, Settings, load_yaml_config
from src.db.repository import AffiliateRepository, create_db_session
from src.integrations.llm_client import LLMClient
from src.integrations.shopee_client import ShopeeAffiliateClient
from src.main import build_system
from src.orchestrator.circuit_breaker import CircuitBreaker


def _copy_brain_to_tmp(tmp_path: Path) -> Path:
    dst = tmp_path / "agent_brain"
    if not dst.exists():
        shutil.copytree(PROJECT_ROOT / "agent_brain", dst)
    return dst


def _make_compliance_agent(tmp_path) -> tuple[ComplianceGuardAgent, AffiliateRepository]:
    db_url = f"sqlite:///{(tmp_path / 'test_compliance.db').as_posix()}"
    repo = AffiliateRepository(create_db_session(db_url))
    guardrails_cfg = load_yaml_config("guardrails.yaml")
    shopee = ShopeeAffiliateClient("demo_app_id", "demo_secret")
    brain = BrainLoader(brain_dir=_copy_brain_to_tmp(tmp_path))
    llm = LLMClient(brain_loader=brain)
    agent = ComplianceGuardAgent(
        shopee_client=shopee,
        llm_client=llm,
        repository=repo,
        guardrails_config=guardrails_cfg,
        operation_mode="autonomous",
        brain_loader=brain,
    )
    return agent, repo


def test_compliance_blocks_external_links_and_meta_2026_banned_phrases(tmp_path) -> None:
    agent, _ = _make_compliance_agent(tmp_path)

    # 1. External link inside main caption must be blocked
    ok_link, reasons_link = agent.check_meta_policy_layer(
        "Mua ngay nồi chiên tại https://s.shopee.vn/abc123 nhé mọi người!"
    )
    assert ok_link is False
    assert "external_link_in_caption" in reasons_link

    # 2. Engagement bait phrase must be blocked
    ok_bait, reasons_bait = agent.check_meta_policy_layer(
        "Ai thấy bài này chấm cái nhé, tag 3 người bạn vào đây để nhận mã giảm giá!"
    )
    assert ok_bait is False
    assert any("engagement_bait" in r for r in reasons_bait)

    # 3. Unsubstantiated medical/financial claims must be blocked
    ok_claim, reasons_claim = agent.check_meta_policy_layer(
        "Sản phẩm thần kỳ cam kết chữa khỏi 100% và trắng ngay lập tức sau 1 đêm."
    )
    assert ok_claim is False
    assert any("unsubstantiated_claims" in r for r in reasons_claim)

    # 4. Clean original caption without links or banned phrases passes
    ok_clean, reasons_clean = agent.check_meta_policy_layer(
        "Đánh giá chi tiết nồi chiên không dầu 6L sau 2 tuần sử dụng thực tế tại gia đình. "
        "Ưu điểm là lòng nồi chống dính dễ rửa, thông tin chi tiết mình để ở bình luận đầu tiên nhé."
    )
    assert ok_clean is True
    assert reasons_clean == []


def test_compliance_cosine_similarity_anti_duplication(tmp_path) -> None:
    agent, _ = _make_compliance_agent(tmp_path)

    recent_posts = [
        "Review thực tế máy hút bụi cầm tay không dây lực hút mạnh cho gia đình trẻ bận rộn. "
        "Thiết kế gọn nhẹ, pin dùng 40 phút, xem chi tiết ở bình luận đầu tiên nhé."
    ]
    # Almost identical copy should exceed 0.82 cosine similarity and fail
    near_duplicate = (
        "Review thực tế máy hút bụi cầm tay không dây lực hút mạnh cho gia đình trẻ bận rộn! "
        "Thiết kế gọn nhẹ, pin dùng 40 phút, xem chi tiết ở bình luận đầu tiên nhé."
    )
    passed_dup, sim_dup = agent.check_cosine_similarity_layer(
        near_duplicate, recent_captions_override=recent_posts
    )
    assert passed_dup is False
    assert sim_dup >= 0.82

    # Distinct angle/product copy has low similarity (< 0.82) and passes
    distinct_caption = (
        "So sánh bàn phím cơ không dây 3 chế độ kết nối dành cho dân văn phòng và lập trình viên: "
        "Switch gõ êm, khung nhôm chắc chắn, thời lượng pin lên tới 2 tuần."
    )
    passed_dist, sim_dist = agent.check_cosine_similarity_layer(
        distinct_caption, recent_captions_override=recent_posts
    )
    assert passed_dist is True
    assert sim_dist < 0.82


def test_circuit_breaker_trips_on_critical_meta_codes_and_reach_drop() -> None:
    guardrails_cfg = load_yaml_config("guardrails.yaml")
    cb = CircuitBreaker(guardrails_config=guardrails_cfg)
    assert cb.is_open is False

    # Trip on Meta error 368 (policy block)
    tripped = cb.record_meta_error(368, "Page temporarily restricted from posting")
    assert tripped is True
    assert cb.is_open is True
    assert cb.status == "PAUSED"

    cb.reset()
    assert cb.is_open is False

    # Trip on > 60% reach drop (recent avg 800 vs baseline 3000 -> drop_ratio = 0.7333)
    tripped_reach = cb.check_reach_health(
        "pg_giadung01",
        {"recent_avg": 800.0, "baseline_avg": 3000.0, "drop_ratio": 0.7333},
    )
    assert tripped_reach is True
    assert cb.is_open is True


def test_full_six_agent_orchestrator_pipeline_end_to_end(tmp_path) -> None:
    db_url = f"sqlite:///{(tmp_path / 'e2e_pipeline.db').as_posix()}"
    isolated_brain = _copy_brain_to_tmp(tmp_path)
    settings = Settings(
        database_url=db_url,
        operation_mode="autonomous",
        media_output_dir=tmp_path / "media",
        brain_dir=isolated_brain,
        shopee_app_id="demo_app_id",
        shopee_secret_key="demo_secret_key",
        meta_page_id="demo_page_id",
        meta_page_access_token="demo_page_token",
        llm_api_key="",
    )
    system = build_system(settings)
    # Use fast MP4 creation in unit test
    system["creative"].use_ffmpeg = False

    state = system["graph"].run_pipeline(max_posts=2)
    assert len(state["qualified_products"]) >= 2
    assert len(state["content_plans"]) == 2
    assert len(state["approved_items"]) == 2
    # Because frequency guardrail enforces 3h spacing on the same page, the first post publishes immediately
    # and the second post on the same page within 0 seconds is deferred by the 3-hour spacing guardrail!
    published_true = [r for r in state["published_results"] if r.get("published") is True]
    deferred_spacing = [
        r for r in state["published_results"] if "min_interval_not_elapsed" in str(r.get("reason"))
    ]
    assert len(published_true) >= 1
    assert len(published_true) + len(deferred_spacing) == 2
    assert state["circuit_breaker_status"] == "ACTIVE"
