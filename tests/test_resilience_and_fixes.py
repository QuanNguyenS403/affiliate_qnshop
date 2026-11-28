"""Comprehensive mocked tests covering M1 & M2 resilience, atomicity, retries, and edge-case fixes."""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
from decimal import Decimal
import json
import logging
from pathlib import Path
import re
import shutil
import subprocess
import sys
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from sqlalchemy.dialects import postgresql

from src.agents.compliance_guard import ComplianceGuardAgent
from src.agents.creative_studio import CreativeStudioAgent
from src.agents.fb_distributor import FacebookDistributorAgent
from src.agents.optimizer import AttributionOptimizerAgent
from src.agents.product_scout import ProductScoutAgent
from src.agents.strategist import CustomerStrategistAgent
from src.brain import BrainLoader, WeeklyReflectionEngine
from src.config import PROJECT_ROOT, Settings, load_yaml_config
from src.core.lock import ProcessFileLock, ProcessLockError
from src.db.models import PerformanceMetric
from src.db.repository import AffiliateRepository, create_db_session
from src.integrations.llm_client import LLMClient, text_cosine_similarity
from src.integrations.meta_client import (
    InstagramGraphClient,
    MetaGraphAPIError,
    MetaGraphClient,
    ThreadsGraphClient,
)
from src.integrations.notifier import Notifier
from src.integrations.shopee_client import ShopeeAffiliateClient
from src.media.reel_builder import ReelBuilder
from src.orchestrator.circuit_breaker import CircuitBreaker


def _copy_brain_to_tmp(tmp_path: Path) -> BrainLoader:
    dst = tmp_path / "agent_brain"
    if not dst.exists():
        shutil.copytree(PROJECT_ROOT / "agent_brain", dst)
    return BrainLoader(brain_dir=dst)


def _make_repo(tmp_path: Path, name: str = "test.db") -> AffiliateRepository:
    return AffiliateRepository(create_db_session(f"sqlite:///{(tmp_path / name).as_posix()}"))


# ======================================================================
# 1. MetaGraphClient Fixes
# ======================================================================


def test_meta_publish_reel_normalizes_bare_post_id_and_preserves_qualified(tmp_path: Path) -> None:
    video = tmp_path / "reel.mp4"
    video.write_bytes(b"\x00\x00\x00\x18ftypmp42")

    returned_post_id = "122101840575561925"

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if url.endswith("/video_reels"):
            body = request.content.decode("utf-8")
            if "upload_phase=start" in body:
                return httpx.Response(
                    200,
                    json={
                        "video_id": "2616305868866260",
                        "upload_url": "https://rupload.facebook.com/video-upload/v25.0/2616305868866260",
                    },
                )
            return httpx.Response(200, json={"success": True, "post_id": returned_post_id})
        if "rupload.facebook.com" in url:
            return httpx.Response(200, json={"success": True})
        return httpx.Response(404, json={"error": {"message": "not found"}})

    meta = MetaGraphClient(
        page_id="1426497963891348",
        page_access_token="live_tok",
        transport=httpx.MockTransport(handler),
    )

    res_bare = meta.publish_reel("Caption 1", video)
    assert res_bare["post_id"] == "1426497963891348_122101840575561925"

    returned_post_id = "1426497963891348_999888777"
    res_qual = meta.publish_reel("Caption 2", video)
    assert res_qual["post_id"] == "1426497963891348_999888777"


def test_meta_publish_photo_and_carousel_qualify_bare_ids(tmp_path: Path) -> None:
    img1 = tmp_path / "a.jpg"
    img2 = tmp_path / "b.png"
    img1.write_bytes(b"\xff\xd8\xff\xe0jpg")
    img2.write_bytes(b"\x89PNG\r\n\x1a\npng")

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/photos"):
            return httpx.Response(200, json={"id": "555001", "post_id": "555002"})
        if request.url.path.endswith("/feed"):
            return httpx.Response(200, json={"id": "666001"})
        return httpx.Response(404)

    meta = MetaGraphClient(
        page_id="pg100",
        page_access_token="live_tok",
        transport=httpx.MockTransport(handler),
    )
    photo_res = meta.publish_photo_post("Photo cap", img1)
    assert photo_res["post_id"] == "pg100_555002"

    carousel_res = meta.publish_carousel_post("Carousel cap", [img1, img2])
    assert carousel_res["id"] == "pg100_666001"


def test_meta_post_comment_purity_and_opt_in_qualify() -> None:
    paths: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        paths.append(request.url.path)
        return httpx.Response(200, json={"id": "cmt_1"})

    meta = MetaGraphClient(
        page_id="pg100",
        page_access_token="live_tok",
        transport=httpx.MockTransport(handler),
    )
    meta.post_comment("555666777", "Reply text")
    meta.post_comment("122101840575561925", "First comment", qualify_post_id=True)

    assert paths == [
        "/v25.0/555666777/comments",
        "/v25.0/pg100_122101840575561925/comments",
    ]


def test_meta_publish_reel_missing_video_raises_file_not_found(tmp_path: Path) -> None:
    meta = MetaGraphClient(
        page_id="pg100",
        page_access_token="live_tok",
        transport=httpx.MockTransport(lambda _: httpx.Response(200, json={})),
    )
    with pytest.raises(FileNotFoundError, match="missing.mp4"):
        meta.publish_reel("Caption", tmp_path / "missing.mp4")


def test_meta_raise_for_meta_error_preserves_subcode_user_msg_fbtrace() -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(
            400,
            json={
                "error": {
                    "code": 12,
                    "error_subcode": 2069016,
                    "message": "(#12) singular statuses API is deprecated",
                    "error_user_msg": "Please use page-qualified ID",
                    "fbtrace_id": "TraceXYZ987",
                }
            },
        )

    meta = MetaGraphClient(
        page_id="pg100",
        page_access_token="live_tok",
        transport=httpx.MockTransport(handler),
    )
    with pytest.raises(MetaGraphAPIError) as exc_info:
        meta.post_comment("12210184", "hello")
    err = exc_info.value
    assert err.error_code == 12
    assert err.error_subcode == 2069016
    assert err.error_user_msg == "Please use page-qualified ID"
    assert err.fbtrace_id == "TraceXYZ987"
    assert "fbtrace_id=TraceXYZ987" in str(err)


# ======================================================================
# 2. FacebookDistributorAgent Atomicity, Guardrails & Comment Bot
# ======================================================================


def test_distributor_persists_before_sleep_and_comment_failure_preserves_row(tmp_path: Path) -> None:
    repo = _make_repo(tmp_path, "dist_atomic.db")
    img = tmp_path / "card.png"
    img.write_bytes(b"\x89PNG\r\n\x1a\npng")

    repo.save_content_item(
        {
            "content_id": "cid_atomic_001",
            "item_id": None,
            "page_id": "pg_giadung01",
            "format": "photo",
            "angle": "review",
            "caption": "Test caption",
            "first_comment_text": "Link: https://s.shopee.vn/x",
            "short_link": "https://s.shopee.vn/x",
            "media_paths": [img.as_posix()],
            "compliance_status": "APPROVED",
        }
    )

    observed_during_sleep: dict[str, int] = {}

    def sleep_spy(sec: float) -> None:
        counts = repo.get_daily_post_counts("pg_giadung01")
        observed_during_sleep["total_posts_24h"] = counts["total_posts_24h"]

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/photos"):
            return httpx.Response(200, json={"id": "9001", "post_id": "9002"})
        if request.url.path.endswith("/comments"):
            # Must already be persisted in DB before comment call
            assert repo.get_daily_post_counts("pg_giadung01")["total_posts_24h"] == 1
            return httpx.Response(
                400,
                json={"error": {"code": 12, "message": "singular statuses deprecated"}},
            )
        return httpx.Response(404)

    meta = MetaGraphClient("pg100", "live_tok", transport=httpx.MockTransport(handler))
    shopee = ShopeeAffiliateClient("demo_app_id", "demo_secret")
    llm = LLMClient()
    cb = CircuitBreaker({"circuit_breaker": {"critical_meta_error_codes": [368], "max_consecutive_api_failures": 3}})
    dist = FacebookDistributorAgent(
        meta_client=meta,
        shopee_client=shopee,
        llm_client=llm,
        repository=repo,
        guardrails_config={"frequency_limits": {"min_interval_hours": 3.0}},
        circuit_breaker=cb,
        operation_mode="autonomous",
        simulate_delay=True,
        sleep_fn=sleep_spy,
    )

    res = dist.publish_content_item(
        {
            "content_id": "cid_atomic_001",
            "page_id": "pg_giadung01",
            "format": "photo",
            "caption": "Test caption",
            "first_comment_text": "Link: https://s.shopee.vn/x",
            "media_paths": [img.as_posix()],
        }
    )

    assert observed_during_sleep["total_posts_24h"] == 1
    assert res["published"] is True
    assert res["comment_posted"] is False
    assert res["fb_post_id"] == "pg100_9002"
    assert res["first_comment_id"] is None
    assert res["comment_error"] == "meta_api_error:12"
    assert cb.consecutive_failures == 1

    posts = repo.get_active_published_posts(days=1)
    assert len(posts) == 1
    orig_published_at = posts[0].published_at
    assert posts[0].first_comment_id is None

    updated = repo.update_first_comment_id("pg100_9002", "cmt_backfill_1")
    assert updated is not None
    assert updated.first_comment_id == "cmt_backfill_1"
    assert updated.published_at == orig_published_at

    # Comment error 368 trips circuit breaker immediately while post stays persisted
    repo.save_content_item(
        {
            "content_id": "cid_atomic_002",
            "item_id": None,
            "page_id": "pg_giadung02",
            "format": "photo",
            "angle": "review",
            "caption": "Test caption 2",
            "first_comment_text": "Link: https://s.shopee.vn/y",
            "short_link": "https://s.shopee.vn/y",
            "media_paths": [img.as_posix()],
            "compliance_status": "APPROVED",
        }
    )

    def handler_368(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/photos"):
            return httpx.Response(200, json={"id": "9003", "post_id": "9004"})
        if request.url.path.endswith("/comments"):
            return httpx.Response(403, json={"error": {"code": 368, "message": "Action blocked"}})
        return httpx.Response(404)

    dist.meta = MetaGraphClient("pg100", "live_tok", transport=httpx.MockTransport(handler_368))
    res_368 = dist.publish_content_item(
        {
            "content_id": "cid_atomic_002",
            "page_id": "pg_giadung02",
            "format": "photo",
            "caption": "Test caption 2",
            "first_comment_text": "Link: https://s.shopee.vn/y",
            "media_paths": [img.as_posix()],
        }
    )
    assert res_368["published"] is True
    assert res_368["comment_posted"] is False
    assert res_368["comment_error"] == "meta_api_error:368"
    assert cb.is_open is True


def test_distributor_reel_code_12_falls_back_once_to_video_id(tmp_path: Path) -> None:
    repo = _make_repo(tmp_path, "dist_reel_fb.db")
    video = tmp_path / "reel.mp4"
    video.write_bytes(b"\x00\x00\x00\x18ftypmp42")
    repo.save_content_item(
        {
            "content_id": "cid_reel_fb_001",
            "item_id": None,
            "page_id": "pg_giadung01",
            "format": "reel",
            "angle": "painpoint",
            "caption": "Reel caption",
            "first_comment_text": "Link: https://s.shopee.vn/r",
            "short_link": "https://s.shopee.vn/r",
            "media_paths": [video.as_posix()],
            "compliance_status": "APPROVED",
        }
    )

    comment_targets: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if url.endswith("/video_reels"):
            body = request.content.decode("utf-8")
            if "upload_phase=start" in body:
                return httpx.Response(
                    200,
                    json={"video_id": "vid_777", "upload_url": "https://rupload.facebook.com/video-upload/v25.0/vid_777"},
                )
            return httpx.Response(200, json={"success": True, "post_id": "12210184"})
        if "rupload.facebook.com" in url:
            return httpx.Response(200, json={"success": True})
        if request.url.path.endswith("/comments"):
            comment_targets.append(request.url.path)
            if "/pg100_12210184/" in request.url.path:
                return httpx.Response(400, json={"error": {"code": 12, "message": "deprecated"}})
            return httpx.Response(200, json={"id": "cmt_via_vid"})
        return httpx.Response(404)

    sleeps: list[float] = []
    meta = MetaGraphClient("pg100", "live_tok", transport=httpx.MockTransport(handler))
    dist = FacebookDistributorAgent(
        meta_client=meta,
        shopee_client=ShopeeAffiliateClient("demo_app_id", "demo_secret"),
        llm_client=LLMClient(),
        repository=repo,
        guardrails_config={"frequency_limits": {}},
        circuit_breaker=CircuitBreaker({"circuit_breaker": {}}),
        operation_mode="autonomous",
        simulate_delay=False,
        sleep_fn=sleeps.append,
    )

    res = dist.publish_content_item(
        {
            "content_id": "cid_reel_fb_001",
            "page_id": "pg_giadung01",
            "format": "reel",
            "caption": "Reel caption",
            "first_comment_text": "Link: https://s.shopee.vn/r",
            "media_paths": [video.as_posix()],
        }
    )
    assert comment_targets == ["/v25.0/pg100_12210184/comments", "/v25.0/vid_777/comments"]
    assert res["published"] is True
    assert res["comment_posted"] is True
    assert res["first_comment_id"] == "cmt_via_vid"
    # MockTransport must NOT trigger live 45-120s sleep
    assert sleeps == []
    posts = repo.get_active_published_posts(days=1)
    assert posts[0].first_comment_id == "cmt_via_vid"


def test_distributor_ig_threads_error_isolation(tmp_path: Path) -> None:
    repo = _make_repo(tmp_path, "dist_iso.db")
    img = tmp_path / "p.jpg"
    img.write_bytes(b"\xff\xd8\xff\xe0jpg")
    repo.save_content_item(
        {
            "content_id": "cid_iso_001",
            "item_id": None,
            "page_id": "pg_giadung01",
            "format": "photo",
            "angle": "review",
            "caption": "Cap",
            "first_comment_text": "First cmt",
            "short_link": "",
            "media_paths": [img.as_posix()],
            "compliance_status": "APPROVED",
        }
    )

    meta = MetaGraphClient("pg100", "demo_page_token")
    ig = InstagramGraphClient(
        "ig1",
        "live_ig",
        transport=httpx.MockTransport(lambda _: httpx.Response(500, json={"error": {"message": "IG outage"}})),
    )
    threads = ThreadsGraphClient(
        "th1",
        "live_th",
        transport=httpx.MockTransport(lambda _: httpx.Response(500, json={"error": {"message": "Threads outage"}})),
    )
    dist = FacebookDistributorAgent(
        meta_client=meta,
        shopee_client=ShopeeAffiliateClient("demo_app_id", "demo_secret"),
        llm_client=LLMClient(),
        repository=repo,
        guardrails_config={"frequency_limits": {}},
        circuit_breaker=CircuitBreaker({"circuit_breaker": {}}),
        operation_mode="autonomous",
        ig_client=ig,
        threads_client=threads,
    )
    res = dist.publish_content_item(
        {
            "content_id": "cid_iso_001",
            "page_id": "pg_giadung01",
            "format": "photo",
            "caption": "Cap",
            "first_comment_text": "First cmt",
            "media_paths": [img.as_posix()],
            "platforms": ["facebook", "instagram", "threads"],
        }
    )
    assert res["published"] is True
    assert res["comment_posted"] is True
    assert res["instagram"]["published"] is False
    assert res["threads"]["published"] is False


def test_poll_and_reply_comments_skips_ig_threads_first_and_self_comments(tmp_path: Path) -> None:
    repo = _make_repo(tmp_path, "poll_comments.db")
    repo.upsert_product(
        {
            "item_id": 5001,
            "shop_id": 6001,
            "shop_name": "Mall",
            "shop_type": 1,
            "product_name": "Bình giữ nhiệt",
            "price_min": 199000,
        }
    )
    repo.save_content_item(
        {
            "content_id": "cid_poll_001",
            "item_id": 5001,
            "page_id": "pg_giadung01",
            "format": "reel",
            "angle": "review",
            "caption": "Cap",
            "first_comment_text": "Link",
            "short_link": "https://s.shopee.vn/x",
            "media_paths": [],
            "compliance_status": "APPROVED",
        }
    )
    repo.record_published_post("ig:999", "cid_poll_001", "pg_giadung01")
    repo.record_published_post("threads:888", "cid_poll_001", "pg_giadung01")
    repo.record_published_post("pg100_777", "cid_poll_001", "pg_giadung01", first_comment_id="cmt_first")

    fetched_posts: list[str] = []
    replied_targets: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "GET" and request.url.path.endswith("/comments"):
            fetched_posts.append(request.url.path)
            return httpx.Response(
                200,
                json={
                    "data": [
                        {"id": "cmt_first", "message": "Link mua ở đây", "from": {"id": "other"}, "comment_count": 0},
                        {"id": "cmt_self", "message": "Mình gửi bạn link", "from": {"id": "pg100"}, "comment_count": 0},
                        {"id": "cmt_user", "message": "Giá bao nhiêu ạ?", "from": {"id": "user_99"}, "comment_count": 0},
                    ]
                },
            )
        if request.method == "POST" and request.url.path.endswith("/comments"):
            replied_targets.append(request.url.path)
            return httpx.Response(200, json={"id": "reply_1"})
        return httpx.Response(404)

    dist = FacebookDistributorAgent(
        meta_client=MetaGraphClient("pg100", "live_tok", transport=httpx.MockTransport(handler)),
        shopee_client=ShopeeAffiliateClient("demo_app_id", "demo_secret"),
        llm_client=LLMClient(),
        repository=repo,
        guardrails_config={"frequency_limits": {"auto_reply_cooldown_sec": 0}},
        circuit_breaker=CircuitBreaker({"circuit_breaker": {}}),
        operation_mode="autonomous",
    )
    replies = dist.poll_and_reply_comments()
    assert fetched_posts == ["/v25.0/pg100_777/comments"]
    assert replied_targets == ["/v25.0/cmt_user/comments"]
    assert len(replies) == 1
    assert replies[0]["comment_id"] == "cmt_user"


def test_frequency_guardrail_3h_interval_naive_sqlite_datetime(tmp_path: Path) -> None:
    repo = _make_repo(tmp_path, "guardrail_3h.db")
    repo.save_content_item(
        {
            "content_id": "cid_g3h_001",
            "item_id": None,
            "page_id": "pg_giadung01",
            "format": "reel",
            "angle": "value",
            "caption": "Cap",
            "first_comment_text": "Cmt",
            "short_link": "",
            "media_paths": [],
            "compliance_status": "APPROVED",
        }
    )
    # Naive UTC datetime as SQLite returns
    now_aware = datetime(2026, 11, 28, 10, 0, 0, tzinfo=timezone.utc)
    pub_2h50m_ago = datetime(2026, 11, 28, 7, 10, 0)  # 2.83h ago
    repo.record_published_post("pg100_1", "cid_g3h_001", "pg_giadung01", published_at=pub_2h50m_ago)

    dist = FacebookDistributorAgent(
        meta_client=MetaGraphClient("pg100", "demo_page_token"),
        shopee_client=ShopeeAffiliateClient("demo_app_id", "demo_secret"),
        llm_client=LLMClient(),
        repository=repo,
        guardrails_config={"frequency_limits": {"min_interval_hours": 3.0}},
        circuit_breaker=CircuitBreaker({"circuit_breaker": {}}),
    )

    ok_block, reason_block = dist.check_frequency_guardrails("pg_giadung01", "reel", now=now_aware)
    assert ok_block is False
    assert "min_interval_not_elapsed" in reason_block

    ok_pass, reason_pass = dist.check_frequency_guardrails(
        "pg_giadung01", "reel", now=now_aware + timedelta(minutes=15)
    )
    assert ok_pass is True
    assert reason_pass == "ok"


# ======================================================================
# 3. ProcessFileLock
# ======================================================================


def test_process_file_lock_blocks_concurrent_acquisition_and_releases_on_exit(tmp_path: Path) -> None:
    lock_path = tmp_path / "daemon.lock"
    with ProcessFileLock(lock_path, purpose="daemon"):
        # Cross-process acquisition must fail while held
        proc = subprocess.run(
            [
                sys.executable,
                "-c",
                (
                    "import sys; from src.core.lock import ProcessFileLock, ProcessLockError; "
                    f"p = r'{lock_path}';\n"
                    "try:\n"
                    "    ProcessFileLock(p, purpose='daemon').acquire()\n"
                    "except ProcessLockError:\n"
                    "    sys.exit(42)\n"
                    "sys.exit(1)"
                ),
            ],
            cwd=str(PROJECT_ROOT),
            capture_output=True,
            text=True,
        )
        assert proc.returncode == 42, f"Expected lock contention exit 42, got {proc.returncode}: {proc.stderr}"

    # After context exit, acquisition succeeds cleanly
    with ProcessFileLock(lock_path, purpose="daemon") as lock2:
        assert lock2.lock_path.exists()


# ======================================================================
# 4. CreativeStudio & Repository Integrity
# ======================================================================


def test_creative_studio_generate_content_id_uniqueness_and_format() -> None:
    ids = [CreativeStudioAgent.generate_content_id(seq=1) for _ in range(25)]
    assert len(set(ids)) == 25
    pattern = re.compile(r"^cid_\d{8}_\d{6}_\d{2}_[0-9a-f]{4}$")
    for cid in ids:
        assert len(cid) <= 50
        assert pattern.match(cid), f"Unexpected content_id format: {cid}"


def test_repository_save_content_item_allows_none_and_blocks_published_overwrite(tmp_path: Path) -> None:
    repo = _make_repo(tmp_path, "repo_save.db")
    repo.upsert_product(
        {
            "item_id": 12345,
            "shop_id": 999,
            "shop_name": "Mall",
            "shop_type": 1,
            "product_name": "Đèn bàn",
            "price_min": 200000,
        }
    )
    repo.save_content_item(
        {
            "content_id": "cid_save_001",
            "item_id": 12345,
            "page_id": "pg_giadung01",
            "format": "photo",
            "angle": "review",
            "caption": "Original",
            "first_comment_text": "Link",
            "short_link": "https://s.shopee.vn/x",
            "media_paths": [],
            "compliance_status": "PENDING",
            "compliance_notes": "Initial note",
        }
    )
    updated = repo.save_content_item(
        {
            "content_id": "cid_save_001",
            "item_id": None,
            "page_id": "pg_giadung01",
            "format": "reel",
            "angle": "value",
            "caption": "Value updated",
            "first_comment_text": "Thanks",
            "short_link": "",
            "media_paths": [],
            "compliance_status": "APPROVED",
            "compliance_notes": None,
        }
    )
    assert updated.item_id is None
    assert updated.compliance_notes is None

    repo.record_published_post("pg100_1", "cid_save_001", "pg_giadung01")
    with pytest.raises(ValueError, match="Cannot overwrite already-published"):
        repo.save_content_item(
            {
                "content_id": "cid_save_001",
                "page_id": "pg_giadung01",
                "format": "reel",
                "angle": "value",
                "caption": "Overwrite attempt",
                "first_comment_text": "No",
                "short_link": "",
            }
        )


def test_repository_get_approved_unpublished_content_filters_age_page_and_demo_links(tmp_path: Path) -> None:
    repo = _make_repo(tmp_path, "repo_queue.db")
    base = {
        "item_id": None,
        "format": "photo",
        "angle": "review",
        "caption": "Cap",
        "first_comment_text": "Cmt",
        "media_paths": [],
        "compliance_status": "APPROVED",
    }
    repo.save_content_item({**base, "content_id": "cid_valid", "page_id": "pg_giadung01", "short_link": "https://s.shopee.vn/an_redir?x=1"})
    repo.save_content_item({**base, "content_id": "cid_demo", "page_id": "pg_giadung01", "short_link": "https://s.shopee.vn/aff_12345678"})
    repo.save_content_item({**base, "content_id": "cid_other_page", "page_id": "pg_congnghe01", "short_link": "https://s.shopee.vn/an_redir?x=2"})
    repo.save_content_item({**base, "content_id": "cid_stale", "page_id": "pg_giadung01", "short_link": "https://s.shopee.vn/an_redir?x=3"})

    # Make cid_stale 72h old
    with repo.session_factory() as session:
        from src.db.models import ContentItem

        stale_obj = session.get(ContentItem, "cid_stale")
        assert stale_obj is not None
        stale_obj.created_at = datetime.now(timezone.utc) - timedelta(hours=72)
        session.commit()

    items = repo.get_approved_unpublished_content(page_id="pg_giadung01", max_age_hours=48)
    assert [i.content_id for i in items] == ["cid_valid"]


def test_repository_hour_slot_uses_asia_ho_chi_minh_timezone(tmp_path: Path) -> None:
    repo = _make_repo(tmp_path, "repo_tz.db")
    repo.save_content_item(
        {
            "content_id": "cid_tz_001",
            "item_id": None,
            "page_id": "pg_giadung01",
            "format": "reel",
            "angle": "value",
            "caption": "Cap",
            "first_comment_text": "Cmt",
            "short_link": "",
            "media_paths": [],
            "compliance_status": "APPROVED",
        }
    )
    # 06:25 UTC == 13:25 Asia/Ho_Chi_Minh -> hour_slot "13:00"
    repo.record_published_post(
        "pg100_tz",
        "cid_tz_001",
        "pg_giadung01",
        published_at=datetime(2026, 11, 28, 6, 25, 0),
    )
    repo.record_performance_metric(
        {
            "fb_post_id": "pg100_tz",
            "impressions": 100,
            "reach": 80,
            "engagements": 5,
            "shopee_clicks": 2,
            "shopee_orders": 0,
            "net_commission_vnd": 0.0,
        }
    )
    records = repo.get_performance_records_for_optimization(days=30)
    assert len(records) == 1
    assert records[0]["hour_slot"] == "13:00"


def test_repository_record_performance_metric_computes_epc_on_sqlite(tmp_path: Path) -> None:
    repo = _make_repo(tmp_path, "repo_epc.db")
    repo.save_content_item(
        {
            "content_id": "cid_epc_1",
            "item_id": None,
            "page_id": "pg_giadung01",
            "format": "photo",
            "angle": "review",
            "caption": "Cap",
            "first_comment_text": "Link",
            "short_link": "https://s.shopee.vn/x",
            "media_paths": [],
            "compliance_status": "APPROVED",
        }
    )
    repo.record_published_post("pg100_epc1", "cid_epc_1", "pg_giadung01")
    metric = repo.record_performance_metric(
        {
            "fb_post_id": "pg100_epc1",
            "impressions": 500,
            "reach": 400,
            "engagements": 20,
            "shopee_clicks": 10,
            "shopee_orders": 2,
            "cancelled_orders": 0,
            "net_commission_vnd": 35000.0,
        }
    )
    assert float(metric.epc_vnd) == 3500.00


def test_repository_record_performance_metric_postgresql_excludes_epc_and_sqlite_persists(
    tmp_path: Path,
) -> None:
    captured_stmts: list[Any] = []
    expected_metric = PerformanceMetric(
        id=42,
        fb_post_id="pg100_pg1",
        impressions=500,
        reach=400,
        engagements=20,
        shopee_clicks=10,
        shopee_orders=2,
        cancelled_orders=0,
        net_commission_vnd=Decimal("35000.00"),
        epc_vnd=Decimal("3500.00"),
    )

    class _FakeScalarResult:
        def scalar_one(self) -> int:
            return 42

    class _FakePGSession:
        bind = SimpleNamespace(dialect=SimpleNamespace(name="postgresql"))

        def __enter__(self) -> _FakePGSession:
            return self

        def __exit__(self, *args: object) -> None:
            return None

        def execute(self, stmt: Any) -> _FakeScalarResult:
            captured_stmts.append(stmt)
            return _FakeScalarResult()

        def commit(self) -> None:
            return None

        def get(self, model: Any, pk: int) -> PerformanceMetric | None:
            if model is PerformanceMetric and pk == 42:
                return expected_metric
            return None

    pg_repo = AffiliateRepository(lambda: _FakePGSession())  # type: ignore[arg-type]
    pg_metric = pg_repo.record_performance_metric(
        {
            "fb_post_id": "pg100_pg1",
            "impressions": 500,
            "reach": 400,
            "engagements": 20,
            "shopee_clicks": 10,
            "shopee_orders": 2,
            "cancelled_orders": 0,
            "net_commission_vnd": 35000.0,
        }
    )
    assert pg_metric.id == 42
    assert len(captured_stmts) == 1

    compiled = captured_stmts[0].compile(dialect=postgresql.dialect())
    sql_str = str(compiled)
    assert "INSERT INTO performance_metrics" in sql_str
    assert "epc_vnd" not in sql_str
    assert "epc_vnd" not in compiled.params
    assert "RETURNING performance_metrics.id" in sql_str

    # SQLite continues to compute and persist epc_vnd accurately
    sqlite_repo = _make_repo(tmp_path, "repo_pg_vs_sqlite_epc.db")
    sqlite_repo.save_content_item(
        {
            "content_id": "cid_epc_sqlite_1",
            "item_id": None,
            "page_id": "pg_giadung01",
            "format": "photo",
            "angle": "review",
            "caption": "Cap",
            "first_comment_text": "Link",
            "short_link": "https://s.shopee.vn/x",
            "media_paths": [],
            "compliance_status": "APPROVED",
        }
    )
    sqlite_repo.record_published_post("pg100_sql_1", "cid_epc_sqlite_1", "pg_giadung01")
    m_pos = sqlite_repo.record_performance_metric(
        {
            "fb_post_id": "pg100_sql_1",
            "impressions": 500,
            "reach": 400,
            "engagements": 20,
            "shopee_clicks": 10,
            "shopee_orders": 2,
            "cancelled_orders": 0,
            "net_commission_vnd": 35000.0,
        }
    )
    assert m_pos.epc_vnd == Decimal("3500.00")

    m_zero = sqlite_repo.record_performance_metric(
        {
            "fb_post_id": "pg100_sql_1",
            "impressions": 100,
            "reach": 80,
            "engagements": 3,
            "shopee_clicks": 0,
            "shopee_orders": 0,
            "cancelled_orders": 0,
            "net_commission_vnd": 0.0,
        }
    )
    assert m_zero.epc_vnd == Decimal("0.00")

    with sqlite_repo.session_factory() as session:
        persisted_pos = session.get(PerformanceMetric, m_pos.id)
        persisted_zero = session.get(PerformanceMetric, m_zero.id)
        assert persisted_pos is not None and persisted_pos.epc_vnd == Decimal("3500.00")
        assert persisted_zero is not None and persisted_zero.epc_vnd == Decimal("0.00")


# ======================================================================
# 5. LLMClient Retry, Header Auth, JSON Parsing & Value Prompt
# ======================================================================


def test_llm_client_retries_503_then_succeeds_and_uses_header_auth() -> None:
    attempts = 0
    seen_urls: list[str] = []
    seen_headers: list[str | None] = []
    sleeps: list[float] = []

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        seen_urls.append(str(request.url))
        seen_headers.append(request.headers.get("x-goog-api-key"))
        if attempts <= 2:
            return httpx.Response(503, json={"error": {"message": "Service Unavailable"}})
        payload = {
            "caption": "Sáng dậy vội đi làm mà mặt bàn bám đầy bụi mịn?\n\nMình dùng máy hút mini 2 tuần nay thấy ổn, giá 249.000đ.\n\nNhược điểm là pin tầm 20 phút, link mình để ở bình luận nhé.",
            "pros": ["Gọn nhẹ", "Hút sạch", "Giá 249k"],
            "cons": ["Pin 20 phút", "Hộp bụi nhỏ"],
            "script_lines": ["Hook", "Demo", "Catch", "CTA"],
        }
        fenced = f"```json\n{json.dumps(payload, ensure_ascii=False)}\n```"
        return httpx.Response(
            200,
            json={"candidates": [{"content": {"parts": [{"text": fenced}]}}]},
        )

    llm = LLMClient(
        api_key="super_secret_gemini_key",
        model="gemini-3.5-flash-lite",
        transport=httpx.MockTransport(handler),
        max_retries=3,
        sleep_fn=sleeps.append,
    )
    res = llm.generate_content_draft(
        product={"product_name": "Máy hút bụi", "price_min": 249000},
        page_cfg={"page_key": "pg_giadung01", "name": "QNShop"},
        angle="painpoint",
        format_type="reel",
        short_link="https://s.shopee.vn/test",
    )

    assert attempts == 3
    assert len(sleeps) == 2
    assert all("?key=" not in u for u in seen_urls)
    assert all(h == "super_secret_gemini_key" for h in seen_headers)
    assert res["pros"] == ["Gọn nhẹ", "Hút sạch", "Giá 249k"]
    assert res["first_comment_text"] == "Link sản phẩm chính hãng mình để ở đây nhé: https://s.shopee.vn/test"


def test_llm_client_429_honors_retry_after_and_timeout_retries() -> None:
    calls = 0
    sleeps: list[float] = []

    def handler(_: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            return httpx.Response(429, headers={"Retry-After": "2"}, json={"error": {"message": "Rate limit"}})
        if calls == 2:
            raise httpx.ReadTimeout("timed out")
        return httpx.Response(
            200,
            json={"candidates": [{"content": {"parts": [{"text": "OK reply"}]}}]},
        )

    llm = LLMClient(
        api_key="live_key",
        transport=httpx.MockTransport(handler),
        max_retries=3,
        sleep_fn=sleeps.append,
    )
    text = llm.generate_raw_text("Hello")
    assert text == "OK reply"
    assert calls == 3
    assert sleeps[0] == 2.0
    assert len(sleeps) == 2


def test_llm_client_exhausts_retries_logs_warning_and_falls_back_safely(caplog: pytest.LogCaptureFixture) -> None:
    calls = 0
    sleeps: list[float] = []

    def handler(_: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(503, json={"error": {"message": "Overloaded"}})

    llm = LLMClient(
        api_key="secret_tok_abc",
        transport=httpx.MockTransport(handler),
        max_retries=2,
        sleep_fn=sleeps.append,
    )
    with caplog.at_level(logging.WARNING):
        draft = llm.generate_content_draft(
            product={"product_name": "Nồi chiên", "price_min": 500000},
            page_cfg={"page_key": "pg_giadung01", "name": "QNShop"},
            angle="review",
            format_type="photo",
            short_link="https://s.shopee.vn/ok",
        )
        reply = llm.generate_comment_reply("Giá bao nhiêu?", "Nồi chiên", 500000, "https://s.shopee.vn/ok")

    assert calls == 6  # (1 + 2 retries) * 2 calls
    assert len(sleeps) == 4
    assert "Nồi chiên" in draft["caption"]
    assert "https://s.shopee.vn/ok" in reply
    assert "secret_tok_abc" not in caplog.text
    assert "retrying" in caplog.text.lower()
    assert "falling back" in caplog.text.lower()


def test_llm_client_invalid_json_schema_falls_back_with_warning(caplog: pytest.LogCaptureFixture) -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        bad_json = json.dumps({"caption": "Valid caption", "pros": "not_a_list", "cons": [], "script_lines": []})
        return httpx.Response(200, json={"candidates": [{"content": {"parts": [{"text": bad_json}]}}]})

    llm = LLMClient(api_key="live_key", transport=httpx.MockTransport(handler), max_retries=0)
    with caplog.at_level(logging.WARNING):
        draft = llm.generate_content_draft(
            product={"product_name": "Bình giữ nhiệt", "price_min": 199000},
            page_cfg={"page_key": "pg_giadung01", "name": "QNShop"},
            angle="compare",
            format_type="carousel",
            short_link="https://s.shopee.vn/c",
        )
    assert isinstance(draft["pros"], list)
    assert "falling back" in caplog.text.lower()


def test_value_post_omits_product_pitch_in_gemini_prompt_and_varies_fallbacks(tmp_path: Path) -> None:
    captured_prompts: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        captured_prompts.append(body["contents"][0]["parts"][0]["text"])
        resp_json = {
            "caption": "Cuối ngày mệt nhoài mà nhà vẫn bừa bộn?\n\nMình chỉ mất 15 phút mỗi tối nhờ 2 thói quen gọn gàng.\n\nLưu ý nhỏ là 2 ngày đầu hơi tốn công phân loại đồ một chút.",
            "pros": ["Gọn nhanh 15 phút", "Dễ áp dụng", "Thoáng nhà"],
            "cons": ["2 ngày đầu hơi mất công", "Cần giữ thói quen"],
            "script_lines": ["Mẹo 15 phút", "Bước 1", "Bước 2", "Bạn thử chưa?"],
        }
        return httpx.Response(200, json={"candidates": [{"content": {"parts": [{"text": json.dumps(resp_json)}]}}] })

    brain = _copy_brain_to_tmp(tmp_path)
    llm = LLMClient(api_key="live_key", transport=httpx.MockTransport(handler), brain_loader=brain)

    draft = llm.generate_content_draft(
        product={
            "item_id": 999,
            "product_name": "Ốp Lưng iPhone 16 Pro Max Siêu Mỏng",
            "price_min": 199000,
            "shop_name": "Case Official",
        },
        page_cfg={"page_key": "pg_giadung01", "name": "QNShop"},
        angle="value",
        format_type="reel",
        short_link="",
        is_value_post=True,
    )
    assert len(captured_prompts) == 1
    assert "Ốp Lưng iPhone 16" not in captured_prompts[0]
    assert "KHÔNG quảng cáo" in captured_prompts[0]
    assert "bình luận xem link" in captured_prompts[0]
    assert "Cảm ơn" in draft["first_comment_text"]

    # Strategist creates non-promoted context when is_value=True
    repo = _make_repo(tmp_path, "strat_val.db")
    for item_id in (1, 2):
        repo.upsert_product(
            {
                "item_id": item_id,
                "shop_id": 20,
                "shop_name": "Mall",
                "shop_type": 1,
                "product_name": f"SP {item_id}",
                "price_min": 200000,
            }
        )
    repo.save_content_item(
        {
            "content_id": "cid_p1", "item_id": 1, "page_id": "pg_giadung01", "format": "reel",
            "angle": "review", "caption": "a", "first_comment_text": "b", "short_link": "https://s.shopee.vn/1",
            "media_paths": [], "compliance_status": "APPROVED",
        }
    )
    repo.save_content_item(
        {
            "content_id": "cid_p2", "item_id": 2, "page_id": "pg_giadung01", "format": "photo",
            "angle": "deal", "caption": "a", "first_comment_text": "b", "short_link": "https://s.shopee.vn/2",
            "media_paths": [], "compliance_status": "APPROVED",
        }
    )
    repo.record_published_post("pg100_a", "cid_p1", "pg_giadung01")
    repo.record_published_post("pg100_b", "cid_p2", "pg_giadung01")
    strategist = CustomerStrategistAgent(repo, load_yaml_config("pages.yaml"), load_yaml_config("guardrails.yaml"))
    plans = strategist.create_content_plan(
        [{"item_id": 10, "shop_id": 20, "product_name": "Sản phẩm test", "price_min": 200000, "target_pages": ["pg_giadung01"]}],
        max_items=1,
    )
    assert plans[0]["is_value_post"] is True
    assert plans[0]["product"].get("is_promoted") is False
    assert "item_id" not in plans[0]["product"]

    # Consecutive value fallback drafts must NOT collide on cosine similarity >= 0.82
    llm_fallback = LLMClient(api_key="", brain_loader=brain)
    val_captions: list[str] = []
    for attempt in range(4):
        fb_draft = llm_fallback.generate_content_draft(
            product={"product_name": "Sản phẩm A", "price_min": 150000},
            page_cfg={"page_key": "pg_giadung01", "name": "QNShop"},
            angle="value",
            format_type="reel",
            short_link="",
            is_value_post=True,
            rewrite_attempt=attempt,
        )
        assert not any("bình luận" in line.lower() and "link" in line.lower() for line in fb_draft["script_lines"])
        assert llm_fallback.max_similarity_against_corpus(fb_draft["caption"], val_captions) < 0.82
        rubric = brain.score_human_likeness(fb_draft["caption"], page_key="pg_giadung01", is_value_post=True)
        assert rubric["total_score"] >= 80
        val_captions.append(fb_draft["caption"])


# ======================================================================
# 6. ShopeeAffiliateClient & ProductScoutAgent
# ======================================================================


def test_shopee_and_scout_preserve_shop_type_zero_and_filter_it(tmp_path: Path) -> None:
    normalized = ShopeeAffiliateClient._normalize_inbox_row(
        {
            "item_id": 777,
            "shop_id": 888,
            "shop_name": "Regular Shop",
            "shop_type": 0,
            "product_name": "Kệ nhựa",
            "price_vnd": 150000,
            "rating_star": 4.9,
            "sales_count": 500,
            "commission_rate": 0.12,
        }
    )
    assert normalized["shopType"] == 0

    repo = _make_repo(tmp_path, "scout_shop0.db")
    brain = _copy_brain_to_tmp(tmp_path)
    scout = ProductScoutAgent(
        ShopeeAffiliateClient("demo_app_id", "demo_secret"),
        repo,
        load_yaml_config("niches.yaml"),
        brain_loader=brain,
    )
    passed, reason = scout.passes_hard_filters(normalized)
    assert passed is False
    assert reason == "shop_type_0_not_allowed"

    scored = scout.score_batch([normalized], category_id=100636)
    assert scored[0]["shop_type"] == 0


def test_product_scout_enforces_21_day_dedup_when_page_id_none_and_trending_price_min(tmp_path: Path) -> None:
    inbox_dir = tmp_path / "inbox"
    inbox_dir.mkdir()
    (inbox_dir / "items.json").write_text(
        json.dumps(
            [
                {
                    "item_id": 11111,
                    "shop_id": 1001,
                    "shop_name": "Mall A",
                    "shop_type": 1,
                    "product_name": "Nồi chiên đã đăng NEEDS_HUMAN",
                    "price_vnd": 350000,
                    "rating_star": 4.9,
                    "sales_count": 500,
                    "commission_rate": 0.12,
                },
                {
                    "item_id": 22222,
                    "shop_id": 1002,
                    "shop_name": "Mall B",
                    "shop_type": 1,
                    "product_name": "Phụ kiện giá rẻ dưới ngưỡng",
                    "price_vnd": 30000,
                    "rating_star": 4.9,
                    "sales_count": 500,
                    "commission_rate": 0.60,
                },
                {
                    "item_id": 33333,
                    "shop_id": 1003,
                    "shop_name": "Mall C",
                    "shop_type": 2,
                    "product_name": "Máy xay hợp lệ mới",
                    "price_vnd": 250000,
                    "rating_star": 4.9,
                    "sales_count": 800,
                    "commission_rate": 0.12,
                },
            ]
        ),
        encoding="utf-8",
    )

    repo = _make_repo(tmp_path, "scout_dedup.db")
    repo.upsert_product(
        {
            "item_id": 11111,
            "shop_id": 1001,
            "shop_name": "Mall A",
            "shop_type": 1,
            "product_name": "Nồi chiên đã đăng NEEDS_HUMAN",
            "price_min": 350000,
        }
    )
    repo.save_content_item(
        {
            "content_id": "cid_needs_human_11111",
            "item_id": 11111,
            "page_id": "pg_giadung01",
            "format": "reel",
            "angle": "review",
            "caption": "Cap",
            "first_comment_text": "Link",
            "short_link": "https://s.shopee.vn/x",
            "media_paths": [],
            "compliance_status": "NEEDS_HUMAN",
        }
    )

    shopee = ShopeeAffiliateClient(
        app_id="demo_app_id",
        secret_key="demo_secret",
        affiliate_id="17339950296",
        product_source_mode="sheet_inbox",
        product_inbox_dir=inbox_dir,
    )
    niches_cfg = {
        "hard_filters": {
            "min_rating_star": 4.7,
            "min_sales_count": 100,
            "allowed_shop_types": [1, 2, 4],
            "min_est_commission_vnd": 15000,
            "min_commission_rate": 0.08,
            "dedup_days_per_page": 21,
        },
        "scoring_weights": {"min_pass_score": 50.0},
        "scan_strategies": {"sort_types": [2], "trending_keywords": ["hot trend"]},
        "niches": [
            {
                "category_id": 100636,
                "name": "Gia dụng",
                "keywords": ["máy xay"],
                "price_min_vnd": 99000,
                "price_max_vnd": 2000000,
                "target_pages": ["pg_giadung01"],
            }
        ],
    }

    scout = ProductScoutAgent(shopee, repo, niches_cfg, brain_loader=_copy_brain_to_tmp(tmp_path))
    qualified = scout.run(page_id=None)
    item_ids = [p["item_id"] for p in qualified]
    assert 11111 not in item_ids
    assert 22222 not in item_ids
    assert 33333 in item_ids


# ======================================================================
# 7. AttributionOptimizerAgent
# ======================================================================


def test_optimizer_zero_clicks_no_fabrication_neutral_weights_and_skips_ig_threads(tmp_path: Path) -> None:
    repo = _make_repo(tmp_path, "opt_fix.db")
    brain = _copy_brain_to_tmp(tmp_path)
    repo.upsert_product(
        {
            "item_id": 7001,
            "shop_id": 8001,
            "shop_name": "Mall",
            "shop_type": 1,
            "product_name": "Quạt mini",
            "category_id": 100636,
            "price_min": 169000,
        }
    )
    repo.save_content_item(
        {
            "content_id": "cid_opt_001",
            "item_id": 7001,
            "page_id": "pg_giadung01",
            "format": "reel",
            "angle": "painpoint",
            "caption": "Cap",
            "first_comment_text": "Link",
            "short_link": "https://s.shopee.vn/x",
            "media_paths": [],
            "compliance_status": "APPROVED",
        }
    )
    repo.record_published_post("pg100_fb1", "cid_opt_001", "pg_giadung01")
    repo.record_published_post("ig:ig_999", "cid_opt_001", "pg_giadung01")
    repo.record_published_post("threads:th_888", "cid_opt_001", "pg_giadung01")

    insights_paths: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if "/insights" in request.url.path:
            insights_paths.append(request.url.path)
            return httpx.Response(
                200,
                json={
                    "data": [
                        {"name": "post_media_view", "period": "lifetime", "values": [{"value": 0}]},
                        {"name": "post_total_media_view_unique", "period": "lifetime", "values": [{"value": 0}]},
                    ]
                },
            )
        return httpx.Response(200, json={"reactions": {"summary": {"total_count": 245}}})

    meta = MetaGraphClient("pg100", "live_tok", transport=httpx.MockTransport(handler))
    shopee = ShopeeAffiliateClient("demo_app_id", "demo_secret")
    optimizer = AttributionOptimizerAgent(
        shopee_client=shopee,
        meta_client=meta,
        repository=repo,
        guardrails_config=load_yaml_config("guardrails.yaml"),
        brain_loader=brain,
    )

    summary = optimizer.sync_and_attribute(conversions_override=[])
    assert summary["posts_synced"] == 1
    assert insights_paths == ["/v25.0/pg100_fb1/insights"]
    assert summary["funnel_diagnoses"]["cid_opt_001"] == "LOW_REACH"
    assert brain.get_blocked_item_ids() == set()

    records = repo.get_performance_records_for_optimization(days=14)
    assert records[0]["shopee_clicks"] == 0

    weights = repo.get_weights()
    assert len(weights) > 0
    assert all(w == 1.0 for w in weights.values())


# ======================================================================
# 8. Notifier, ReelBuilder & Brain Timezone
# ======================================================================


def test_notifier_poll_hitl_updates_catches_http_error(caplog: pytest.LogCaptureFixture) -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        raise httpx.ConnectTimeout("timeout")

    notifier = Notifier(
        bot_token="123456:SECRET_BOT_TOKEN",
        chat_id="999",
        transport=httpx.MockTransport(handler),
    )
    with caplog.at_level(logging.WARNING):
        res = notifier.poll_hitl_updates(repository=None)
    assert res == []
    assert "SECRET_BOT_TOKEN" not in caplog.text
    assert "getUpdates failed" in caplog.text


def test_reel_builder_generate_voiceover_inside_running_event_loop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import sys
    import types

    class _FakeCommunicate:
        def __init__(self, text: str, voice: str) -> None:
            self.text = text
            self.voice = voice

        async def save(self, out_path: str) -> None:
            Path(out_path).write_bytes(b"ID3" + b"\x00" * 512)

    fake_edge_tts = types.SimpleNamespace(Communicate=_FakeCommunicate)
    monkeypatch.setitem(sys.modules, "edge_tts", fake_edge_tts)

    builder = ReelBuilder(output_dir=tmp_path)

    async def _run_inside_loop() -> Path:
        return builder.generate_voiceover_audio("cid_loop_001", ["Mẹo hay hôm nay", "Bước một"])

    audio_path = asyncio.run(_run_inside_loop())
    assert audio_path.exists()
    assert audio_path.suffix == ".mp3"
    assert audio_path.stat().st_size > 256


def test_brain_loader_and_reflection_use_vietnam_timezone_and_isolated_settings(tmp_path: Path) -> None:
    brain = _copy_brain_to_tmp(tmp_path)
    brain.record_blocked_item(123456, reason="manual_test")
    dnr = brain.get_do_not_repeat()
    assert dnr["last_updated_at"].endswith("+07:00")

    repo = _make_repo(tmp_path, "refl_tz.db")
    repo.upsert_product(
        {
            "item_id": 55,
            "shop_id": 66,
            "shop_name": "Mall",
            "shop_type": 1,
            "product_name": "Đèn",
            "category_id": 100636,
            "price_min": 200000,
        }
    )
    repo.save_content_item(
        {
            "content_id": "cid_r_1",
            "item_id": 55,
            "page_id": "pg_giadung01",
            "format": "reel",
            "angle": "review",
            "caption": "Cap",
            "first_comment_text": "Link",
            "short_link": "https://s.shopee.vn/x",
            "media_paths": [],
            "compliance_status": "APPROVED",
        }
    )
    repo.record_published_post("pg100_r1", "cid_r_1", "pg_giadung01")
    repo.record_performance_metric(
        {
            "fb_post_id": "pg100_r1",
            "impressions": 1000,
            "reach": 800,
            "engagements": 20,
            "shopee_clicks": 5,
            "shopee_orders": 1,
            "net_commission_vnd": 25000.0,
        }
    )
    engine = WeeklyReflectionEngine(repo, brain_loader=brain, llm_client=LLMClient(brain_loader=brain))
    res = engine.run_weekly_reflection(days=7)
    assert res["status"] == "updated"

    # Settings.brain_dir isolates BrainLoader without touching production agent_brain
    s = Settings(brain_dir=brain.brain_dir)
    assert s.brain_dir == brain.brain_dir


# ======================================================================
# 9. Iteration 2 Regression Fixes (Challenger & Reviewer R1)
# ======================================================================


def test_compliance_guard_rejects_exact_duplicate_caption(tmp_path: Path) -> None:
    repo = _make_repo(tmp_path, "comp_exact_dup.db")
    brain = _copy_brain_to_tmp(tmp_path)
    guard = ComplianceGuardAgent(
        shopee_client=ShopeeAffiliateClient("demo_app_id", "demo_secret"),
        llm_client=LLMClient(brain_loader=brain),
        repository=repo,
        guardrails_config=load_yaml_config("guardrails.yaml"),
        operation_mode="semi_autonomous",
        brain_loader=brain,
    )
    dup_caption = (
        "Tối về mệt chỉ muốn nghỉ sớm mà nhìn góc nhà bừa bộn lại thấy ngán?\n\n"
        "Mình vừa rút gọn quy trình dọn dẹp còn 15 phút mỗi tối nhờ đổi 2 thói quen nhỏ. "
        "Nhược điểm duy nhất là 2 ngày đầu hơi mất công sắp xếp lại một chút.\n\n"
        "Mọi người ở nhà thường mất bao lâu để dọn gọn góc bàn mỗi tối?"
    )
    repo.save_content_item(
        {
            "content_id": "cid_dup_1",
            "item_id": None,
            "page_id": "pg_giadung01",
            "format": "reel",
            "angle": "value",
            "caption": dup_caption,
            "first_comment_text": "Cảm ơn mọi người!",
            "short_link": "",
            "media_paths": [],
            "compliance_status": "APPROVED",
        }
    )
    repo.save_content_item(
        {
            "content_id": "cid_dup_2",
            "item_id": None,
            "page_id": "pg_giadung01",
            "format": "reel",
            "angle": "value",
            "caption": dup_caption,
            "first_comment_text": "Cảm ơn mọi người!",
            "short_link": "",
            "media_paths": [],
            "compliance_status": "PENDING",
        }
    )

    result = guard.evaluate(
        {
            "content_id": "cid_dup_2",
            "page_id": "pg_giadung01",
            "angle": "value",
            "caption": dup_caption,
            "item_id": None,
        },
        verify_live_shopee=False,
    )
    assert result["passed"] is False
    assert result["status"] == "REJECTED"
    assert result["cosine_similarity"] >= 0.82
    assert any("cosine_similarity_too_high" in r for r in result["reasons"])


def test_consecutive_strategist_value_posts_under_503_fallback_distinct_and_compliant(
    tmp_path: Path,
) -> None:
    repo = _make_repo(tmp_path, "val_503_seq.db")
    brain = _copy_brain_to_tmp(tmp_path)
    pages_cfg = load_yaml_config("pages.yaml")
    guardrails_cfg = load_yaml_config("guardrails.yaml")

    # Seed 2 non-value published posts in the last 24h so Strategist schedules value posts
    for idx in (1, 2):
        repo.upsert_product(
            {
                "item_id": idx,
                "shop_id": 100,
                "shop_name": "Mall",
                "shop_type": 1,
                "product_name": f"SP Seed {idx}",
                "price_min": 200000,
            }
        )
        repo.save_content_item(
            {
                "content_id": f"cid_seed_{idx}",
                "item_id": idx,
                "page_id": "pg_giadung01",
                "format": "photo",
                "angle": "review",
                "caption": f"Seed caption {idx}",
                "first_comment_text": "Link",
                "short_link": f"https://s.shopee.vn/{idx}",
                "media_paths": [],
                "compliance_status": "APPROVED",
            }
        )
        repo.record_published_post(f"pg100_seed_{idx}", f"cid_seed_{idx}", "pg_giadung01")

    calls = 0

    def handler_503(_: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(503, json={"error": {"message": "Service Unavailable"}})

    llm = LLMClient(
        api_key="live_gemini_secret",
        transport=httpx.MockTransport(handler_503),
        brain_loader=brain,
        max_retries=3,
        sleep_fn=lambda _: None,
    )
    shopee = ShopeeAffiliateClient("demo_app_id", "demo_secret")
    strategist = CustomerStrategistAgent(repo, pages_cfg, guardrails_cfg)
    creative = CreativeStudioAgent(shopee, llm, repo, tmp_path / "media", use_ffmpeg=False)
    guard = ComplianceGuardAgent(
        shopee, llm, repo, guardrails_cfg, operation_mode="semi_autonomous", brain_loader=brain
    )

    plans = strategist.create_content_plan(
        [
            {
                "item_id": 201,
                "shop_id": 20,
                "category_id": 100636,
                "product_name": "Quạt Tích Điện Mini Kẹp Bàn",
                "price_min": 169000,
                "target_pages": ["pg_giadung01"],
            },
            {
                "item_id": 202,
                "shop_id": 21,
                "category_id": 100636,
                "product_name": "Máy Hút Bụi Cầm Tay Không Dây",
                "price_min": 299000,
                "target_pages": ["pg_giadung01"],
            },
        ],
        max_items=2,
    )
    assert len(plans) == 2
    assert all(p["is_value_post"] is True for p in plans)

    approved_captions: list[str] = []
    for seq, plan in enumerate(plans, start=1):
        cid: str | None = None
        eval_res: dict[str, Any] = {}
        item: dict[str, Any] = {}
        for attempt in range(3):
            item = creative.produce_content(
                plan=plan,
                seq=seq,
                existing_content_id=cid,
                rewrite_attempt=attempt,
                compliance_feedback=eval_res.get("notes"),
            )
            cid = str(item["content_id"])
            eval_res = guard.evaluate(item, verify_live_shopee=False)
            if eval_res["passed"]:
                break
        assert eval_res["passed"] is True, f"Value post {seq} failed compliance: {eval_res}"
        approved_captions.append(str(item["caption"]))

    assert calls >= 8  # At least 2 items * 4 attempts (1 + 3 retries)
    assert text_cosine_similarity(approved_captions[0], approved_captions[1]) < 0.82


def test_poll_and_reply_skips_bare_and_video_prefixed_first_comment_without_from(
    tmp_path: Path,
) -> None:
    repo = _make_repo(tmp_path, "poll_first_cmt_mismatch.db")
    repo.upsert_product(
        {
            "item_id": 6001,
            "shop_id": 7001,
            "shop_name": "Mall",
            "shop_type": 1,
            "product_name": "Quạt mini",
            "price_min": 169000,
        }
    )
    for idx, (post_id, first_cmt_id) in enumerate(
        [
            ("1426497963891348_1001", "111"),
            ("1426497963891348_1002", "2616305868866260_111"),
        ],
        start=1,
    ):
        cid = f"cid_fc_{idx}"
        repo.save_content_item(
            {
                "content_id": cid,
                "item_id": 6001,
                "page_id": "pg_giadung01",
                "format": "reel",
                "angle": "painpoint",
                "caption": f"Cap {idx}",
                "first_comment_text": "Link",
                "short_link": "https://s.shopee.vn/x",
                "media_paths": [],
                "compliance_status": "APPROVED",
            }
        )
        repo.record_published_post(post_id, cid, "pg_giadung01", first_comment_id=first_cmt_id)

    replied_targets: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "GET" and request.url.path.endswith("/comments"):
            post_num = request.url.path.split("/")[2].split("_")[-1]
            return httpx.Response(
                200,
                json={
                    "data": [
                        {
                            "id": f"122101840575561925_111",
                            "message": "Link mua chính hãng",
                            "comment_count": 0,
                        },
                        {
                            "id": f"122101840575561925_user{post_num}",
                            "message": "Pin dùng được mấy tiếng vậy shop?",
                            "comment_count": 0,
                        },
                    ]
                },
            )
        if request.method == "POST" and request.url.path.endswith("/comments"):
            replied_targets.append(request.url.path)
            return httpx.Response(200, json={"id": "reply_ok"})
        return httpx.Response(404)

    dist = FacebookDistributorAgent(
        meta_client=MetaGraphClient("1426497963891348", "live_tok", transport=httpx.MockTransport(handler)),
        shopee_client=ShopeeAffiliateClient("demo_app_id", "demo_secret"),
        llm_client=LLMClient(),
        repository=repo,
        guardrails_config={"frequency_limits": {"auto_reply_cooldown_sec": 0}},
        circuit_breaker=CircuitBreaker({"circuit_breaker": {}}),
        operation_mode="autonomous",
    )
    replies = dist.poll_and_reply_comments()
    assert sorted(replied_targets) == [
        "/v25.0/122101840575561925_user1001/comments",
        "/v25.0/122101840575561925_user1002/comments",
    ]
    assert len(replies) == 2


def test_meta_clients_redact_access_token_in_get_error_logs(caplog: pytest.LogCaptureFixture) -> None:
    def err_handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(400, json={"error": {"code": 190, "message": "Invalid OAuth token"}})

    transport = httpx.MockTransport(err_handler)
    fb = MetaGraphClient("pg100", "FB_SECRET_TOKEN_XYZ", transport=transport)
    ig = InstagramGraphClient("ig100", "IG_SECRET_TOKEN_XYZ", transport=transport)
    th = ThreadsGraphClient("th100", "TH_SECRET_TOKEN_XYZ", transport=transport)

    with caplog.at_level(logging.ERROR):
        with pytest.raises(MetaGraphAPIError):
            fb.fetch_post_comments("pg100_1")
        with pytest.raises(MetaGraphAPIError):
            ig.verify_permissions()
        with pytest.raises(MetaGraphAPIError):
            th.verify_permissions()

    assert "FB_SECRET_TOKEN_XYZ" not in caplog.text
    assert "IG_SECRET_TOKEN_XYZ" not in caplog.text
    assert "TH_SECRET_TOKEN_XYZ" not in caplog.text
    assert "access_token=REDACTED" in caplog.text


def test_creative_studio_minimal_value_plan_without_offer_link_or_ids(tmp_path: Path) -> None:
    repo = _make_repo(tmp_path, "creative_min_val.db")
    brain = _copy_brain_to_tmp(tmp_path)
    creative = CreativeStudioAgent(
        shopee_client=ShopeeAffiliateClient("demo_app_id", "demo_secret"),
        llm_client=LLMClient(brain_loader=brain),
        repository=repo,
        media_output_dir=tmp_path / "media",
        use_ffmpeg=False,
    )
    record = creative.produce_content(
        {
            "product": {},
            "page_key": "pg_giadung01",
            "page_config": {},
            "format": "reel",
            "angle": "value",
            "is_value_post": True,
        }
    )
    assert record["item_id"] is None
    assert record["short_link"] == ""
    assert record["angle"] == "value"
    assert Path(record["media_paths"][0]).exists()
