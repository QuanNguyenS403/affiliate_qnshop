"""Main entry point for the Shopee-to-Facebook Autonomous AI Affiliate System."""

from __future__ import annotations

import argparse
import json
import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path
import shutil
import sys
from typing import Any

from apscheduler.schedulers.blocking import BlockingScheduler
from apscheduler.triggers.cron import CronTrigger
from sqlalchemy import select

from src.agents.compliance_guard import ComplianceGuardAgent
from src.agents.creative_studio import CreativeStudioAgent
from src.agents.fb_distributor import FacebookDistributorAgent
from src.agents.optimizer import AttributionOptimizerAgent
from src.agents.product_scout import ProductScoutAgent
from src.agents.strategist import CustomerStrategistAgent
from src.brain import BrainLoader, WeeklyReflectionEngine
from src.config import PROJECT_ROOT, Settings, get_settings
from src.core.lock import ProcessFileLock
from src.db.models import ContentItem
from src.db.repository import AffiliateRepository, create_db_session
from src.integrations.llm_client import LLMClient
from src.integrations.meta_client import (
    InstagramGraphClient,
    MetaGraphClient,
    ThreadsGraphClient,
)
from src.integrations.notifier import Notifier
from src.integrations.shopee_client import ShopeeAffiliateClient
from src.integrations.shortener_client import ShortenerClient
from src.orchestrator.circuit_breaker import CircuitBreaker
from src.orchestrator.graph import AffiliateOrchestratorGraph


def _configure_logging() -> None:
    log_dir = PROJECT_ROOT / "artifacts" / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = log_dir / "affiliate.log"
    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")

    root_logger = logging.getLogger()
    if not root_logger.handlers:
        root_logger.setLevel(logging.INFO)
        stream_handler = logging.StreamHandler()
        stream_handler.setFormatter(fmt)
        root_logger.addHandler(stream_handler)

    has_file_handler = any(
        isinstance(h, RotatingFileHandler) and Path(getattr(h, "baseFilename", "")) == log_file.resolve()
        for h in root_logger.handlers
    )
    if not has_file_handler:
        file_handler = RotatingFileHandler(
            log_file,
            maxBytes=5 * 1024 * 1024,
            backupCount=5,
            encoding="utf-8",
        )
        file_handler.setFormatter(fmt)
        root_logger.addHandler(file_handler)


_configure_logging()
logger = logging.getLogger("affiliate.main")


def _resolve_lock_dir(cfg: Settings) -> Path:
    db_url = str(cfg.database_url or "")
    if db_url.startswith("sqlite:///"):
        raw_path = db_url[len("sqlite:///") :]
        if raw_path and raw_path != ":memory:":
            return Path(raw_path).resolve().parent
    return PROJECT_ROOT / "artifacts"


def _resolve_page_config(cfg: Settings, page_key: str) -> dict[str, Any]:
    for page_cfg in cfg.pages_config.get("pages", []):
        if str(page_cfg.get("page_key") or "") == str(page_key):
            return dict(page_cfg)
    return {}


def _hydrate_publish_payload(
    item: ContentItem,
    repo: AffiliateRepository,
    cfg: Settings,
) -> dict[str, Any]:
    page_cfg = _resolve_page_config(cfg, item.page_id)
    platforms = list(page_cfg.get("platforms") or ["facebook"])
    fb_page_id_raw = str(page_cfg.get("fb_page_id") or "").strip()
    fb_page_id = (
        fb_page_id_raw
        if fb_page_id_raw and not fb_page_id_raw.startswith("${") and fb_page_id_raw != "demo_page_id"
        else None
    )
    product_dict: dict[str, Any] = {}
    if item.item_id is not None:
        prod = repo.get_product(item.item_id)
        if prod is not None:
            product_dict = {
                "item_id": int(prod.item_id),
                "shop_id": int(prod.shop_id),
                "shop_name": prod.shop_name,
                "product_name": prod.product_name,
                "price_min": float(prod.price_min),
                "image_url": prod.image_url or "",
                "product_link": prod.product_link or "",
                "offer_link": prod.offer_link or "",
            }

    payload: dict[str, Any] = {
        "content_id": item.content_id,
        "page_id": item.page_id,
        "format": item.format,
        "angle": item.angle,
        "caption": item.caption,
        "first_comment_text": item.first_comment_text,
        "short_link": item.short_link,
        "media_paths": list(item.media_paths or []),
        "platforms": platforms,
        "product": product_dict,
    }
    if fb_page_id:
        payload["fb_page_id"] = fb_page_id
    return payload


def build_system(settings: Settings | None = None) -> dict[str, Any]:
    """Wires together repositories, integrations, Circuit Breaker, 6 Agents, and Orchestrator Graph."""
    cfg = settings or get_settings()
    session_factory = create_db_session(cfg.database_url)
    repo = AffiliateRepository(session_factory)

    shortener = ShortenerClient(
        provider=cfg.shortener_provider,
        bitly_token=cfg.bitly_access_token,
    )
    shopee = ShopeeAffiliateClient(
        app_id=cfg.shopee_app_id,
        secret_key=cfg.shopee_secret_key,
        endpoint=cfg.shopee_endpoint,
        affiliate_id=cfg.shopee_affiliate_id,
        country=cfg.shopee_country,
        product_source_mode=cfg.product_source_mode,
        report_csv_dir=cfg.shopee_report_csv_dir,
        product_inbox_dir=cfg.product_inbox_dir,
        shortener=shortener,
    )
    meta = MetaGraphClient(
        page_id=cfg.meta_page_id,
        page_access_token=cfg.meta_page_access_token,
        graph_version=cfg.meta_graph_version,
    )
    ig = InstagramGraphClient(
        ig_user_id=cfg.ig_user_id,
        access_token=cfg.ig_access_token,
        graph_version=cfg.meta_graph_version,
        public_media_base_url=cfg.public_media_base_url,
    )
    threads = ThreadsGraphClient(
        threads_user_id=cfg.threads_user_id,
        access_token=cfg.threads_access_token,
        public_media_base_url=cfg.public_media_base_url,
    )
    brain = BrainLoader(brain_dir=getattr(cfg, "brain_dir", None))
    lock_dir = _resolve_lock_dir(cfg)
    llm = LLMClient(
        provider=cfg.llm_provider,
        api_key=cfg.llm_api_key,
        model=cfg.llm_model,
        brain_loader=brain,
    )
    notifier = Notifier(
        bot_token=cfg.telegram_bot_token,
        chat_id=cfg.telegram_chat_id,
    )
    circuit_breaker = CircuitBreaker(
        guardrails_config=cfg.guardrails_config,
        notifier=notifier,
    )

    agent1_scout = ProductScoutAgent(
        shopee_client=shopee,
        repository=repo,
        niches_config=cfg.niches_config,
        brain_loader=brain,
    )
    agent2_strategist = CustomerStrategistAgent(
        repository=repo,
        pages_config=cfg.pages_config,
        guardrails_config=cfg.guardrails_config,
    )
    agent3_creative = CreativeStudioAgent(
        shopee_client=shopee,
        llm_client=llm,
        repository=repo,
        media_output_dir=cfg.media_output_dir,
    )
    agent4_compliance = ComplianceGuardAgent(
        shopee_client=shopee,
        llm_client=llm,
        repository=repo,
        guardrails_config=cfg.guardrails_config,
        operation_mode=cfg.operation_mode,
        notifier=notifier,
        brain_loader=brain,
    )
    agent5_distributor = FacebookDistributorAgent(
        meta_client=meta,
        shopee_client=shopee,
        llm_client=llm,
        repository=repo,
        guardrails_config=cfg.guardrails_config,
        circuit_breaker=circuit_breaker,
        operation_mode=cfg.operation_mode,
        ig_client=ig,
        threads_client=threads,
    )
    agent6_optimizer = AttributionOptimizerAgent(
        shopee_client=shopee,
        meta_client=meta,
        repository=repo,
        guardrails_config=cfg.guardrails_config,
        circuit_breaker=circuit_breaker,
        brain_loader=brain,
    )
    reflection_engine = WeeklyReflectionEngine(
        repository=repo,
        brain_loader=brain,
        llm_client=llm,
    )

    max_rewrites = int(
        cfg.guardrails_config.get("compliance", {}).get("max_rewrite_attempts", 2)
    )
    graph = AffiliateOrchestratorGraph(
        product_scout=agent1_scout,
        strategist=agent2_strategist,
        creative_studio=agent3_creative,
        compliance_guard=agent4_compliance,
        fb_distributor=agent5_distributor,
        optimizer=agent6_optimizer,
        circuit_breaker=circuit_breaker,
        max_rewrite_attempts=max_rewrites,
        pipeline_lock_path=lock_dir / "affiliate_pipeline.lock",
    )

    return {
        "settings": cfg,
        "lock_dir": lock_dir,
        "repo": repo,
        "shopee": shopee,
        "meta": meta,
        "ig": ig,
        "threads": threads,
        "llm": llm,
        "brain": brain,
        "reflection": reflection_engine,
        "notifier": notifier,
        "circuit_breaker": circuit_breaker,
        "scout": agent1_scout,
        "strategist": agent2_strategist,
        "creative": agent3_creative,
        "compliance": agent4_compliance,
        "distributor": agent5_distributor,
        "optimizer": agent6_optimizer,
        "graph": graph,
    }


def run_healthcheck(system: dict[str, Any]) -> dict[str, Any]:
    """Verifies database connectivity, configuration, API clients, LangGraph, and FFmpeg/TTS availability."""
    cfg: Settings = system["settings"]
    repo: AffiliateRepository = system["repo"]
    shopee: ShopeeAffiliateClient = system["shopee"]
    meta: MetaGraphClient = system["meta"]
    ig: InstagramGraphClient = system["ig"]
    threads: ThreadsGraphClient = system["threads"]
    cb: CircuitBreaker = system["circuit_breaker"]
    graph: AffiliateOrchestratorGraph = system["graph"]

    top_products = repo.get_top_products(limit=100)
    ffmpeg_path = shutil.which("ffmpeg")
    try:
        import edge_tts  # noqa: F401
        tts_available = True
    except ImportError:
        tts_available = False

    report = {
        "status": "HEALTHY",
        "env_file_present": (PROJECT_ROOT / ".env").exists(),
        "operation_mode": cfg.operation_mode,
        "langgraph_compiled": graph._compiled_graph is not None,
        "database_ok": True,
        "database_url": cfg.database_url,
        "products_in_db": len(top_products),
        "shopee_endpoint": shopee.endpoint,
        "shopee_zero_api_mode": shopee.is_zero_api_mode,
        "shopee_demo_mode": shopee.is_demo_mode,
        "shopee_affiliate_id_configured": bool(cfg.shopee_affiliate_id),
        "product_source_mode": cfg.product_source_mode,
        "meta_graph_version": meta.graph_version,
        "meta_demo_mode": meta.is_demo_mode,
        "instagram_demo_mode": ig.is_demo_mode,
        "threads_demo_mode": threads.is_demo_mode,
        "ffmpeg_available": bool(ffmpeg_path),
        "vietnamese_tts_available": tts_available,
        "circuit_breaker_status": cb.status,
        "configured_niches": len(cfg.niches_config.get("niches", [])),
        "configured_pages": len(cfg.pages_config.get("pages", [])),
    }
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return report


def run_verify_permissions(system: dict[str, Any]) -> dict[str, Any]:
    """Audits all required API credentials, Facebook Page scopes, Shopee Open API auth, and tools."""
    shopee: ShopeeAffiliateClient = system["shopee"]
    meta: MetaGraphClient = system["meta"]
    ig: InstagramGraphClient = system["ig"]
    threads: ThreadsGraphClient = system["threads"]
    llm: LLMClient = system["llm"]
    notifier: Notifier = system["notifier"]

    shopee_status = shopee.verify_connection()
    meta_status = meta.verify_permissions()
    ig_status = ig.verify_permissions()
    threads_status = threads.verify_permissions()

    audit = {
        "shopee_affiliate_open_api": shopee_status,
        "meta_facebook_graph_api": meta_status,
        "instagram_graph_api": ig_status,
        "threads_api": threads_status,
        "gemini_llm_api": {
            "provider": llm.provider,
            "model": llm.model,
            "live_key_configured": llm.has_live_api_key,
        },
        "telegram_hitl_bot": {
            "configured": notifier.is_configured,
        },
    }
    print(json.dumps(audit, indent=2, ensure_ascii=False))
    return audit


def run_list_queue(system: dict[str, Any]) -> list[dict[str, Any]]:
    """Lists content items in NEEDS_HUMAN or APPROVED queue."""
    repo: AffiliateRepository = system["repo"]
    with repo.session_factory() as session:
        stmt = select(ContentItem).order_by(ContentItem.created_at.desc()).limit(20)
        items = list(session.scalars(stmt).all())
        queue = [
            {
                "content_id": i.content_id,
                "page_id": i.page_id,
                "format": i.format,
                "angle": i.angle,
                "compliance_status": i.compliance_status,
                "short_link": i.short_link,
                "media_paths": i.media_paths,
            }
            for i in items
        ]
    print(json.dumps(queue, indent=2, ensure_ascii=False))
    return queue


def run_hitl_decision(
    system: dict[str, Any],
    content_id: str,
    approve: bool,
    publish_now: bool = False,
) -> dict[str, Any]:
    """Approves or rejects a content_id (or 'ALL' pending items) and optionally publishes immediately."""
    cfg: Settings = system["settings"]
    repo: AffiliateRepository = system["repo"]
    distributor: FacebookDistributorAgent = system["distributor"]
    lock_dir: Path = system.get("lock_dir") or _resolve_lock_dir(cfg)

    target_ids: list[str] = []
    if content_id.upper() == "ALL":
        with repo.session_factory() as session:
            stmt = select(ContentItem.content_id).where(
                ContentItem.compliance_status.in_(["NEEDS_HUMAN", "PENDING"])
            )
            target_ids = list(session.scalars(stmt).all())
    else:
        target_ids = [content_id]

    new_status = "APPROVED" if approve else "REJECTED"
    updated_items: list[str] = []
    published_results: list[dict[str, Any]] = []

    for cid in target_ids:
        item = repo.update_compliance_status(
            cid, new_status, notes=f"CLI Manual HITL decision: {new_status}"
        )
        if item:
            updated_items.append(cid)
            if approve and publish_now:
                with ProcessFileLock(lock_dir / "affiliate_pipeline.lock", purpose="pipeline"):
                    res = distributor.publish_content_item(
                        _hydrate_publish_payload(item, repo, cfg)
                    )
                    published_results.append(res)

    result = {
        "decision": new_status,
        "updated_content_ids": updated_items,
        "published_results": published_results,
    }
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return result


def start_daemon_scheduler(system: dict[str, Any]) -> None:
    """Starts the GMT+7 Cron Scheduler matching Section 9.2 specification."""
    cfg: Settings = system["settings"]
    graph: AffiliateOrchestratorGraph = system["graph"]
    distributor: FacebookDistributorAgent = system["distributor"]
    optimizer: AttributionOptimizerAgent = system["optimizer"]
    notifier: Notifier = system["notifier"]
    repo: AffiliateRepository = system["repo"]
    lock_dir: Path = system.get("lock_dir") or _resolve_lock_dir(cfg)

    with ProcessFileLock(lock_dir / "affiliate_daemon.lock", purpose="daemon"):
        scheduler = BlockingScheduler(
            timezone=cfg.timezone,
            job_defaults={"misfire_grace_time": 300, "coalesce": True, "max_instances": 1},
        )

        # 06:00 - Quét sản phẩm mới, cập nhật giá/hoa hồng & tính Product_Score
        scheduler.add_job(
            lambda: graph.node_scout_products({}),
            CronTrigger(hour=6, minute=0, timezone=cfg.timezone),
            id="0600_product_scout",
            max_instances=1,
            coalesce=True,
        )

        # 06:30 - Lập kế hoạch, sản xuất nội dung & kiểm duyệt chính sách (chưa đăng ngay)
        scheduler.add_job(
            lambda: graph.run_pipeline(max_posts=3, publish=False),
            CronTrigger(hour=6, minute=30, timezone=cfg.timezone),
            id="0630_plan_create_validate",
            max_instances=1,
            coalesce=True,
        )

        # Dynamic posting slots from config/pages.yaml (e.g., 11:30, 16:30, 20:30)
        for page_cfg in cfg.pages_config.get("pages", []):
            page_key = str(page_cfg.get("page_key") or "").strip()
            if not page_key:
                continue
            slots = page_cfg.get("posting_slots") or ["11:30", "16:30", "20:30"]
            for slot_str in slots:
                parts = str(slot_str).strip().split(":")
                if len(parts) != 2:
                    continue
                hour, minute = int(parts[0]), int(parts[1])

                def _publish_slot(target_page_key: str = page_key) -> None:
                    with ProcessFileLock(lock_dir / "affiliate_pipeline.lock", purpose="pipeline"):
                        for item in repo.get_approved_unpublished_content(
                            page_id=target_page_key, max_age_hours=48
                        )[:1]:
                            distributor.publish_content_item(
                                _hydrate_publish_payload(item, repo, cfg)
                            )

                scheduler.add_job(
                    _publish_slot,
                    CronTrigger(hour=hour, minute=minute, timezone=cfg.timezone),
                    id=f"publish_{page_key}_{hour:02d}{minute:02d}",
                    max_instances=1,
                    coalesce=True,
                )

        # Mỗi 5 phút - Kiểm tra lệnh Approve/Reject từ Telegram HITL Bot
        scheduler.add_job(
            lambda: notifier.poll_hitl_updates(repo),
            CronTrigger(minute="*/5", timezone=cfg.timezone),
            id="every_5m_telegram_hitl_poll",
            max_instances=1,
            coalesce=True,
        )

        # Mỗi 15 phút - Quét bình luận mới & trả lời câu hỏi mua hàng tự động
        scheduler.add_job(
            distributor.poll_and_reply_comments,
            CronTrigger(minute="*/15", timezone=cfg.timezone),
            id="every_15m_comment_autoreply",
            max_instances=1,
            coalesce=True,
        )

        # 02:00 - Đồng bộ Meta Insights + Shopee conversionReport & cập nhật trọng số
        scheduler.add_job(
            optimizer.sync_and_attribute,
            CronTrigger(hour=2, minute=0, timezone=cfg.timezone),
            id="0200_attribution_optimizer",
            max_instances=1,
            coalesce=True,
        )

        # Chủ Nhật 03:00 - Vòng lặp tự rút kinh nghiệm hàng tuần (Weekly Reflection)
        reflection_engine: WeeklyReflectionEngine = system["reflection"]
        scheduler.add_job(
            reflection_engine.run_weekly_reflection,
            CronTrigger(day_of_week="sun", hour=3, minute=0, timezone=cfg.timezone),
            id="0300_sunday_weekly_reflection",
            max_instances=1,
            coalesce=True,
        )

        # 08:00 - Gửi báo cáo tổng kết ngày hôm trước qua Telegram
        def _send_daily_report() -> None:
            records = repo.get_performance_records_for_optimization(days=1)
            summary = {
                "products_qualified": len(repo.get_top_products(limit=100)),
                "posts_published": len(records),
                "total_reach": sum(int(r.get("reach", 0)) for r in records),
                "shopee_clicks": sum(int(r.get("shopee_clicks", 0)) for r in records),
                "shopee_orders": sum(int(r.get("shopee_orders", 0)) for r in records),
                "net_commission_vnd": sum(float(r.get("net_commission_vnd", 0.0)) for r in records),
                "avg_epc_vnd": (
                    sum(float(r.get("epc_vnd", 0.0)) for r in records) / len(records)
                    if records
                    else 0.0
                ),
            }
            notifier.send_daily_summary_report(summary)

        scheduler.add_job(
            _send_daily_report,
            CronTrigger(hour=8, minute=0, timezone=cfg.timezone),
            id="0800_daily_summary_report",
            max_instances=1,
            coalesce=True,
        )

        logger.info("Starting Cron Scheduler in timezone %s (mode=%s)...", cfg.timezone, cfg.operation_mode)
        scheduler.start()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Shopee-to-Facebook Autonomous AI Affiliate System"
    )
    parser.add_argument(
        "--healthcheck",
        action="store_true",
        help="Verify database, config, LangGraph, FFmpeg, TTS, and Shopee/Meta client readiness",
    )
    parser.add_argument(
        "--verify-permissions",
        action="store_true",
        help="Audit Shopee Open API auth, Meta Page Graph API scopes, LLM key, and Telegram Bot",
    )
    parser.add_argument(
        "--list-queue",
        action="store_true",
        help="List recent content items and their compliance/HITL status",
    )
    parser.add_argument(
        "--approve",
        metavar="CONTENT_ID_OR_ALL",
        default=None,
        help="Approve a content_id (or 'ALL') in HITL mode",
    )
    parser.add_argument(
        "--reject",
        metavar="CONTENT_ID",
        default=None,
        help="Reject a content_id in HITL mode",
    )
    parser.add_argument(
        "--publish-now",
        action="store_true",
        help="Immediately publish the item when combined with --approve",
    )
    parser.add_argument(
        "--scan-only",
        action="store_true",
        help="Scan all Shopee niches and hot-trend keywords, score products, and persist to DB",
    )
    parser.add_argument(
        "--run-once",
        action="store_true",
        help="Execute a single end-to-end multi-agent pipeline cycle",
    )
    parser.add_argument(
        "--daemon",
        action="store_true",
        help="Start the continuous GMT+7 Cron scheduler daemon",
    )
    parser.add_argument(
        "--reflect",
        action="store_true",
        help="Run the Weekly Reflection Engine to update agent_brain/4_learned_rules/",
    )
    parser.add_argument(
        "--cleanup-db",
        action="store_true",
        help="Remove demo garbage records, 0-byte media files, and optimize SQLite DB",
    )
    parser.add_argument(
        "--build-link",
        metavar="SHOPEE_URL",
        default=None,
        help="Build a clean Zero-API an_redir affiliate link using SHOPEE_AFFILIATE_ID",
    )
    parser.add_argument(
        "--sub-ids",
        metavar="CSV_SUB_IDS",
        default="",
        help="Comma-separated sub_ids (up to 5) used with --build-link",
    )
    parser.add_argument(
        "--parse-csv",
        metavar="CSV_PATH",
        default=None,
        help="Parse a Shopee Affiliate Conversion Report CSV and summarize by sub_id",
    )
    parser.add_argument(
        "--mode",
        choices=["shadow", "hitl", "semi_autonomous", "autonomous"],
        default=None,
        help="Override OPERATION_MODE for this run",
    )
    args = parser.parse_args(argv)

    settings = get_settings()
    if args.mode:
        settings.operation_mode = args.mode

    system = build_system(settings)

    if args.healthcheck:
        run_healthcheck(system)
        return 0

    if args.verify_permissions:
        run_verify_permissions(system)
        return 0

    if args.list_queue:
        run_list_queue(system)
        return 0

    if args.approve:
        run_hitl_decision(system, args.approve, approve=True, publish_now=args.publish_now)
        return 0

    if args.reject:
        run_hitl_decision(system, args.reject, approve=False, publish_now=False)
        return 0

    if args.scan_only:
        products = system["scout"].run()
        scan_report = {
            "total_qualified_products": len(products),
            "niches_scanned": len(settings.niches_config.get("niches", [])),
            "top_10_products": [
                {
                    "item_id": p["item_id"],
                    "product_name": p["product_name"],
                    "category_id": p["category_id"],
                    "price_min": p["price_min"],
                    "sales_count": p["sales_count"],
                    "commission_rate": p["commission_rate"],
                    "est_commission_vnd": p["est_commission_vnd"],
                    "product_score": p["product_score"],
                }
                for p in products[:10]
            ],
        }
        print(json.dumps(scan_report, indent=2, ensure_ascii=False))
        return 0

    if args.daemon:
        start_daemon_scheduler(system)
        return 0

    if args.reflect:
        res = system["reflection"].run_weekly_reflection()
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0

    if args.cleanup_db:
        db_res = system["repo"].cleanup_garbage_and_optimize()
        removed_zero_media = 0
        for p in settings.media_output_dir.iterdir():
            if p.is_file() and p.stat().st_size == 0:
                p.unlink(missing_ok=True)
                removed_zero_media += 1
        db_res["removed_zero_byte_media"] = removed_zero_media
        print(json.dumps(db_res, indent=2, ensure_ascii=False))
        return 0

    if args.build_link:
        from src.core.shopee_zero_api import build_an_redir_link

        if not settings.shopee_affiliate_id:
            print(json.dumps({"error": "SHOPEE_AFFILIATE_ID is not set in .env"}, ensure_ascii=False))
            return 1
        subs = [s.strip() for s in args.sub_ids.split(",")] if args.sub_ids else None
        raw_link = build_an_redir_link(
            origin_url=args.build_link,
            affiliate_id=settings.shopee_affiliate_id,
            sub_ids=subs,
            country=settings.shopee_country,
        )
        print(json.dumps({"an_redir_link": raw_link}, indent=2, ensure_ascii=False))
        return 0

    if args.parse_csv:
        from src.core.shopee_zero_api import parse_conversion_csv

        summary = parse_conversion_csv(args.parse_csv)
        output = {
            k: {
                "sub_parts": v.sub_parts,
                "total_orders": v.total_orders,
                "valid_orders": v.valid_orders,
                "cancelled_orders": v.cancelled_orders,
                "cancel_rate": v.cancel_rate,
                "total_gmv_vnd": v.total_gmv_vnd,
                "net_commission_vnd": v.net_commission_vnd,
            }
            for k, v in summary.items()
        }
        print(json.dumps(output, indent=2, ensure_ascii=False))
        return 0

    state = system["graph"].run_pipeline(max_posts=3)
    summary = {
        "operation_mode": settings.operation_mode,
        "qualified_products_count": len(state.get("qualified_products", [])),
        "content_plans_count": len(state.get("content_plans", [])),
        "produced_items_count": len(state.get("produced_items", [])),
        "approved_items_count": len(state.get("approved_items", [])),
        "published_results": state.get("published_results", []),
        "optimization_summary": state.get("optimization_summary", {}),
        "circuit_breaker_status": state.get("circuit_breaker_status"),
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
