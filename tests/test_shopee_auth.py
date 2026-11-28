"""Unit tests for Shopee Affiliate Open API SHA256 authentication, 5-level sub_id, and Meta 3-step Reels API."""

from __future__ import annotations

import hashlib
import json

import httpx
import pytest

from src.integrations.meta_client import MetaGraphAPIError, MetaGraphClient
from src.integrations.shopee_client import ShopeeAffiliateClient


def test_shopee_sha256_signature_and_header_format() -> None:
    app_id = "123456"
    secret = "my_secret_key_999"
    client = ShopeeAffiliateClient(
        app_id=app_id,
        secret_key=secret,
        endpoint="https://open-api.affiliate.shopee.vn/graphql",
    )
    payload = '{"query":"{productOfferV2{nodes{itemId}}}"}'
    fixed_ts = "1732450000"

    headers = client._build_headers(payload, timestamp=fixed_ts)
    expected_sig = hashlib.sha256(f"{app_id}{fixed_ts}{payload}{secret}".encode("utf-8")).hexdigest()

    assert headers["Content-Type"] == "application/json"
    assert headers["Authorization"] == (
        f"SHA256 Credential={app_id}, Timestamp={fixed_ts}, Signature={expected_sig}"
    )


def test_shopee_five_level_sub_id_validation() -> None:
    subs = ShopeeAffiliateClient.build_five_level_sub_ids(
        page_key="pg_giadung01",
        post_format="reel",
        angle="painpoint",
        content_id="cid_20261124_042",
        placement="first_comment",
    )
    assert subs == ["pg_giadung01", "reel", "painpoint", "cid_20261124_042", "first_comment"]

    with pytest.raises(ValueError, match="at most 5 subIds"):
        ShopeeAffiliateClient.validate_sub_ids(["a", "b", "c", "d", "e", "f"])


def test_shopee_graphql_execute_and_shortlink_with_mock_transport() -> None:
    captured_requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured_requests.append(request)
        body = json.loads(request.content.decode("utf-8"))
        if "generateShortLink" in body["query"]:
            return httpx.Response(
                200,
                json={"data": {"generateShortLink": {"shortLink": "https://s.shopee.vn/abc123xyz"}}},
            )
        return httpx.Response(
            200,
            json={
                "data": {
                    "productOfferV2": {
                        "nodes": [{"itemId": 998877, "productName": "Nồi Chiên Không Dầu"}]
                    }
                }
            },
        )

    client = ShopeeAffiliateClient(
        app_id="live_app_id",
        secret_key="live_secret",
        transport=httpx.MockTransport(handler),
    )

    short_url = client.generate_short_link(
        origin_url="https://shopee.vn/product/1/2",
        sub_ids=["pg_giadung01", "reel", "deal", "cid_20261124_001", "first_comment"],
    )
    assert short_url == "https://s.shopee.vn/abc123xyz"
    assert len(captured_requests) == 1
    assert captured_requests[0].headers["Authorization"].startswith("SHA256 Credential=live_app_id,")


def test_meta_three_step_reels_publishing_workflow(tmp_path) -> None:
    video_file = tmp_path / "test_reel.mp4"
    video_file.write_bytes(b"\x00\x00\x00\x18ftypmp42_dummy_video_payload")

    steps_called: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        url_str = str(request.url)
        if url_str.endswith("/video_reels"):
            content_str = request.content.decode("utf-8")
            if "upload_phase=start" in content_str:
                steps_called.append("step1_start")
                return httpx.Response(
                    200,
                    json={
                        "video_id": "vid_9001",
                        "upload_url": "https://rupload.facebook.com/video-upload/v25.0/vid_9001",
                    },
                )
            if "upload_phase=finish" in content_str:
                steps_called.append("step3_finish")
                return httpx.Response(200, json={"success": True, "post_id": "page1_vid_9001"})
        if "rupload.facebook.com" in url_str:
            steps_called.append("step2_rupload")
            assert request.headers["Authorization"] == "OAuth real_token_123"
            assert request.headers["offset"] == "0"
            assert int(request.headers["file_size"]) == len(video_file.read_bytes())
            return httpx.Response(200, json={"success": True})
        return httpx.Response(400, json={"error": {"code": 190, "message": "Invalid OAuth token"}})

    meta = MetaGraphClient(
        page_id="page1",
        page_access_token="real_token_123",
        transport=httpx.MockTransport(handler),
    )
    res = meta.publish_reel(caption="Review nồi chiên không dầu", video_path=video_file)
    assert steps_called == ["step1_start", "step2_rupload", "step3_finish"]
    assert res["video_id"] == "vid_9001"
    assert res["post_id"] == "page1_vid_9001"


def test_meta_error_raises_structured_code() -> None:
    def error_handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(
            403,
            json={"error": {"code": 368, "message": "Temporarily blocked for policies violation"}},
        )

    meta = MetaGraphClient(
        page_id="page1",
        page_access_token="real_token_123",
        transport=httpx.MockTransport(error_handler),
    )
    with pytest.raises(MetaGraphAPIError) as exc_info:
        meta.post_comment("post_1", "Link mua hàng")
    assert exc_info.value.error_code == 368


def test_meta_verify_permissions_checks_four_required_scopes() -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "data": [
                    {"permission": "pages_read_engagement", "status": "granted"},
                    {"permission": "pages_manage_posts", "status": "granted"},
                    {"permission": "pages_manage_engagement", "status": "granted"},
                    {"permission": "read_insights", "status": "granted"},
                ]
            },
        )

    meta = MetaGraphClient(
        page_id="1000999888",
        page_access_token="live_sys_user_token",
        transport=httpx.MockTransport(handler),
    )
    report = meta.verify_permissions()
    assert report["live_authenticated"] is True
    assert report["all_required_granted"] is True
    assert report["missing_scopes"] == []

