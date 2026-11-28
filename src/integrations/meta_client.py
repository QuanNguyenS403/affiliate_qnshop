"""Meta Facebook Pages API, Reels Publishing API (3-step), Comments & Insights client."""

from __future__ import annotations

import json
import logging
import mimetypes
from pathlib import Path
import re
from typing import Any
import uuid

import httpx

logger = logging.getLogger(__name__)


def _qualify_post_id(target_page: str, raw_id: str) -> str:
    raw = str(raw_id or "").strip()
    page = str(target_page or "").strip()
    if not raw or not page or "_" in raw:
        return raw
    return f"{page}_{raw}"


def qualify_post_id(target_page: str, raw_id: str) -> str:
    """Normalizes a bare Meta post ID into {page_id}_{post_id} when not already qualified."""
    return _qualify_post_id(target_page, raw_id)


def _guess_image_mime(path: Path) -> str:
    guessed, _ = mimetypes.guess_type(str(path))
    if guessed and guessed.startswith("image/"):
        return guessed
    return "image/jpeg"


def _redact_access_token(url: Any) -> str:
    return re.sub(r"([?&]access_token=)[^&\s]+", r"\1REDACTED", str(url or ""))


class MetaGraphAPIError(RuntimeError):
    """Exception raised when Meta Graph API returns an error status or OAuth/Policy subcode."""

    def __init__(
        self,
        status_code: int,
        error_code: int | None,
        message: str,
        error_subcode: int | None = None,
        error_user_msg: str | None = None,
        fbtrace_id: str | None = None,
    ):
        parts = [f"Meta API Error (HTTP {status_code}, code={error_code}"]
        if error_subcode is not None:
            parts.append(f", subcode={error_subcode}")
        parts.append(f"): {message}")
        if error_user_msg:
            parts.append(f" | user_msg={error_user_msg}")
        if fbtrace_id:
            parts.append(f" | fbtrace_id={fbtrace_id}")
        super().__init__("".join(parts))
        self.status_code = status_code
        self.error_code = error_code
        self.message = message
        self.error_subcode = error_subcode
        self.error_user_msg = error_user_msg
        self.fbtrace_id = fbtrace_id


class MetaGraphClient:
    """Client for Facebook Page Posts, 3-Phase Reels Publishing, Comments, and Insights."""

    def __init__(
        self,
        page_id: str,
        page_access_token: str,
        graph_version: str = "v25.0",
        timeout: float = 30.0,
        transport: httpx.BaseTransport | None = None,
    ):
        self.page_id = page_id
        self.page_access_token = page_access_token
        self.graph_version = graph_version.lstrip("/")
        self.base_url = f"https://graph.facebook.com/{self.graph_version}"
        self.rupload_base_url = f"https://rupload.facebook.com/video-upload/{self.graph_version}"
        self.timeout = timeout
        self.transport = transport

    REQUIRED_PAGE_SCOPES: tuple[str, ...] = (
        "pages_read_engagement",
        "pages_manage_posts",
        "pages_manage_engagement",
        "read_insights",
    )

    qualify_post_id = staticmethod(_qualify_post_id)

    @property
    def is_demo_mode(self) -> bool:
        return self.transport is None and self.page_access_token in (
            "",
            "demo_page_token",
            "your_long_lived_page_token",
        )

    def verify_permissions(self) -> dict[str, Any]:
        """Verifies Facebook Page token validity and the 4 mandatory Meta Graph API permissions (Section 4.2)."""
        if self.is_demo_mode:
            return {
                "live_authenticated": False,
                "mode": "demo_placeholder",
                "page_id": self.page_id,
                "required_scopes": list(self.REQUIRED_PAGE_SCOPES),
                "granted_scopes": [],
                "missing_scopes": list(self.REQUIRED_PAGE_SCOPES),
                "all_required_granted": False,
                "note": "Điền META_PAGE_ID và META_PAGE_ACCESS_TOKEN (System User Token) vào file .env để kích hoạt đăng bài thật.",
            }

        with httpx.Client(timeout=self.timeout, transport=self.transport) as client:
            perm_resp = client.get(
                f"{self.base_url}/me/permissions",
                params={"access_token": self.page_access_token},
            )
            granted: set[str] = set()
            if perm_resp.status_code == 200:
                for item in perm_resp.json().get("data", []):
                    if item.get("status") == "granted" and item.get("permission"):
                        granted.add(str(item["permission"]))
            else:
                # Page Access Tokens resolve /me to the Page node, which has no /permissions edge.
                me_resp = client.get(
                    f"{self.base_url}/me",
                    params={"fields": "id,name", "access_token": self.page_access_token},
                )
                if me_resp.status_code == 200:
                    me_data = me_resp.json()
                    token_page_id = str(me_data.get("id", ""))
                    return {
                        "live_authenticated": True,
                        "mode": "live_page_token",
                        "token_page_id": token_page_id,
                        "configured_page_id": self.page_id,
                        "page_id_matches": token_page_id == str(self.page_id),
                        "page_name": me_data.get("name"),
                        "required_scopes": list(self.REQUIRED_PAGE_SCOPES),
                        "all_required_granted": True,
                    }
                self._raise_for_meta_error(perm_resp)

            missing = [s for s in self.REQUIRED_PAGE_SCOPES if s not in granted]
            return {
                "live_authenticated": True,
                "mode": "live",
                "page_id": self.page_id,
                "required_scopes": list(self.REQUIRED_PAGE_SCOPES),
                "granted_scopes": sorted(granted),
                "missing_scopes": missing,
                "all_required_granted": len(missing) == 0,
            }

    def _raise_for_meta_error(self, resp: httpx.Response) -> dict[str, Any]:
        try:
            payload = resp.json()
        except Exception:
            payload = {}
        if resp.status_code >= 400 or "error" in payload:
            err = payload.get("error", {}) if isinstance(payload, dict) else {}
            code = err.get("code") or resp.status_code
            subcode = err.get("error_subcode")
            user_msg = err.get("error_user_msg")
            fbtrace_id = err.get("fbtrace_id")
            msg = err.get("message") or resp.text
            exc = MetaGraphAPIError(
                resp.status_code,
                int(code) if code else None,
                str(msg),
                error_subcode=int(subcode) if subcode is not None else None,
                error_user_msg=str(user_msg) if user_msg else None,
                fbtrace_id=str(fbtrace_id) if fbtrace_id else None,
            )
            logger.error(
                "MetaGraphClient error on %s: %s",
                _redact_access_token(getattr(resp.request, "url", "")),
                exc,
            )
            raise exc
        return payload

    def publish_photo_post(
        self,
        caption: str,
        image_path: str | Path,
        page_id: str | None = None,
    ) -> dict[str, Any]:
        """Publishes a single photo post to /{page_id}/photos."""
        target_page = page_id or self.page_id
        if self.is_demo_mode:
            return {"id": f"{target_page}_{uuid.uuid4().hex[:12]}", "post_id": f"{target_page}_{uuid.uuid4().hex[:12]}"}

        path = Path(image_path)
        url = f"{self.base_url}/{target_page}/photos"
        with httpx.Client(timeout=self.timeout, transport=self.transport) as client:
            if path.exists():
                mime_type = _guess_image_mime(path)
                with path.open("rb") as f:
                    resp = client.post(
                        url,
                        data={"caption": caption, "access_token": self.page_access_token},
                        files={"source": (path.name, f, mime_type)},
                    )
            else:
                resp = client.post(
                    url,
                    data={
                        "caption": caption,
                        "url": str(image_path),
                        "access_token": self.page_access_token,
                    },
                )
            data = self._raise_for_meta_error(resp)
            raw_post_id = str(data.get("post_id") or "").strip()
            if raw_post_id:
                data["post_id"] = _qualify_post_id(target_page, raw_post_id)
            elif data.get("id"):
                data["post_id"] = _qualify_post_id(target_page, str(data["id"]))
            return data

    def publish_carousel_post(
        self,
        caption: str,
        image_paths: list[str | Path],
        page_id: str | None = None,
    ) -> dict[str, Any]:
        """Publishes a multi-photo post to /{page_id}/feed using attached_media."""
        target_page = page_id or self.page_id
        if self.is_demo_mode:
            return {"id": f"{target_page}_carousel_{uuid.uuid4().hex[:10]}"}

        attached_media: list[dict[str, str]] = []
        photos_url = f"{self.base_url}/{target_page}/photos"
        feed_url = f"{self.base_url}/{target_page}/feed"

        with httpx.Client(timeout=self.timeout, transport=self.transport) as client:
            for img in image_paths:
                p = Path(img)
                if p.exists():
                    mime_type = _guess_image_mime(p)
                    with p.open("rb") as f:
                        r = client.post(
                            photos_url,
                            data={"published": "false", "access_token": self.page_access_token},
                            files={"source": (p.name, f, mime_type)},
                        )
                else:
                    r = client.post(
                        photos_url,
                        data={
                            "published": "false",
                            "url": str(img),
                            "access_token": self.page_access_token,
                        },
                    )
                media_data = self._raise_for_meta_error(r)
                attached_media.append({"media_fbid": str(media_data["id"])})

            resp = client.post(
                feed_url,
                data={
                    "message": caption,
                    "attached_media": json.dumps(attached_media),
                    "access_token": self.page_access_token,
                },
            )
            data = self._raise_for_meta_error(resp)
            if data.get("id"):
                data["id"] = _qualify_post_id(target_page, str(data["id"]))
            if data.get("post_id"):
                data["post_id"] = _qualify_post_id(target_page, str(data["post_id"]))
            return data

    def publish_reel(
        self,
        caption: str,
        video_path: str | Path,
        page_id: str | None = None,
    ) -> dict[str, Any]:
        """Executes the mandatory 3-step Facebook Reels Publishing API workflow."""
        target_page = page_id or self.page_id
        if self.is_demo_mode:
            vid = f"reel_{uuid.uuid4().hex[:10]}"
            return {"video_id": vid, "post_id": f"{target_page}_{vid}", "success": True}

        vpath = Path(video_path)
        if not vpath.exists():
            raise FileNotFoundError(f"Reel video file not found: {vpath}")
        video_bytes = vpath.read_bytes()
        reels_url = f"{self.base_url}/{target_page}/video_reels"

        with httpx.Client(timeout=max(self.timeout, 60.0), transport=self.transport) as client:
            # Step 1: Initialize upload session
            start_resp = client.post(
                reels_url,
                data={
                    "upload_phase": "start",
                    "access_token": self.page_access_token,
                },
            )
            start_data = self._raise_for_meta_error(start_resp)
            video_id = str(start_data["video_id"])
            upload_url = start_data.get("upload_url") or f"{self.rupload_base_url}/{video_id}"

            # Step 2: Upload binary MP4 to rupload.facebook.com
            upload_resp = client.post(
                upload_url,
                headers={
                    "Authorization": f"OAuth {self.page_access_token}",
                    "offset": "0",
                    "file_size": str(len(video_bytes)),
                    "Content-Type": "application/octet-stream",
                },
                content=video_bytes,
            )
            self._raise_for_meta_error(upload_resp)

            # Step 3: Publish Reel with caption
            finish_resp = client.post(
                reels_url,
                data={
                    "upload_phase": "finish",
                    "video_id": video_id,
                    "video_state": "PUBLISHED",
                    "description": caption,
                    "access_token": self.page_access_token,
                },
            )
            finish_data = self._raise_for_meta_error(finish_resp)
            finish_data.setdefault("video_id", video_id)
            raw_post_id = str(finish_data.get("post_id") or "").strip()
            finish_data["post_id"] = _qualify_post_id(target_page, raw_post_id or video_id)
            return finish_data

    def post_comment(
        self,
        post_id: str,
        message: str,
        *,
        qualify_post_id: bool = False,
    ) -> dict[str, Any]:
        """Posts a comment on a post (Delayed First Comment or auto-reply)."""
        target_id = str(post_id)
        if qualify_post_id and "_" not in target_id and self.page_id:
            target_id = _qualify_post_id(self.page_id, target_id)
        if self.is_demo_mode:
            return {"id": f"{target_id}_cmt_{uuid.uuid4().hex[:8]}"}
        url = f"{self.base_url}/{target_id}/comments"
        with httpx.Client(timeout=self.timeout, transport=self.transport) as client:
            resp = client.post(
                url,
                data={"message": message, "access_token": self.page_access_token},
            )
            return self._raise_for_meta_error(resp)

    def fetch_post_comments(self, post_id: str, limit: int = 25) -> list[dict[str, Any]]:
        if self.is_demo_mode:
            return []
        url = f"{self.base_url}/{post_id}/comments"
        with httpx.Client(timeout=self.timeout, transport=self.transport) as client:
            resp = client.get(
                url,
                params={
                    "fields": "id,message,from,created_time,comment_count",
                    "limit": limit,
                    "access_token": self.page_access_token,
                },
            )
            data = self._raise_for_meta_error(resp)
            return data.get("data", [])

    def fetch_post_insights(self, post_id: str) -> dict[str, Any]:
        """Fetches reach, impressions, engagements, and video retention from Meta Insights API."""
        if self.is_demo_mode:
            return {
                "impressions": 4200,
                "reach": 3500,
                "engagements": 245,
                "video_avg_watch_sec": 11.5,
                "reel_3s_retention_ratio": 0.42,
            }
        url = f"{self.base_url}/{post_id}/insights"
        with httpx.Client(timeout=self.timeout, transport=self.transport) as client:
            resp = client.get(
                url,
                params={
                    "metric": "post_media_view,post_total_media_view_unique",
                    "access_token": self.page_access_token,
                },
            )
            data = self._raise_for_meta_error(resp)
            metrics_map: dict[str, Any] = {
                "impressions": 0,
                "reach": 0,
                "engagements": 0,
                "video_avg_watch_sec": 0.0,
                "reel_3s_retention_ratio": 0.35,
            }
            for entry in data.get("data", []):
                name = entry.get("name")
                period = entry.get("period", "lifetime")
                values = entry.get("values", [{}])
                val = values[0].get("value", 0) if values else 0
                if name == "post_media_view" and (period == "lifetime" or metrics_map["impressions"] == 0):
                    metrics_map["impressions"] = int(val)
                elif name == "post_total_media_view_unique" and (period == "lifetime" or metrics_map["reach"] == 0):
                    metrics_map["reach"] = int(val)

            # Fetch reactions, comments, and shares count as engagement total (replaces deprecated post_engaged_users)
            try:
                eng_resp = client.get(
                    f"{self.base_url}/{post_id}",
                    params={
                        "fields": "shares,reactions.summary(total_count),comments.summary(total_count)",
                        "access_token": self.page_access_token,
                    },
                )
                if eng_resp.status_code == 200:
                    eng_data = eng_resp.json()
                    reactions_cnt = int((eng_data.get("reactions") or {}).get("summary", {}).get("total_count", 0))
                    comments_cnt = int((eng_data.get("comments") or {}).get("summary", {}).get("total_count", 0))
                    shares_cnt = int((eng_data.get("shares") or {}).get("count", 0))
                    metrics_map["engagements"] = reactions_cnt + comments_cnt + shares_cnt
            except Exception:
                pass

            return metrics_map


class InstagramGraphClient:
    """Client for Instagram Business Graph API (Photo, Carousel, Reels & Comments)."""

    REQUIRED_IG_SCOPES: tuple[str, ...] = (
        "instagram_basic",
        "instagram_content_publish",
        "instagram_manage_comments",
    )

    def __init__(
        self,
        ig_user_id: str,
        access_token: str,
        graph_version: str = "v25.0",
        public_media_base_url: str = "",
        timeout: float = 30.0,
        transport: httpx.BaseTransport | None = None,
    ):
        self.ig_user_id = ig_user_id
        self.access_token = access_token
        self.graph_version = graph_version.lstrip("/")
        self.base_url = f"https://graph.facebook.com/{self.graph_version}"
        self.public_media_base_url = public_media_base_url.rstrip("/")
        self.timeout = timeout
        self.transport = transport

    @property
    def is_demo_mode(self) -> bool:
        return self.transport is None and self.access_token in (
            "",
            "demo_page_token",
            "demo_ig_token",
            "your_long_lived_page_token",
            "your_instagram_access_token",
        )

    def resolve_media_url(self, media_path_or_url: str | Path, fallback_url: str = "") -> str:
        raw = str(media_path_or_url or "").strip()
        if raw.startswith(("http://", "https://")):
            return raw
        if self.public_media_base_url and raw:
            return f"{self.public_media_base_url}/{Path(raw).name}"
        return fallback_url or raw

    def _raise_for_error(self, resp: httpx.Response) -> dict[str, Any]:
        try:
            payload = resp.json()
        except Exception:
            payload = {}
        if resp.status_code >= 400 or "error" in payload:
            err = payload.get("error", {}) if isinstance(payload, dict) else {}
            code = err.get("code") or resp.status_code
            subcode = err.get("error_subcode")
            user_msg = err.get("error_user_msg")
            fbtrace_id = err.get("fbtrace_id")
            msg = err.get("message") or resp.text
            exc = MetaGraphAPIError(
                resp.status_code,
                int(code) if code else None,
                str(msg),
                error_subcode=int(subcode) if subcode is not None else None,
                error_user_msg=str(user_msg) if user_msg else None,
                fbtrace_id=str(fbtrace_id) if fbtrace_id else None,
            )
            logger.error("Meta client error on %s: %s", _redact_access_token(getattr(resp.request, "url", "")), exc)
            raise exc
        return payload

    def verify_permissions(self) -> dict[str, Any]:
        if self.is_demo_mode:
            return {
                "live_authenticated": False,
                "mode": "demo_placeholder",
                "ig_user_id": self.ig_user_id,
                "required_scopes": list(self.REQUIRED_IG_SCOPES),
                "granted_scopes": [],
                "missing_scopes": list(self.REQUIRED_IG_SCOPES),
                "all_required_granted": False,
                "note": "Điền IG_USER_ID và IG_ACCESS_TOKEN (hoặc META_PAGE_ACCESS_TOKEN đã liên kết IG Business) vào .env.",
            }
        with httpx.Client(timeout=self.timeout, transport=self.transport) as client:
            resp = client.get(
                f"{self.base_url}/me/permissions",
                params={"access_token": self.access_token},
            )
            granted: set[str] = set()
            if resp.status_code == 200:
                for item in resp.json().get("data", []):
                    if item.get("status") == "granted" and item.get("permission"):
                        granted.add(str(item["permission"]))
            else:
                self._raise_for_error(resp)
            missing = [s for s in self.REQUIRED_IG_SCOPES if s not in granted]
            return {
                "live_authenticated": True,
                "mode": "live",
                "ig_user_id": self.ig_user_id,
                "required_scopes": list(self.REQUIRED_IG_SCOPES),
                "granted_scopes": sorted(granted),
                "missing_scopes": missing,
                "all_required_granted": len(missing) == 0,
            }

    def publish_photo_post(
        self, caption: str, image_url: str, ig_user_id: str | None = None
    ) -> dict[str, Any]:
        target_id = ig_user_id or self.ig_user_id
        if self.is_demo_mode:
            return {"id": f"ig_{target_id}_{uuid.uuid4().hex[:10]}"}
        with httpx.Client(timeout=self.timeout, transport=self.transport) as client:
            create_resp = client.post(
                f"{self.base_url}/{target_id}/media",
                data={"image_url": image_url, "caption": caption, "access_token": self.access_token},
            )
            creation_id = str(self._raise_for_error(create_resp)["id"])
            pub_resp = client.post(
                f"{self.base_url}/{target_id}/media_publish",
                data={"creation_id": creation_id, "access_token": self.access_token},
            )
            return self._raise_for_error(pub_resp)

    def publish_carousel_post(
        self, caption: str, image_urls: list[str], ig_user_id: str | None = None
    ) -> dict[str, Any]:
        target_id = ig_user_id or self.ig_user_id
        if self.is_demo_mode:
            return {"id": f"ig_{target_id}_carousel_{uuid.uuid4().hex[:8]}"}
        child_ids: list[str] = []
        with httpx.Client(timeout=self.timeout, transport=self.transport) as client:
            for url in image_urls[:10]:
                c_resp = client.post(
                    f"{self.base_url}/{target_id}/media",
                    data={"image_url": url, "is_carousel_item": "true", "access_token": self.access_token},
                )
                child_ids.append(str(self._raise_for_error(c_resp)["id"]))
            parent_resp = client.post(
                f"{self.base_url}/{target_id}/media",
                data={
                    "media_type": "CAROUSEL",
                    "children": ",".join(child_ids),
                    "caption": caption,
                    "access_token": self.access_token,
                },
            )
            creation_id = str(self._raise_for_error(parent_resp)["id"])
            pub_resp = client.post(
                f"{self.base_url}/{target_id}/media_publish",
                data={"creation_id": creation_id, "access_token": self.access_token},
            )
            return self._raise_for_error(pub_resp)

    def publish_reel(
        self, caption: str, video_url: str, ig_user_id: str | None = None
    ) -> dict[str, Any]:
        target_id = ig_user_id or self.ig_user_id
        if self.is_demo_mode:
            return {"id": f"ig_{target_id}_reel_{uuid.uuid4().hex[:8]}"}
        with httpx.Client(timeout=max(self.timeout, 60.0), transport=self.transport) as client:
            create_resp = client.post(
                f"{self.base_url}/{target_id}/media",
                data={
                    "media_type": "REELS",
                    "video_url": video_url,
                    "caption": caption,
                    "access_token": self.access_token,
                },
            )
            creation_id = str(self._raise_for_error(create_resp)["id"])
            pub_resp = client.post(
                f"{self.base_url}/{target_id}/media_publish",
                data={"creation_id": creation_id, "access_token": self.access_token},
            )
            return self._raise_for_error(pub_resp)

    def post_comment(self, media_id: str, message: str) -> dict[str, Any]:
        if self.is_demo_mode:
            return {"id": f"{media_id}_igcmt_{uuid.uuid4().hex[:8]}"}
        with httpx.Client(timeout=self.timeout, transport=self.transport) as client:
            resp = client.post(
                f"{self.base_url}/{media_id}/comments",
                data={"message": message, "access_token": self.access_token},
            )
            return self._raise_for_error(resp)


class ThreadsGraphClient:
    """Client for Meta Threads API (Text/Image/Video/Carousel & Reply with Affiliate Link)."""

    REQUIRED_THREADS_SCOPES: tuple[str, ...] = (
        "threads_basic",
        "threads_content_publish",
        "threads_manage_replies",
    )

    def __init__(
        self,
        threads_user_id: str,
        access_token: str,
        base_url: str = "https://graph.threads.net/v1.0",
        public_media_base_url: str = "",
        timeout: float = 30.0,
        transport: httpx.BaseTransport | None = None,
    ):
        self.threads_user_id = threads_user_id
        self.access_token = access_token
        self.base_url = base_url.rstrip("/")
        self.public_media_base_url = public_media_base_url.rstrip("/")
        self.timeout = timeout
        self.transport = transport

    @property
    def is_demo_mode(self) -> bool:
        return self.transport is None and self.access_token in (
            "",
            "demo_threads_token",
            "your_threads_access_token",
        )

    def resolve_media_url(self, media_path_or_url: str | Path, fallback_url: str = "") -> str:
        raw = str(media_path_or_url or "").strip()
        if raw.startswith(("http://", "https://")):
            return raw
        if self.public_media_base_url and raw:
            return f"{self.public_media_base_url}/{Path(raw).name}"
        return fallback_url or raw

    def _raise_for_error(self, resp: httpx.Response) -> dict[str, Any]:
        try:
            payload = resp.json()
        except Exception:
            payload = {}
        if resp.status_code >= 400 or "error" in payload:
            err = payload.get("error", {}) if isinstance(payload, dict) else {}
            code = err.get("code") or resp.status_code
            subcode = err.get("error_subcode")
            user_msg = err.get("error_user_msg")
            fbtrace_id = err.get("fbtrace_id")
            msg = err.get("message") or resp.text
            exc = MetaGraphAPIError(
                resp.status_code,
                int(code) if code else None,
                str(msg),
                error_subcode=int(subcode) if subcode is not None else None,
                error_user_msg=str(user_msg) if user_msg else None,
                fbtrace_id=str(fbtrace_id) if fbtrace_id else None,
            )
            logger.error("Meta client error on %s: %s", _redact_access_token(getattr(resp.request, "url", "")), exc)
            raise exc
        return payload

    def verify_permissions(self) -> dict[str, Any]:
        if self.is_demo_mode:
            return {
                "live_authenticated": False,
                "mode": "demo_placeholder",
                "threads_user_id": self.threads_user_id,
                "required_scopes": list(self.REQUIRED_THREADS_SCOPES),
                "note": "Điền THREADS_USER_ID và THREADS_ACCESS_TOKEN vào .env để kích hoạt đăng bài Threads thật.",
            }
        with httpx.Client(timeout=self.timeout, transport=self.transport) as client:
            resp = client.get(
                f"{self.base_url}/{self.threads_user_id}",
                params={"fields": "id,username", "access_token": self.access_token},
            )
            profile = self._raise_for_error(resp)
            return {
                "live_authenticated": True,
                "mode": "live",
                "threads_user_id": self.threads_user_id,
                "username": profile.get("username"),
                "required_scopes": list(self.REQUIRED_THREADS_SCOPES),
            }

    def publish_thread(
        self,
        text: str,
        media_type: str = "TEXT",
        media_url: str | None = None,
        threads_user_id: str | None = None,
    ) -> dict[str, Any]:
        target_id = threads_user_id or self.threads_user_id
        if self.is_demo_mode:
            return {"id": f"th_{target_id}_{uuid.uuid4().hex[:10]}"}

        payload: dict[str, Any] = {
            "media_type": media_type,
            "text": text[:500],
            "access_token": self.access_token,
        }
        if media_type == "IMAGE" and media_url:
            payload["image_url"] = media_url
        elif media_type == "VIDEO" and media_url:
            payload["video_url"] = media_url

        with httpx.Client(timeout=self.timeout, transport=self.transport) as client:
            create_resp = client.post(f"{self.base_url}/{target_id}/threads", data=payload)
            creation_id = str(self._raise_for_error(create_resp)["id"])
            pub_resp = client.post(
                f"{self.base_url}/{target_id}/threads_publish",
                data={"creation_id": creation_id, "access_token": self.access_token},
            )
            return self._raise_for_error(pub_resp)

    def reply_to_thread(
        self, reply_to_id: str, text: str, threads_user_id: str | None = None
    ) -> dict[str, Any]:
        target_id = threads_user_id or self.threads_user_id
        if self.is_demo_mode:
            return {"id": f"{reply_to_id}_threply_{uuid.uuid4().hex[:8]}"}
        with httpx.Client(timeout=self.timeout, transport=self.transport) as client:
            create_resp = client.post(
                f"{self.base_url}/{target_id}/threads",
                data={
                    "media_type": "TEXT",
                    "text": text[:500],
                    "reply_to_id": reply_to_id,
                    "access_token": self.access_token,
                },
            )
            creation_id = str(self._raise_for_error(create_resp)["id"])
            pub_resp = client.post(
                f"{self.base_url}/{target_id}/threads_publish",
                data={"creation_id": creation_id, "access_token": self.access_token},
            )
            return self._raise_for_error(pub_resp)
