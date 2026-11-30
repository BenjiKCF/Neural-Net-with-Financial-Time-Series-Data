"""Stable source identities and backward-compatible Part 4 protocol hashing.

Acquisition timestamps, GitHub counters and uploader profile metadata do not
identify the downloaded bytes. New registrations retain the complete acquisition
receipt separately and hash a source identity with explicitly selected asset
identity fields. Existing protocol sources are never rewritten during validation.
"""

from __future__ import annotations

import copy
import datetime as dt
import json
import re
from urllib.parse import urlparse

ASSET_IDENTITY_FIELDS = (
    "id",
    "name",
    "size",
    "digest",
    "browser_download_url",
    "content_type",
)
REQUIRED_ASSET_FIELDS = frozenset(ASSET_IDENTITY_FIELDS) - {"content_type"}
REQUIRED_ASSET_NAMES = frozenset({"qlib_bin.manifest.json", "qlib_bin.tar.gz"})
NON_IDENTITY_PROTOCOL_FIELDS = frozenset(
    {
        "identity_sha256",
        "registered_at_utc",
        "source_commit",
        "hardware",
        "source_acquisition",
    }
)


def _mapping(value, name):
    if not isinstance(value, dict) or any(not isinstance(key, str) for key in value):
        raise ValueError(f"{name} must be a mapping with string keys")


def _date(value, name):
    if not isinstance(value, str) or not re.fullmatch(r"\d{4}-\d{2}-\d{2}", value):
        raise ValueError(f"{name} must be a canonical YYYY-MM-DD date")
    try:
        dt.date.fromisoformat(value)
    except ValueError as error:
        raise ValueError(f"{name} must be a canonical YYYY-MM-DD date") from error


def _sha256(value, name):
    if not isinstance(value, str) or not re.fullmatch(r"sha256:[0-9a-f]{64}", value):
        raise ValueError(f"{name} must be a SHA256 digest")


def immutable_source_identity(metadata: dict) -> dict:
    """Deep-copy substantive provider metadata, excluding acquisition volatility.

    Only top-level ``retrieved_at_utc`` is removed outside the asset objects.
    Asset objects retain id, name, size, digest, browser_download_url and optional
    content_type. Full validation manifests, release/calendar/membership details,
    and additional source fields remain in the identity unchanged. This function
    validates the receipt shape; it does not revalidate the downloaded archive.
    """
    _mapping(metadata, "Source metadata")
    required = {"source", "release_tag", "target_trade_date", "assets", "validation"}
    missing = required - set(metadata)
    if missing:
        raise ValueError(f"Source metadata is missing required fields: {sorted(missing)}")
    if not isinstance(metadata["source"], str) or not metadata["source"].strip():
        raise ValueError("source must be a nonempty source identifier")
    for name in ("release_tag", "target_trade_date"):
        _date(metadata[name], name)
    assets = metadata["assets"]
    _mapping(assets, "assets")
    if not REQUIRED_ASSET_NAMES.issubset(assets):
        raise ValueError("Source assets must include the Qlib archive and its manifest")
    canonical_assets = {}
    for name, asset in assets.items():
        _mapping(asset, f"assets.{name}")
        missing = REQUIRED_ASSET_FIELDS - set(asset)
        if missing:
            raise ValueError(f"assets.{name} is missing required fields: {sorted(missing)}")
        if not name or asset["name"] != name:
            raise ValueError("Asset names must be nonempty and agree with their mapping keys")
        for field in ("id", "size"):
            if type(asset[field]) is not int or asset[field] < 1:
                raise ValueError(f"assets.{name}.{field} must be a positive integer")
        _sha256(asset["digest"], f"assets.{name}.digest")
        url = asset["browser_download_url"]
        if not isinstance(url, str):
            raise ValueError(f"assets.{name}.browser_download_url must be an HTTPS URL")
        parsed = urlparse(url)
        if parsed.scheme != "https" or not parsed.netloc or not parsed.path:
            raise ValueError(f"assets.{name}.browser_download_url must be an HTTPS URL")
        if "content_type" in asset and (
            not isinstance(asset["content_type"], str) or not asset["content_type"].strip()
        ):
            raise ValueError(f"assets.{name}.content_type must be a nonempty string")
        canonical_assets[name] = {
            field: copy.deepcopy(asset[field]) for field in ASSET_IDENTITY_FIELDS if field in asset
        }
    validation = metadata["validation"]
    _mapping(validation, "validation")
    manifest = validation.get("manifest")
    _mapping(manifest, "validation.manifest")
    if not manifest:
        raise ValueError("validation.manifest must be nonempty")
    _sha256(validation.get("manifest_sha256"), "validation.manifest_sha256")
    identity = copy.deepcopy(metadata)
    identity.pop("retrieved_at_utc", None)
    identity["assets"] = canonical_assets
    try:
        json.dumps(identity, allow_nan=False)
    except (ValueError, TypeError) as error:
        raise ValueError("Source identity must contain finite JSON-compatible values") from error
    return identity


def protocol_identity_fields(protocol: dict) -> dict:
    """Return fields hashed at registration without rewriting legacy sources.

    Old protocols include the full original source metadata in their digest.
    Canonicalizing that source while validating an old digest would invalidate
    genuine existing evidence. New protocols store their already-canonical
    source in the same field and keep the original receipt in source_acquisition.
    """
    _mapping(protocol, "Protocol")
    return {
        key: copy.deepcopy(value)
        for key, value in protocol.items()
        if key not in NON_IDENTITY_PROTOCOL_FIELDS
    }
