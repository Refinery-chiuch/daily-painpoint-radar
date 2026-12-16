from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
import hashlib
import json
import os
from pathlib import Path
import re
import sqlite3
import time
import xml.etree.ElementTree as ET
from zoneinfo import ZoneInfo
from pydantic import BaseModel, Field, HttpUrl, field_validator
import requests
import yaml


class RawDoc(BaseModel):
    doc_id: str
    source_name: str
    source_url: HttpUrl
    published_at: datetime
    title: str
    body: str
    content_hash: str


class ClusterCand(BaseModel):
    cluster_id: str
    tokens: list[str]
    mention_count: int = Field(..., ge=1)
    delta_status: str
    docs: list[RawDoc]


class PainPointItem(BaseModel):
    cluster_id: str
    category: str
    problem_summary: str = Field(..., min_length=6, max_length=150)
    user_workaround: str = Field(..., min_length=4, max_length=180)
    opportunity_angle: str = Field(..., min_length=6, max_length=180)
    severity_score: int = Field(..., ge=1, le=5)
    mention_count: int = Field(..., ge=1)
    delta_status: str
    source_url: HttpUrl
    evidence_quote: str = Field(..., min_length=5, max_length=260)

    @field_validator("evidence_quote")
    @classmethod
    def check_quote(cls, v: str) -> str:
        bad = {"없음", "내용 없음", "출처 미상", "n/a", "none"}
        if v.strip().lower() in bad:
            raise ValueError("Invalid quote")
        return v


def clean_html(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", text or "")).strip()


def parse_dt(raw: str | None) -> datetime:
    if not raw:
        return datetime.now(timezone.utc)
    try:
        dt = parsedate_to_datetime(raw)
        return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
    except Exception:
        return datetime.now(timezone.utc)


def fetch_with_retry(url: str, timeout: int, retries: int, backoff: float) -> str:
    headers = {"User-Agent": "Mozilla/5.0 (compatible; DailyPainpointRadar/1.0)"}
    last_err = None
    for i in range(retries):
        try:
            r = requests.get(url, headers=headers, timeout=timeout)
            r.raise_for_status()
            return r.text
        except Exception as exc:
            last_err = exc
            time.sleep(backoff * (2**i))
    raise RuntimeError(f"Fetch error ({url}): {last_err}")


def init_db(db_path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(str(db_path))
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS seen_docs (
            content_hash TEXT PRIMARY KEY,
            source_url TEXT NOT NULL,
            seen_at TEXT NOT NULL
        )
        """
    )
    conn.commit()
    return conn


def collect_docs(sources: list[dict], conn: sqlite3.Connection, timeout: int, retries: int, backoff: float) -> tuple[list[RawDoc], list[str]]:
    docs: list[RawDoc] = []
    errors: list[str] = []

    for src in sources:
        if not src.get("enabled", True):
            continue
        try:
            xml_text = fetch_with_retry(src["url"], timeout, retries, backoff)
            root = ET.fromstring(xml_text)
            entries = root.findall(".//item") or root.findall(".//{http://www.w3.org/2005/Atom}entry")

            for e in entries:
                t_el = e.find("title")
                if t_el is None:
                    t_el = e.find("{http://www.w3.org/2005/Atom}title")
                title = clean_html(t_el.text if t_el is not None else "")

                l_el = e.find("link")
                link = ""
                if l_el is not None:
                    link = (l_el.text or "").strip() or (l_el.attrib.get("href") or "").strip()
                if not link:
                    al = e.find("{http://www.w3.org/2005/Atom}link")
                    if al is not None:
                        link = (al.attrib.get("href") or "").strip()

                d_el = e.find("description")
                if d_el is None:
                    d_el = e.find("{http://www.w3.org/2005/Atom}summary")
                if d_el is None:
                    d_el = e.find("{http://www.w3.org/2005/Atom}content")
                body = clean_html(d_el.text if d_el is not None else "") or title

                p_el = e.find("pubDate")
                if p_el is None:
                    p_el = e.find("{http://www.w3.org/2005/Atom}updated")
                pub_dt = parse_dt(p_el.text if p_el is not None else None)

                if not title or not link:
                    continue

                sig = f"{link}|{title.lower()}|{body[:180].lower()}"
                c_hash = hashlib.sha256(sig.encode("utf-8")).hexdigest()
                if conn.execute("SELECT 1 FROM seen_docs WHERE content_hash = ?", (c_hash,)).fetchone():
                    continue

                docs.append(
                    RawDoc(
                        doc_id=c_hash[:16],
                        source_name=src["name"],
                        source_url=link,
                        published_at=pub_dt,
                        title=title,
                        body=body,
                        content_hash=c_hash,
                    )
                )
                conn.execute(
                    "INSERT OR IGNORE INTO seen_docs (content_hash, source_url, seen_at) VALUES (?, ?, ?)",
                    (c_hash, link, datetime.now(timezone.utc).isoformat()),
                )
            conn.commit()
        except Exception as exc:
            errors.append(f"[{src['name']}] {exc}")

    return docs, errors


def tokenize(text: str) -> set[str]:
    stop = {"있는", "하는", "에서", "으로", "대한", "위해", "the", "and", "for", "with", "that", "this"}
    return {w for w in re.findall(r"[가-힣a-zA-Z0-9]{2,}", text.lower()) if w not in stop}


def jaccard(a: set[str], b: set[str]) -> float:
    return (len(a & b) / len(a | b)) if (a and b) else 0.0


def build_clusters(docs: list[RawDoc], cfg: dict, state_path: Path) -> tuple[list[ClusterCand], dict]:
    blocked = [k.lower() for k in cfg.get("blocked_keywords", [])]
    min_chars = int(cfg.get("min_body_chars", 20))
    sim_th = float(cfg.get("dedup_similarity_threshold", 0.72))
    lookback = int(cfg.get("dedup_lookback_days", 14))
    max_c = int(cfg.get("max_clusters_for_llm", 10))

    clean_docs = []
    for d in docs:
        comb = f"{d.title} {d.body}".lower()
        if len(d.body.strip()) < min_chars:
            continue
        if any(b in comb for b in blocked):
            continue
        clean_docs.append(d)

    groups: list[list[RawDoc]] = []
    group_toks: list[set[str]] = []
    for d in clean_docs:
        toks = tokenize(f"{d.title} {d.body[:250]}")
        best_i, best_s = -1, 0.0
        for i, gt in enumerate(group_toks):
            s = jaccard(toks, gt)
            if s >= sim_th and s > best_s:
                best_i, best_s = i, s
        if best_i >= 0:
            groups[best_i].append(d)
            group_toks[best_i] |= toks
        else:
            groups.append([d])
            group_toks.append(toks)

    try:
        prev_state = json.loads(state_path.read_text(encoding="utf-8"))
    except Exception:
        prev_state = {"clusters": []}

    cutoff = datetime.now(timezone.utc) - timedelta(days=lookback)
    recent = []
    for h in prev_state.get("clusters", []):
        try:
            dt = datetime.fromisoformat(h["last_seen_at"])
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            if dt >= cutoff:
                recent.append(h)
        except Exception:
            continue

    cands: list[ClusterCand] = []
    for grp, toks in zip(groups, group_toks):
        cnt = len(grp)
        matched = next((h for h in recent if jaccard(toks, set(h.get("tokens", []))) >= sim_th), None)
        if matched is None:
            status = "NEW"
        elif cnt >= int(matched.get("prev_mentions", 1)) * 2:
            status = "SPIKE"
        else:
            status = "RECURRING"
