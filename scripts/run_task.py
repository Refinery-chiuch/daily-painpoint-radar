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

        cid = hashlib.md5(f"{grp[0].doc_id}:{cnt}".encode("utf-8")).hexdigest()[:12]
        cands.append(
            ClusterCand(
                cluster_id=cid,
                tokens=sorted(toks)[:25],
                mention_count=cnt,
                delta_status=status,
                docs=grp,
            )
        )

    order = {"NEW": 0, "SPIKE": 1, "RECURRING": 2}
    cands.sort(key=lambda c: (order.get(c.delta_status, 9), -c.mention_count))
    selected = cands[:max_c]

    now_iso = datetime.now(timezone.utc).isoformat()
    hist_map = {h.get("cluster_id", f"old_{i}"): h for i, h in enumerate(recent)}
    for c in selected:
        hist_map[c.cluster_id] = {
            "cluster_id": c.cluster_id,
            "tokens": c.tokens,
            "prev_mentions": c.mention_count,
            "last_seen_at": now_iso,
        }

    return selected, {"clusters": list(hist_map.values())[-200:]}


def verify_quote(quote: str, cluster: ClusterCand) -> bool:
    qn = re.sub(r"\s+", " ", quote or "").strip().lower()
    if len(qn) < 5:
        return False
    for d in cluster.docs:
        hay = re.sub(r"\s+", " ", f"{d.title} {d.body}").strip().lower()
        if qn in hay:
            return True
    return False


def extract_items(candidates: list[ClusterCand], api_key: str) -> tuple[list[PainPointItem], int]:
    if not candidates or not api_key:
        return [], 0

def _pick_available_model(api_key: str) -> str:
    try:
        r = requests.get(
            f"https://generativelanguage.googleapis.com/v1beta/models?key={api_key}",
            timeout=15,
        )
        r.raise_for_status()
        for m in r.json().get("models", []):
            name = (m.get("name") or "").replace("models/", "")
            methods = m.get("supportedGenerationMethods") or []
            if "generateContent" in methods and ("flash" in name or "gemini" in name):
                return name
    except Exception:
        pass
    return "gemini-2.0-flash"


def extract_items(candidates: list[ClusterCand], api_key: str) -> tuple[list[PainPointItem], int]:
    if not candidates or not api_key:
        return [], 0

    model = os.getenv("GEMINI_MODEL", "").strip() or _pick_available_model(api_key)
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"
    
    compact = [
        {
            "cluster_id": c.cluster_id,
            "mention_count": c.mention_count,
            "delta_status": c.delta_status,
            "articles": [{"title": d.title, "body": d.body[:400], "url": str(d.source_url)} for d in c.docs[:2]],
        }
        for c in candidates
    ]

    prompt = (
        "제공된 articles 내용만 바탕으로 일상생활 불편(Pain Point)을 분석해 JSON으로만 답하세요.\n"
        "규칙:\n"
        "- evidence_quote는 반드시 articles의 title 또는 body에서 가져온 원문 문구여야 합니다.\n"
        "- source_url은 해당 article의 url과 정확히 일치해야 합니다.\n"
        "- JSON 형식: {\"items\": [{\"cluster_id\":\"...\",\"category\":\"주거·생활환경 또는 가전·디지털기기 또는 생활·기타\","
        "\"problem_summary\":\"...\",\"user_workaround\":\"...\",\"opportunity_angle\":\"...\","
        "\"severity_score\":3,\"mention_count\":1,\"delta_status\":\"NEW\",\"source_url\":\"https://...\",\"evidence_quote\":\"...\"}]}\n\n"
        f"데이터:\n{json.dumps(compact, ensure_ascii=False)}"
    )

    resp = requests.post(
        url,
        json={"contents": [{"parts": [{"text": prompt}]}], "generationConfig": {"responseMimeType": "application/json", "temperature": 0.2}},
        timeout=30,
    )
    resp.raise_for_status()
    raw_text = resp.json()["candidates"][0]["content"]["parts"][0]["text"]
    raw_items = json.loads(raw_text).get("items", [])

    cand_map = {c.cluster_id: c for c in candidates}
    verified: list[PainPointItem] = []
    dropped = 0

    for row in raw_items:
        c = cand_map.get(row.get("cluster_id", ""))
        if not c:
            dropped += 1
            continue
        row["mention_count"] = c.mention_count
        row["delta_status"] = c.delta_status
        try:
            item = PainPointItem.model_validate(row)
            if not verify_quote(item.evidence_quote, c):
                dropped += 1
                continue
            verified.append(item)
        except Exception:
            dropped += 1

    verified.sort(key=lambda x: (-x.severity_score, -x.mention_count))
    return verified, dropped


def build_markdown(date_str: str, total_ingested: int, total_clusters: int, dropped: int, items: list[PainPointItem], warnings: list[str]) -> str:
    lines = [
        f"# 일상 불편 레이더 리포트 ({date_str})",
        "",
        "## 1. 핵심 변화량 (Delta TOP 3)",
    ]
    top3 = items[:3]
    if top3:
        for it in top3:
            lines.append(
                f"* **[{it.delta_status} | {it.category}] {it.problem_summary}** (언급 {it.mention_count}건, 강도 {it.severity_score}/5)\n"
                f"  * 기존 대처와 한계: {it.user_workaround}\n"
                f"  * 기회 요소: {it.opportunity_angle}\n"
                f"  * 근거: \"{it.evidence_quote}\" ([원문]({it.source_url}))"
            )
    else:
        lines.append("* 오늘 검증을 통과한 신규·급증 불편 항목이 없습니다.")

    lines.extend(["", "## 2. 주요 불편 항목 (최대 7건)"])
    main7 = items[:7]
    if main7:
        for it in main7:
            lines.append(
                f"* **[{it.delta_status} | {it.category}] {it.problem_summary}** (언급 {it.mention_count}건)\n"
                f"  * 대처/한계: {it.user_workaround} | 기회: {it.opportunity_angle}\n"
                f"  * 근거: \"{it.evidence_quote}\" ([원문]({it.source_url}))"
            )
    else:
        lines.append("* 표시할 항목이 없습니다.")

    status_label = "정상" if not warnings else f"경고 {len(warnings)}건"
    lines.extend(
        [
            "",
            "## 3. 실행 상태",
            f"* 신규 수집: {total_ingested}건 | 후보 클러스터: {total_clusters}건 | 검증 드롭: {dropped}건 | 상태: {status_label}",
        ]
    )
    for w in warnings:
        lines.append(f"* [경고] {w}")

    return "\n".join(lines) + "\n"


def publish_tistory(title: str, markdown_body: str) -> str | None:
    token = os.getenv("TISTORY_ACCESS_TOKEN", "").strip()
    blog_name = os.getenv("TISTORY_BLOG_NAME", "chaime").strip()
    visibility = os.getenv("TISTORY_VISIBILITY", "3").strip()  # "3": 발행, "2": 보호, "0": 비공개
    if not token or not blog_name:
        return None

    resp = requests.post(
        "https://www.tistory.com/apis/post/write",
        data={
            "access_token": token,
            "output": "json",
            "blogName": blog_name,
            "title": title,
            "content": markdown_body,
            "visibility": visibility,
        },
        timeout=20,
    )
    resp.raise_for_status()
    data = resp.json()
    meta = data.get("tistory", {})
    if str(meta.get("status")) != "200":
        raise RuntimeError(f"Tistory API error: {data}")
    return meta.get("url")


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    now_kst = datetime.now(ZoneInfo("Asia/Seoul"))
    date_str = now_kst.strftime("%Y-%m-%d")
    title = f"[일상 불편 리포트] {date_str}"

    sources_cfg = yaml.safe_load((root / "config/sources.yaml").read_text(encoding="utf-8"))
    filters_cfg = yaml.safe_load((root / "config/filters.yaml").read_text(encoding="utf-8"))

    (root / "state").mkdir(parents=True, exist_ok=True)
    (root / "output").mkdir(parents=True, exist_ok=True)

    db_path = root / "state/seen_items.sqlite"
    state_json = root / "state/published_clusters.json"

    conn = init_db(db_path)
    try:
        docs, ingest_errors = collect_docs(
            sources=sources_cfg.get("sources", []),
            conn=conn,
            timeout=int(sources_cfg.get("request_timeout_sec", 15)),
            retries=int(sources_cfg.get("max_retries", 3)),
            backoff=float(sources_cfg.get("backoff_base_sec", 1.5)),
        )
    finally:
        conn.close()

    cands, next_state = build_clusters(docs, filters_cfg, state_json)
    state_json.write_text(json.dumps(next_state, ensure_ascii=False, indent=2), encoding="utf-8")

    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    warnings = list(ingest_errors)
    if not api_key:
        warnings.append("GEMINI_API_KEY가 비어 있어 AI 요약을 건너뛰었습니다.")
        items, dropped = [], 0
    else:
        items, dropped = extract_items(cands, api_key)

    if len(docs) == 0:
        warnings.append("신규 수집 문서가 0건입니다.")
    if len(cands) > 0 and len(items) == 0 and api_key:
        warnings.append("후보 클러스터는 있었으나 검증 통과 항목이 0건입니다.")

    md = build_markdown(date_str, len(docs), len(cands), dropped, items, warnings)
    (root / "output/latest_result.md").write_text(md, encoding="utf-8")
    (root / "output" / f"{date_str}_report.md").write_text(md, encoding="utf-8")

    post_url = publish_tistory(title=title, markdown_body=md)
    if post_url:
        print(f"Published to Tistory: {post_url}")
    else:
        print("Skipped Tistory publish (token or blog name not set).")


if __name__ == "__main__":
    main()
