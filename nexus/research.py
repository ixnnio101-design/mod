from __future__ import annotations

import ipaddress
import socket
from urllib.parse import urljoin, urlparse

import requests
from bs4 import BeautifulSoup
from ddgs import DDGS

from nexus.knowledge import KnowledgeBase

USER_AGENT = "NEXUSResearch/0.1 (local personal knowledge tool)"
MAX_PAGE_BYTES = 1_500_000


def validate_public_url(url: str) -> str:
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise ValueError("Разрешены только обычные HTTP/HTTPS страницы.")
    if parsed.username or parsed.password:
        raise ValueError("URL с учётными данными запрещён.")
    host = parsed.hostname.lower()
    if host in {"localhost", "localhost.localdomain"} or host.endswith(".local"):
        raise ValueError("Локальные адреса запрещены.")
    try:
        addresses = {item[4][0] for item in socket.getaddrinfo(host, parsed.port or (443 if parsed.scheme == "https" else 80))}
    except OSError as exc:
        raise ValueError("Не удалось разрешить домен.") from exc
    for address in addresses:
        ip = ipaddress.ip_address(address)
        if not ip.is_global:
            raise ValueError("Доступ к локальным и непубличным сетям запрещён.")
    return url


def fetch_page(url: str) -> tuple[str, str] | None:
    current = validate_public_url(url)
    session = requests.Session()
    session.headers.update({"User-Agent": USER_AGENT, "Accept": "text/html,text/plain;q=0.9"})
    try:
        for _ in range(4):
            response = session.get(current, timeout=(5, 12), allow_redirects=False, stream=True)
            try:
                if response.is_redirect:
                    target = response.headers.get("Location")
                    if not target:
                        return None
                    current = validate_public_url(urljoin(current, target))
                    continue
                response.raise_for_status()
                content_type = response.headers.get("Content-Type", "").lower()
                if "text/html" not in content_type and "text/plain" not in content_type:
                    return None
                data = bytearray()
                for block in response.iter_content(65536):
                    data.extend(block)
                    if len(data) > MAX_PAGE_BYTES:
                        break
                encoding = response.encoding or "utf-8"
                raw = bytes(data).decode(encoding, errors="replace")
                if "text/plain" in content_type:
                    return response.url, raw[:30000]
                soup = BeautifulSoup(raw, "html.parser")
                for element in soup(["script", "style", "noscript", "svg", "nav", "footer", "header", "form"]):
                    element.decompose()
                title = soup.title.get_text(" ", strip=True) if soup.title else urlparse(response.url).netloc
                main = soup.find("main") or soup.find("article") or soup.body or soup
                text = main.get_text(" ", strip=True)
                return title[:300], text[:30000]
            finally:
                response.close()
        return None
    finally:
        session.close()


def research_topic(query: str, knowledge: KnowledgeBase, max_results: int = 5) -> dict:
    query = query.strip()
    if not query or len(query) > 400:
        raise ValueError("Тема должна содержать от 1 до 400 символов.")
    search_results = list(DDGS().text(query, max_results=max(1, min(max_results, 8))))
    saved, skipped, sources = 0, 0, []
    seen = set()
    for item in search_results:
        url = item.get("href") or item.get("url")
        if not url or url in seen:
            continue
        seen.add(url)
        title = str(item.get("title") or url)[:300]
        snippet = str(item.get("body") or item.get("snippet") or "")[:2000]
        try:
            page = fetch_page(url)
            if page:
                page_title, content = page
                title = page_title or title
                added = knowledge.add_document(url, title, content)
                saved += added
                sources.append({"title": title, "url": url, "excerpt": content[:420], "chunks_added": added})
            elif snippet:
                saved += knowledge.add_document(url, title, snippet)
                sources.append({"title": title, "url": url, "excerpt": snippet, "chunks_added": 1})
            else:
                skipped += 1
        except Exception:
            skipped += 1
    return {
        "query": query,
        "results_found": len(search_results),
        "sources_saved": len(sources),
        "chunks_added": saved,
        "skipped": skipped,
        "sources": sources,
        "knowledge": knowledge.stats(),
    }
