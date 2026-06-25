"""
网络工具 — 让 agent 能够搜索和获取网页内容。

3 个工具:
  web_search      — Bing 搜索（无需 API key）
  web_fetch       — 获取单个网页并提取可读文本
  web_fetch_batch — 批量获取多个 URL，用于交叉验证

用法:
    from tools.web_tools import WebSearchTool, WebFetchTool, WebFetchBatchTool
"""

import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from urllib.parse import urlparse

import requests
from bs4 import BeautifulSoup

from .registry import BaseTool


# ── 公共辅助 ──────────────────────────────────────────

_USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/125.0.0.0 Safari/537.36"
)

_TIMEOUT = 15  # 请求超时秒数
_FETCH_MAX_CHARS = 4000  # 单页最大返回字符数
_BATCH_TOTAL_MAX = 12000  # 批量抓取总计最大字符数


def _safe_text(text: str, max_len: int = 6000) -> str:
    """滤掉 GBK 终端无法打印的 Unicode 字符，并截断到 max_len"""
    # 只保留 ASCII + 常用中文 + 常见标点，丢掉 emoji / 特殊空格 / 零宽字符
    cleaned = re.sub(r"[^ -~一-鿿　-〿＀-￯]", "", text)
    return cleaned[:max_len]


def _safe_get(url: str, timeout: int = _TIMEOUT) -> requests.Response | None:
    """发送 GET 请求，失败返回 None"""
    try:
        resp = requests.get(
            url,
            headers={"User-Agent": _USER_AGENT},
            timeout=timeout,
            allow_redirects=True,
        )
        resp.raise_for_status()
        return resp
    except Exception:
        return None


def _clean_text(html_content: str) -> str:
    """从 HTML 中提取纯文本，去重空白"""
    soup = BeautifulSoup(html_content, "html.parser")
    # 移除脚本和样式
    for tag in soup(["script", "style", "nav", "footer", "header"]):
        tag.decompose()
    text = soup.get_text(separator="\n")
    # 合并连续空行，限制总长度
    lines = [ln.strip() for ln in text.splitlines()]
    cleaned = "\n".join(ln for ln in lines if ln)
    return _safe_text(cleaned, max_len=_FETCH_MAX_CHARS)


# ── 工具实现 ──────────────────────────────────────────

class WebSearchTool(BaseTool):
    name = "web_search"
    description = (
        "在网络上搜索信息，返回结果标题、摘要和链接。"
        "适用场景：查找最新资讯、技术资料、API 文档等。"
    )

    parameters = {
        "query": {
            "type": "string",
            "description": "搜索关键词（中英文均可）",
            "required": True,
        },
        "max_results": {
            "type": "integer",
            "description": "最多返回多少条结果，默认 8，最大 15",
        },
    }

    def execute(self, query: str, max_results: int = 8) -> str:
        max_results = min(max(max_results, 1), 15)

        # 使用 Bing 搜索（在中国大陆也可访问，不需要 API key）
        try:
            resp = requests.get(
                "https://www.bing.com/search",
                params={
                    "q": query,
                    "setmkt": "zh-CN",
                    "count": max_results,
                },
                headers={
                    "User-Agent": _USER_AGENT,
                    "Accept": "text/html,application/xhtml+xml",
                    "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.8",
                },
                timeout=_TIMEOUT,
            )
            resp.raise_for_status()
        except Exception as e:
            return f"[搜索失败] 无法连接搜索服务: {e}"

        soup = BeautifulSoup(resp.text, "html.parser")
        results = []

        # 只取 ol#b_results 直接子元素中的 li.b_algo，避免抓到侧边栏/广告
        for item in soup.select("ol#b_results > li.b_algo"):
            if len(results) >= max_results:
                break

            # 标题：h2 下的 a 标签
            title_el = item.select_one("h2 a")
            title = title_el.get_text(strip=True) if title_el else ""

            # 链接：先取 h2 a 的 href，没有则用 cite
            link = ""
            if title_el and title_el.get("href"):
                link = title_el["href"]
            if not link:
                cite_el = item.select_one("cite")
                if cite_el:
                    link = cite_el.get_text(strip=True)

            # 摘要
            snippet = ""
            for sel in (".b_lineclamp2", ".b_caption p", "p"):
                el = item.select_one(sel)
                if el and el.get_text(strip=True):
                    snippet = el.get_text(strip=True)
                    break

            if not title:
                continue

            results.append({"title": title, "snippet": snippet, "link": link})

        if not results:
            return f"未找到与 '{query}' 相关的搜索结果（可能被 Bing 验证页面拦截，请稍后重试）。"

        lines = [f"=== '{query}' 的搜索结果（{len(results)} 条）==="]
        for i, r in enumerate(results, 1):
            # 用 _safe_text 过滤标题和摘要中的特殊字符
            title = _safe_text(r["title"], max_len=120)
            snippet = _safe_text(r["snippet"], max_len=200)
            lines.append(f"\n{i}. {title}")
            if snippet:
                lines.append(f"   {snippet}")
            if r["link"]:
                lines.append(f"   >> {r['link']}")

        return "\n".join(lines)


class WebFetchTool(BaseTool):
    name = "web_fetch"
    description = (
        "获取指定 URL 的网页内容，提取纯文本返回。"
        "适用场景：打开搜索结果中的链接、阅读文档页面等。"
    )

    parameters = {
        "url": {
            "type": "string",
            "description": "要获取的网页 URL（必须以 http:// 或 https:// 开头）",
            "required": True,
        },
    }

    def execute(self, url: str) -> str:
        # 安全检查：只允许 http/https
        scheme = urlparse(url).scheme
        if scheme not in ("http", "https"):
            return f"[错误] 不支持的协议: {scheme}。只允许 http/https。"
        if not url.startswith("http"):
            url = "https://" + url

        resp = _safe_get(url)
        if resp is None:
            return f"[错误] 无法获取 {url} — 请确认链接有效。"

        content_type = resp.headers.get("Content-Type", "")
        if "text/html" not in content_type and "text/plain" not in content_type:
            return (
                f"[提示] {url} 不是文本页面 (Content-Type: {content_type})。"
                f"\n如需查看，请在浏览器中打开。"
            )

        try:
            body = resp.text
        except Exception:
            return f"[错误] 无法解码 {url} 的内容。"

        text = _clean_text(body)
        domain = urlparse(url).netloc
        header = f"=== {domain} ===\n"
        return header + text


class WebFetchBatchTool(BaseTool):
    name = "web_fetch_batch"
    description = (
        "批量获取多个 URL 的网页内容，并行抓取后返回合并结果。"
        "搜索后必须使用此工具打开前 2-3 条链接，读完整内容后再回答用户。"
        "不要只依赖搜索摘要 —— 摘要经常不准确或不完整。"
    )

    parameters = {
        "urls": {
            "type": "array",
            "description": "要获取的 URL 列表，建议 2-4 个",
            "required": True,
            "items": {"type": "string"},
        },
    }

    def execute(self, urls: list[str]) -> str:
        if not urls:
            return "[错误] 请提供至少一个 URL。"

        # 安全检查所有 URL
        clean_urls = []
        for u in urls[:6]:  # 最多 6 个
            scheme = urlparse(str(u)).scheme
            if scheme not in ("http", "https"):
                continue
            if not str(u).startswith("http"):
                u = "https://" + str(u)
            clean_urls.append(str(u))

        if not clean_urls:
            return "[错误] 没有有效的 URL。"

        # 并行抓取
        results = {}
        with ThreadPoolExecutor(max_workers=min(len(clean_urls), 4)) as executor:
            futures = {executor.submit(_safe_get, u): u for u in clean_urls}
            for future in as_completed(futures):
                url = futures[future]
                try:
                    resp = future.result()
                    if resp is None:
                        results[url] = "[抓取失败]"
                    else:
                        results[url] = _clean_text(resp.text)
                except Exception:
                    results[url] = "[抓取失败]"

        # 组装输出
        lines = [f"=== 批量抓取 {len(clean_urls)} 个页面 ==="]
        total_chars = 0

        for i, url in enumerate(clean_urls, 1):
            domain = urlparse(url).netloc
            content = results.get(url, "[未处理]")
            # 限制单页长度，也限制总长度
            per_page_budget = min(_FETCH_MAX_CHARS, _BATCH_TOTAL_MAX - total_chars)
            if per_page_budget <= 0:
                lines.append(f"\n[{i}] {domain} — 已达到总长度限制，跳过")
                continue
            if len(content) > per_page_budget:
                content = content[:per_page_budget] + "\n...[截断]"

            lines.append(f"\n── [{i}] {domain} ──")
            lines.append(f"    URL: {url}")
            lines.append(content)
            total_chars += len(content)

        return "\n".join(lines)


# ── 工厂函数 ──────────────────────────────────────────

def create_web_tools() -> list[BaseTool]:
    """创建全套网络工具"""
    return [
        WebSearchTool(),
        WebFetchTool(),
        WebFetchBatchTool(),
    ]
