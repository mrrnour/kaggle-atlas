"""User 2026-12-23 ("both options for the user, for the public page the same as the original
atlas"): on the public page the browser asks the LLM itself (Claude with the visitor's own key,
or the visitor's own Ollama). The prompt and the check of its answer must be the app's
(kaggle_atlas.describe), so the page's JS is held to the Python here."""

from __future__ import annotations

import json
import shutil
import subprocess

import pytest

from kaggle_atlas import describe, insights, settings

LOCAL = "http://127.0.0.1:8765/"  # make page's address (kaggle_atlas.local_page)
TABLE = [{"group": g, "name": n} for g, n in (
    ("task", "binary classification"), ("task", "regression"), ("domain", "finance"),
    ("imbalance", "imbalanced"), ("metric", "AUC"), ("ml_algorithm", "gradient boosting"),
    ("ml_algorithm", "neural network"), ("validation", "stratified k-fold"),
    ("feature_engineering", "target encoding"))]  # fmt: skip
TEXT = "  predict which bank customers will churn {tags}; imbalanced, scored by AUC  "
ANSWER = {"readings": [
    {"title": "Churn", "why": "a rare positive class",
     "filter": [{"group": "task", "name": "binary classification"},
                {"group": "imbalance", "name": "imbalanced"},
                {"group": "task", "name": "binary classification"},  # twice: kept once
                {"group": "task", "name": "ranking"},  # not on the list: dropped
                {"group": "ml_algorithm", "name": "gradient boosting"}],  # a method: dropped
     "methods": [{"group": "ml_algorithm", "name": "gradient boosting"},
                 {"group": "metric", "name": "AUC"}]},  # a problem class: dropped
    {"title": "No filter", "why": "only methods",
     "filter": [], "methods": [{"group": "validation", "name": "stratified k-fold"}]},
    {"title": "Fraud", "why": "anomaly", "filter": [{"group": "domain", "name": "finance"}],
     "methods": []},
    {"title": "a", "why": "b", "filter": [{"group": "task", "name": "regression"}], "methods": []},
    {"title": "fifth", "why": "past READINGS",
     "filter": [{"group": "task", "name": "regression"}], "methods": []}]}  # fmt: skip


def _page_js() -> str:
    page = insights.page_template(public=True)
    start = page.index("/* --- the LLM in the browser: start --- */")
    return page[start:page.index("/* --- the LLM in the browser: end --- */", start)]


def _node(code: str) -> object:
    done = subprocess.run(["node", "-"], input=code, capture_output=True, text=True, check=False)
    assert done.returncode == 0, done.stderr[-2000:]
    return json.loads(done.stdout)


def test_the_public_page_carries_the_app_s_prompt_schema_and_models() -> None:
    data = describe.browser(settings.CLAUDE, settings.CLAUDE_PRICES)
    assert data["prompt"] == describe.PROMPT and data["schema"] == describe.SCHEMA
    assert data["problem"] == list(describe.PROBLEM) and data["readings"] == describe.READINGS
    assert list(data["claude"]) == list(settings.CLAUDE)
    assert set(data["prices"]) == set(settings.CLAUDE)  # a price for every model listed
    assert data["default"] == "claude-haiku-5-5"  # Settings' recommended Describe model


@pytest.mark.skipif(not shutil.which("node"), reason="needs node")
def test_the_browser_asks_the_same_prompt_and_keeps_the_same_tags_as_the_app() -> None:
    data = describe.browser(settings.CLAUDE, settings.CLAUDE_PRICES)
    got = _node(f"const D = {{describe_llm: {json.dumps(data)}}};\n" + _page_js() + f"""
console.log(JSON.stringify({{prompt: dlPrompt({json.dumps(TEXT)}, {json.dumps(TABLE)}),
  checked: dlChecked({json.dumps(ANSWER)}, {json.dumps(TABLE)}, "llm:test")}}));""")
    assert isinstance(got, dict)
    assert got["prompt"] == describe.prompt(TEXT, TABLE)
    readings, dropped = describe.checked_readings(ANSWER, TABLE, "llm:test")
    assert got["checked"] == {"readings": readings, "dropped": dropped}


@pytest.fixture(scope="module")
def public_page(request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory):
    """The fixture database's public page, drawn by the current template, with an answer for the
    mocked LLMs: one reading on the tag list, one off it. The public copy has no such database
    (its conftest builds none): there the browser test skips, the two above still run."""
    import sqlite3

    pytest.importorskip("playwright.sync_api")
    try:
        recommender_db = request.getfixturevalue("recommender_db")
    except pytest.FixtureLookupError:
        pytest.skip("no full fixture database (the public copy)")
    if not insights.VENDOR.exists():
        pytest.skip("no vendored ECharts (python -m kaggle_atlas insights fetches it once)")
    with sqlite3.connect(recommender_db) as con:
        data = insights.gather(con, public=True)
    data["describe_llm"] = describe.browser()
    task = next(t["name"] for t in data["describe"] if t["group"] == "task")
    answer = {"readings": [
        {"title": "Churn", "why": "a binary target", "filter": [{"group": "task", "name": task}], "methods": []},
        {"title": "Off the list", "why": "x", "filter": [{"group": "task", "name": "no such tag"}], "methods": []}]}  # fmt: skip
    page = tmp_path_factory.mktemp("public-llm") / "insights.public.html"
    page.write_text(insights.render(data, insights.echarts(), True), encoding="utf-8")
    return page, json.dumps(answer), task


@pytest.mark.parametrize("pick", [
    {"engine": "claude", "model": "claude-sonnet-5-5", "key": "sk-ant-test"},
    {"engine": "ollama", "model": "qwen3:8b", "url": "http://localhost:11434"}])  # fmt: skip
def test_the_public_page_asks_the_visitor_s_llm_and_applies_its_reading(public_page, pick) -> None:
    """Without the app: the request goes to the visitor's Claude (their key, the browser header,
    the app's request) or their Ollama (the app's /api/chat body), never elsewhere; the reading
    on the tag list is applied, the one off it dropped."""
    from playwright.sync_api import sync_playwright

    page_file, answer, task = public_page
    sent: list[dict] = []
    elsewhere: list[str] = []

    def llm(route) -> None:
        req = route.request
        allow = {"access-control-allow-origin": "*", "access-control-allow-headers": "*"}
        if req.method == "OPTIONS":
            route.fulfill(status=204, headers=allow)
            return
        sent.append({"url": req.url, "headers": req.headers, "body": json.loads(req.post_data or "{}")})
        if req.url.endswith("/count_tokens"):
            body: dict = {"input_tokens": 3000}
        elif req.url.endswith("/messages"):
            body = {"content": [{"type": "text", "text": answer}], "stop_reason": "end_turn"}
        else:
            body = {"message": {"content": answer}}
        route.fulfill(json=body, headers=allow)

    def route_all(route) -> None:
        url = route.request.url
        if url.startswith(("https://api.anthropic.com/", "http://localhost:11434/")):
            llm(route)
        elif url.startswith(LOCAL):  # the page as make page serves it
            route.fulfill(path=page_file.parent / url[len(LOCAL):].split("#")[0].split("?")[0])
        elif url.startswith("http"):
            elsewhere.append(url)
            route.abort()
        else:
            route.continue_()

    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page()
        page.route("**/*", route_all)
        dialogs: list[str] = []
        page.on("dialog", lambda d: (dialogs.append(d.message), d.accept()))
        page.goto(LOCAL + page_file.name + "#overview")
        stored = {k: v for k, v in pick.items() if k != "key"}
        if "key" in pick:  # a key saved by an older page: dropped, never sent
            stored["key"] = "sk-ant-old"
        page.evaluate("p => localStorage.setItem('insights-llm', JSON.stringify(p))", stored)
        page.reload()
        if "key" in pick:  # user 2026-12-26: the key comes from a file the visitor picks
            page.click("#gear")
            page.set_input_files("#st-llm-keyfile", files=[{
                "name": "claude.key", "mimeType": "text/plain",
                "buffer": (pick["key"] + "\n").encode()}])
            page.wait_for_function("document.querySelector('#settings').textContent"
                                   ".includes('claude.key')")
            kept = page.evaluate("() => localStorage.getItem('insights-llm')")
            page.keyboard.press("Escape")
        page.fill("#ds-text", "predict which bank customers will churn")
        page.click("#ds-go")
        page.wait_for_selector(".ds-readings .dread", timeout=15000)
        said, readings = page.inner_text(".ds-llm"), page.inner_text(".ds-readings")
        page.evaluate("() => localStorage.clear()")
        browser.close()

    assert not elsewhere  # no app, no other site
    assert "Churn" in readings and "Off the list" not in readings and task in readings
    assert "1 tag not on the tag list left out" in said or "tags not on the tag list" in said
    asked = sent[-1]
    assert asked["body"]["messages"][0]["content"].startswith("You are an expert Kaggle grandmaster")
    if pick["engine"] == "claude":
        assert [s["url"].rsplit("/", 1)[-1] for s in sent] == ["count_tokens", "messages"]
        assert asked["headers"]["x-api-key"] == "sk-ant-test"
        assert "sk-ant" not in kept  # neither the old key nor the file's is stored
        assert asked["headers"]["anthropic-dangerous-direct-browser-access"] == "true"
        assert asked["body"]["model"] == "claude-sonnet-5-5"
        assert asked["body"]["output_config"]["format"]["schema"] == describe.SCHEMA
        assert len(dialogs) == 1 and "billed to your API key" in dialogs[0]
    else:
        assert asked["url"] == "http://localhost:11434/api/chat" and not dialogs
        body = asked["body"]
        assert body["format"] == describe.SCHEMA and body["think"] is False  # qwen3: no thinking
        assert body["options"]["num_ctx"] == describe.OLLAMA_CTX and body["stream"] is False


def test_the_demo_reads_by_rules_alone_and_says_the_llm_does_not_work_there(public_page) -> None:
    """User 2026-12-26 ("keep only the rules; make it clear the LLM does not work in the demo"):
    a visitor would not trust a page they don't know with an API key or their Ollama. Off this
    computer (the demo on github.io; here the page opened from disk) the page asks no LLM, shows
    no LLM in Settings, and says so where the words are typed; make page keeps the LLM options."""
    from playwright.sync_api import sync_playwright

    page_file, _, _ = public_page
    asked: list[str] = []

    def route_all(route) -> None:
        if route.request.url.startswith("http"):
            asked.append(route.request.url)
            route.abort()
        else:
            route.continue_()

    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page()
        page.route("**/*", route_all)
        page.goto(page_file.resolve().as_uri() + "#overview")
        page.evaluate("localStorage.setItem('insights-llm', JSON.stringify("
                      "{engine: 'ollama', model: 'qwen3:8b'}))")  # picked on make page
        page.reload()
        page.fill("#ds-text", "predict which bank customers will churn; tabular, scored by AUC")
        page.click("#ds-go")
        page.wait_for_selector("#ds-cost .ds-demo")
        note = page.inner_text("#ds-cost")
        page.click("#gear")
        settings = page.inner_text("#settings")
        browser.close()

    assert not asked  # no LLM, no other site
    assert note.startswith("Rules only in this demo.")
    assert "LLM reading (Claude or Ollama) does not work here" in note and "make page" in note
    assert "Describe the problem" not in settings and "API key" not in settings


def test_the_star_link_keeps_its_address_after_the_page_routes(public_page) -> None:
    """User 2026-12-23: the router set every header tab's href from its view, and the star link
    (no view) became "#undefined" on the live page."""
    from playwright.sync_api import sync_playwright

    page_file, _, _ = public_page
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page()
        page.route("**/*", lambda r: r.abort() if r.request.url.startswith("http") else r.continue_())
        page.goto(page_file.resolve().as_uri() + "#overview")
        page.wait_for_function("document.querySelector('a.ab-tab').getAttribute('href') === '#about'")
        page.goto(page_file.resolve().as_uri() + "#about")
        href = page.locator("a.gh-star").get_attribute("href")
        browser.close()
    assert href == "https://github.com/mrrnour/kaggle-atlas"
