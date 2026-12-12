from __future__ import annotations

import threading
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from functools import partial

import pytest
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
SITE = ROOT / "site"


@pytest.fixture
def site_url():
    handler = partial(SimpleHTTPRequestHandler, directory=str(SITE))
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}"
    finally:
        server.shutdown()
        thread.join(timeout=5)
        server.server_close()


def test_site_loads_data_and_primary_demo_controls_work(site_url):
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch()
        page = browser.new_page()
        page_errors = []
        page.on("pageerror", lambda error: page_errors.append(str(error)))

        response = page.goto(site_url, wait_until="networkidle")
        assert response is not None and response.status == 200
        page.wait_for_function(
            "() => document.querySelectorAll('#d-rep option').length >= 2"
        )
        page.wait_for_function(
            "() => document.querySelectorAll('#d-outlet option').length >= 1"
        )
        assert page.locator("#facts").inner_text().strip()
        assert page.locator("#verdict").inner_text().strip()

        reps = page.locator("#d-rep option").evaluate_all(
            "(options) => options.map((option) => option.value)"
        )
        assert len(reps) >= 2
        expected_outlets = page.request.get(
            f"{site_url}/data/rep/{reps[1]}.json"
        ).json()
        page.locator("#d-rep").select_option(reps[1])
        page.wait_for_function(
            "(count) => document.querySelectorAll('#d-outlet option').length === count",
            arg=len(expected_outlets),
        )
        if page.locator("#d-outlet option").count() > 1:
            page.locator("#d-outlet").select_option(index=1)
        if page.locator("#d-sku option").count() > 1:
            page.locator("#d-sku").select_option(index=1)
        zero_chart = page.evaluate("""() => {
            const target = document.createElement('div');
            target.id = 'zero-chart';
            document.body.append(target);
            bars('#zero-chart', [{label: 'Zero', series: [{value: 0, text: '0'}]}]);
            const width = target.querySelector('.bar i').style.width;
            bars('#zero-chart', []);
            return {width, emptyBars: target.querySelectorAll(".bar-row").length, shell: !!target.querySelector(".bars")};
        }""")
        assert zero_chart == {"width": "0%", "emptyBars": 0, "shell": True}
        scatter_edge_cases = page.evaluate("""() => {
            const original = data.scatter;
            const inspect = () => {
                scatter();
                const svg = document.querySelector('#scatter svg');
                return svg ? [...svg.querySelectorAll('*')].every((node) =>
                    [...node.attributes].every((attr) => !attr.value.includes('NaN') && !attr.value.includes('Infinity'))
                ) : false;
            };
            data.scatter = [[0, 0]];
            const allZero = inspect();
            data.scatter = [];
            const empty = inspect();
            data.scatter = original;
            scatter();
            return {allZero, empty};
        }""")
        assert scatter_edge_cases == {"allZero": True, "empty": True}
        assert not page_errors, f"Browser runtime errors: {page_errors}"
        browser.close()


def test_site_shows_readable_error_when_summary_json_is_unavailable(site_url):
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch()
        page = browser.new_page()
        page.route(
            "**/data/summary.json",
            lambda route: route.fulfill(status=503, body="temporarily unavailable"),
        )
        page.goto(site_url, wait_until="domcontentloaded")
        page.wait_for_function(
            "() => document.querySelector('#verdict').textContent.includes('Не удалось загрузить данные')"
        )
        assert "summary.json" in page.locator("#verdict").inner_text()
        browser.close()



def test_invalid_url_fragment_does_not_break_site_startup(site_url):
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch()
        page = browser.new_page()
        page_errors = []
        page.on("pageerror", lambda error: page_errors.append(str(error)))
        response = page.goto(f"{site_url}/#1", wait_until="networkidle")
        assert response is not None and response.status == 200
        page.wait_for_selector("#verdict .big")
        assert "Не удалось загрузить данные" not in page.locator("#verdict").inner_text()
        assert not page_errors
        browser.close()
