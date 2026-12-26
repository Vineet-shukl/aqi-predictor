"""Verify static deployment at a nested hosting prefix without any POST."""

import json
import mimetypes
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from playwright.sync_api import sync_playwright

from deploy.static_browser.build import ROOT, build

ORIGIN = "https://static.test/aqi-predictor/"
ARTIFACTS = Path("static-browser-artifacts")


def verify():
    ARTIFACTS.mkdir(exist_ok=True)
    fixture = json.loads((ROOT / "reports/api_example.json").read_text())["request"]
    with TemporaryDirectory() as tmp, sync_playwright() as p:
        site = Path(tmp)
        build(site)
        browser = p.chromium.launch(executable_path=os.environ.get("BROWSER_TEST_EXECUTABLE"))
        for width in (360, 390, 768, 1440):
            context = browser.new_context(viewport={"width": width, "height": 900})
            requests = []
            errors = []

            def route_request(route, requests=requests):
                req = route.request
                requests.append((req.method, req.url))
                if not req.url.startswith(ORIGIN) or req.method != "GET":
                    route.abort()
                    return
                path = req.url.removeprefix(ORIGIN) or "index.html"
                file = site / path
                if path not in {p.name for p in site.iterdir()} or not file.is_file():
                    route.fulfill(status=404, body="not found")
                    return
                route.fulfill(path=str(file), content_type=mimetypes.guess_type(file)[0])

            context.route("**/*", route_request)
            page = context.new_page()
            page.on("pageerror", lambda error, errors=errors: errors.append(str(error)))
            page.goto(ORIGIN, wait_until="networkidle")
            page.wait_for_function("!document.querySelector('#run-forecast').disabled")
            assert page.locator("#result").is_hidden()
            assert page.locator("#history-chart").is_visible()
            assert page.locator(".notice").inner_text().find("your observations are not sent") >= 0
            assert page.evaluate("document.documentElement.scrollWidth <= innerWidth"), width
            page.locator("#run-forecast").click()
            page.locator("#result").wait_for(state="visible")
            assert page.locator("#prediction").inner_text() == "63.88"
            assert page.locator("#subindex-value").inner_text() == "112.9"
            assert page.locator("#category").inner_text() == "Moderate"
            assert "64.66" in page.locator("#actual-value").inner_text()
            page.screenshot(path=ARTIFACTS / f"sample-{width}.png", full_page=True)
            page.locator("#custom-mode").click()
            page.locator("#city").select_option("Delhi")
            page.locator("#forecast-date").fill(fixture["date"])
            page.locator("#history-input").fill("date,pm25\n2019-05-26,-1")
            page.locator("#run-forecast").click()
            assert "Invalid pm25" in page.locator("#form-status").inner_text()
            columns = "date,pm25,pm10,no,no2,co,so2,o3"
            csv = [
                " , ".join(
                    str(row[key]) if row[key] is not None else "" for key in columns.split(",")
                )
                for row in fixture["history"]
            ]
            page.locator("#history-input").fill("\n".join([columns, *csv]))
            page.locator("#preview-history").click()
            assert page.locator("#history-chart").is_visible()
            # Block all requests after model load: custom inference remains functional.
            before = len(requests)
            context.set_offline(True)
            page.locator("#run-forecast").click()
            page.locator("#result").wait_for(state="visible")
            assert page.locator("#prediction").inner_text() == "63.88"
            assert page.locator("#actual-card").is_hidden()
            assert page.evaluate("document.documentElement.scrollWidth <= innerWidth"), width
            page.screenshot(path=ARTIFACTS / f"offline-custom-{width}.png", full_page=True)
            assert len(requests) == before
            assert all(method == "GET" and url.startswith(ORIGIN) for method, url in requests)
            assert not errors, errors
            context.close()
        browser.close()
    print("Static browser demo: 4 viewports, both input modes, offline prediction, zero POST PASS.")


if __name__ == "__main__":
    verify()
