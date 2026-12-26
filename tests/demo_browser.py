"""Real Chromium fixture for the historical demo, using only the local model."""

import json
from pathlib import Path

from fastapi.testclient import TestClient
from playwright.sync_api import sync_playwright

from app.main import app

ROOT = Path(__file__).resolve().parents[1]
ORIGIN = "http://aqi.test"
ARTIFACTS = Path("demo-artifacts")


def verify_demo():
    ARTIFACTS.mkdir(exist_ok=True)
    client = TestClient(app)
    expected = json.loads((ROOT / "reports" / "api_example.json").read_text())
    with sync_playwright() as p:
        browser = p.chromium.launch()
        try:
            for width in (360, 390, 768, 1440):
                context = browser.new_context(viewport={"width": width, "height": 900})
                unexpected = []
                posts = []
                errors = []

                def route_request(route, unexpected=unexpected, posts=posts):
                    request = route.request
                    if not request.url.startswith(ORIGIN + "/"):
                        unexpected.append(request.url)
                        route.abort()
                        return
                    path = request.url.removeprefix(ORIGIN)
                    if request.method == "POST":
                        posts.append(path)
                    response = client.request(
                        request.method,
                        path,
                        content=request.post_data,
                        headers={"content-type": request.headers.get("content-type", "")},
                    )
                    route.fulfill(
                        status=response.status_code,
                        body=response.content,
                        headers=dict(response.headers),
                    )

                context.route("**/*", route_request)
                page = context.new_page()
                page.on("pageerror", lambda error, errors=errors: errors.append(str(error)))
                page.goto(ORIGIN + "/", wait_until="networkidle")
                page.locator("#run-forecast").wait_for(state="visible")
                page.wait_for_function("!document.getElementById('run-forecast').disabled")
                assert posts == [], "Do not run inference automatically on page load."
                assert page.locator("#city").input_value() == expected["request"]["city"]
                assert page.locator("#forecast-date").input_value() == expected["request"]["date"]
                assert page.locator("#result").is_hidden()
                assert page.locator("#history-chart").is_visible()
                assert page.evaluate("document.documentElement.scrollWidth <= innerWidth"), width
                page.screenshot(path=ARTIFACTS / f"ready-{width}.png", full_page=True)

                page.locator("#run-forecast").click()
                page.locator("#result").wait_for(state="visible")
                assert page.locator("#prediction").inner_text() == "63.88"
                assert page.locator("#category").inner_text() == "Moderate"
                assert "64.66" in page.locator("#actual-value").inner_text()
                assert posts == ["/predict"]
                page.screenshot(path=ARTIFACTS / f"result-{width}.png", full_page=True)

                page.locator("#custom-mode").click()
                assert page.locator("#actual-card").is_hidden()
                assert page.locator("#result").is_hidden()
                assert page.locator("#city").input_value() == ""
                page.locator("#city").select_option("Delhi")
                page.locator("#forecast-date").fill(expected["request"]["date"])
                # An invalid PM2.5 value must not reach the model.
                page.locator("#history-input").fill("date,pm25\n2019-05-26,-1")
                page.locator("#run-forecast").click()
                assert "Invalid pm25" in page.locator("#form-status").inner_text()
                assert posts == ["/predict"]
                # The same historical input in custom mode may predict, but
                # must not claim the example's measured actual value.
                header = "date,pm25,pm10,no,no2,co,so2,o3"
                keys = header.split(",")
                rows = [
                    ",".join(str(day[key]) if day[key] is not None else "" for key in keys)
                    for day in expected["request"]["history"]
                ]
                page.locator("#history-input").fill("\n".join([header, *rows]))
                page.locator("#preview-history").click()
                assert page.locator("#history-chart").is_visible()
                page.locator("#run-forecast").click()
                page.locator("#result").wait_for(state="visible")
                assert page.locator("#prediction").inner_text() == "63.88"
                assert page.locator("#actual-card").is_hidden()
                assert posts == ["/predict", "/predict"]
                assert page.evaluate("document.documentElement.scrollWidth <= innerWidth"), width
                page.screenshot(path=ARTIFACTS / f"custom-{width}.png", full_page=True)
                assert not unexpected, unexpected
                assert not errors, errors
                context.close()
        finally:
            browser.close()


if __name__ == "__main__":
    verify_demo()
    print(
        "Historical demo: all four viewport sizes, local model, sample and custom validation PASS."
    )
