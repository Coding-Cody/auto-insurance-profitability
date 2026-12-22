"""Run against the local interview preview. Screenshots stay outside version control."""

from playwright.sync_api import sync_playwright
from pathlib import Path

out = Path("outputs")
out.mkdir(exist_ok=True)
with sync_playwright() as p:
    browser = p.chromium.launch(channel="chrome", headless=True)
    page = browser.new_page(viewport={"width": 1920, "height": 1080})
    page.set_default_timeout(30000)
    for route, selector in [
        ("portfolio3", ".ins-report"),
        ("canadian1", ".ins-report"),
        ("retention10", ".js-plotly-plot"),
        ("market9", ".js-plotly-plot"),
        ("model7", ".ins-report"),
        ("customer8", ".ins-report"),
        ("executive", ".js-plotly-plot"),
    ]:
        page.goto("http://127.0.0.1:8546/" + route)
        page.locator(selector).first.wait_for()
        if route == "canadian1":
            page.get_by_role("tab", name="Vehicle risk").click()
            page.get_by_text("Theft index by model year").first.wait_for()
        if route == "retention10":
            page.get_by_text(
                "Break-even uplift", exact=True
            ).first.scroll_into_view_if_needed()
            page.locator(".js-plotly-plot").nth(3).wait_for()
            page.locator('.js-plotly-plot').nth(3).get_by_text('€800',exact=True).first.wait_for()
        page.wait_for_timeout(1100)
        assert not page.locator("[data-testid=stException]").count()
        for width in [1920, 1366, 390]:
            page.set_viewport_size({"width": width, "height": 980})
            page.wait_for_timeout(350)
            bad = page.locator(".scrollbox").evaluate_all(
                "(xs)=>xs.filter(x=>x.clientWidth && x.scrollWidth>x.clientWidth+1).map(x=>[x.clientWidth,x.scrollWidth,x.innerText.slice(0,55)])"
            )
            print(route, width, bad, flush=True)
            assert not bad
            if route == "portfolio3" and width in (1920, 390):
                page.locator(".ins-report").first.screenshot(
                    path=out / f"portfolio{width}.png"
                )
            if width == 1920 and route in ("retention10", "canadian1", "market9", "executive"):
                n = {"retention10": 3, "canadian1": 2, "market9": 0, "executive": 1}[route]
                page.locator("[data-testid=stPlotlyChart]").nth(n).screenshot(
                    path=out / f"{route}plot.png"
                )
        page.set_viewport_size({"width": 1920, "height": 1080})
    browser.close()
