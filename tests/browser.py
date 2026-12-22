from playwright.sync_api import sync_playwright
from pathlib import Path

with sync_playwright() as pw:
    browser = pw.chromium.launch(channel="chrome", headless=True)
    page = browser.new_page(viewport={"width": 1512, "height": 1020})
    page.goto("http://127.0.0.1:8541")
    page.wait_for_selector(".hero, [data-testid=stException]")
    page.wait_for_selector("[data-testid=stPlotlyChart] .main-svg")
    page.wait_for_timeout(1600)
    print(page.locator("body").inner_text()[:950], flush=True)
    page.screenshot(path="docs/desktop.png")
    page.goto("http://127.0.0.1:8541/executive")
    page.get_by_text("Value at risk", exact=True).first.wait_for()
    page.evaluate("document.querySelector('[data-testid=stMain]').scrollTop=850")
    page.wait_for_timeout(1800)
    page.screenshot(path="docs/charts.png")
    import sys

    links = page.locator('[data-testid="stSidebar"] a').evaluate_all(
        "(xs)=>xs.map(x=>x.href)"
    )
    for a in ([] if "--screens" in sys.argv else set(links)):
        page.goto(a)
        page.wait_for_selector("[data-testid=stMain] h1, [data-testid=stException]")
        page.wait_for_timeout(1750)
        print(
            a, page.locator("[data-testid=stException]").all_inner_texts(), flush=True
        )
        assert page.locator("[data-testid=stException]").count() == 0
    page.goto("http://127.0.0.1:8541")
    page.set_viewport_size({"width": 390, "height": 844})
    page.reload()
    page.wait_for_selector(".hero")
    page.wait_for_timeout(1500)
    page.screenshot(path="docs/mobile.png")
    print("mobile width", page.evaluate("document.body.scrollWidth"))
    browser.close()
