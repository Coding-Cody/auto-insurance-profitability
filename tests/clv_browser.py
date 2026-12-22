"""Run against an active local review instance on port 8547."""

from playwright.sync_api import sync_playwright
from pathlib import Path

out = Path("outputs")
out.mkdir(exist_ok=True)
with sync_playwright() as p:
    browser = p.chromium.launch(channel="chrome", headless=True)
    page = browser.new_page(viewport={"width": 1536, "height": 1040})
    page.goto("http://127.0.0.1:8547/customer8")
    page.get_by_text("CLV Accuracy · Check the first year", exact=False).first.click(
        timeout=45000
    )
    page.get_by_text("Individual prioritization", exact=True).first.wait_for(
        timeout=45000
    )
    page.wait_for_timeout(950)
    assert "clv-accuracy" in page.url
    print(page.locator('[data-testid="stMain"]').inner_text()[:1000], flush=True)
    page.screenshot(path=out / "clv_top.png")
    page.get_by_text(
        "2 · Which decision can the model support?", exact=True
    ).first.evaluate("(e)=>e.scrollIntoView({block:'start'})")
    page.evaluate("document.querySelector('[data-testid=stMain]').scrollTop-=85")
    page.wait_for_timeout(650)
    page.screenshot(path=out / "clv_scores.png")
    page.get_by_text("Individual prioritization", exact=True).first.click()
    page.get_by_text("Portfolio mean", exact=True).first.click()
    page.get_by_text("70.2 / 100", exact=True).wait_for()
    for w in [1920, 1366, 390]:
        page.set_viewport_size({"width": w, "height": 980})
        page.wait_for_timeout(600)
        assert not page.locator("[data-testid=stException]").count()
        assert not page.locator(".scrollbox").evaluate_all(
            "(xs)=>xs.some(x=>x.clientWidth && x.scrollWidth>x.clientWidth+1)"
        )
        print(w, "passed", flush=True)
    browser.close()
