"""Follow the links used in a live interview in a running local app."""

from playwright.sync_api import sync_playwright
from pathlib import Path
import sys

base = "http://127.0.0.1:" + (sys.argv[1] if len(sys.argv) > 1 else "8548")
out = Path("outputs")
out.mkdir(exist_ok=True)
with sync_playwright() as pw:
    browser = pw.chromium.launch(channel="chrome", headless=True)
    p = browser.new_page(viewport={"width": 1512, "height": 1020})
    p.set_default_timeout(35000)
    main = p.locator('[data-testid="stMain"]')
    p.goto(base)
    for i, (slug, header, marker) in enumerate(
        [
            ("", "Portfolio Overview", "From a historical portfolio"),
            ("feature4", "Prediction Targets", "Explore the policy inputs"),
            ("model-selection", "Model Selection", "Model outputs"),
            (
                "customer8",
                "Customer Lifetime Value",
                "Value across the selected portfolio",
            ),
            ("clv-accuracy", "CLV Accuracy", "Inspect a decision"),
            ("retention10", "Retention Optimization", "Break-even uplift"),
        ]
    ):
        if i:
            main.get_by_text("Next · " + header, exact=True).first.click()
        main.get_by_text(marker, exact=False).first.wait_for()
        p.wait_for_timeout(750)
        assert p.url.rstrip("/").endswith(slug), p.url
        assert not p.locator('[data-testid="stException"]').count()
        if i in (1, 2, 3, 5):
            assert "126733" in main.inner_text()
        print(p.url, main.inner_text()[:110], flush=True)
        p.screenshot(path=out / f"flow{i}.png")
        if i == 2:
            main.get_by_text("Persistence", exact=True).last.click()
            main.get_by_text(
                "Logistic regression had a small advantage", exact=False
            ).first.wait_for()
        assert not main.locator(".scrollbox").evaluate_all(
            "(xs)=>xs.some(x=>x.clientWidth && x.scrollWidth>x.clientWidth+1)"
        )
    p.locator('[data-testid="stSidebar"]').get_by_text(
        "Canadian Market Intelligence", exact=True
    ).first.click()
    main.get_by_text("Ontario experience", exact=True).first.wait_for()
    main.get_by_text("Next · Market Stress Testing", exact=True).first.click()
    main.get_by_text("Portfolio value under market stress", exact=True).first.wait_for()
    assert not p.locator('[data-testid="stException"]').count()
    p.set_viewport_size({"width": 390, "height": 844})
    p.goto(base)
    main.locator(".hero").wait_for()
    p.wait_for_timeout(1300)
    p.screenshot(path=out / "flow_mobile.png")
    print("mobile", p.evaluate("document.body.scrollWidth"))
    browser.close()
