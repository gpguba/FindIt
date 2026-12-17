"""Runs the Find It page in Chromium against its built-in simulated phone and
screenshots each state. Usage: python3 tests/test-ui.py app/src/main/assets shots"""
import sys, pathlib
from playwright.sync_api import sync_playwright

assets, out = pathlib.Path(sys.argv[1]).resolve(), pathlib.Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
errors = []
with sync_playwright() as p:
    b = p.chromium.launch()
    pg = b.new_page(viewport={"width": 412, "height": 900}, device_scale_factor=2)
    pg.on("pageerror", lambda e: errors.append(str(e)))
    pg.on("console", lambda m: m.type == "error" and errors.append(m.text))
    pg.goto((assets / "index.html").as_uri())
    pg.wait_for_timeout(300)
    assert pg.inner_text("#status") == "Ready", pg.inner_text("#status")
    assert pg.is_disabled("#findBtn"), "Find should need a photo"
    pg.screenshot(path=str(out / "1-start.png"))

    pg.click("#settingsBtn"); pg.wait_for_timeout(300)
    pg.click("#profSw"); pg.wait_for_timeout(200)
    assert "on" in pg.get_attribute("#profSw", "class")
    pg.click("#sheetDone"); pg.wait_for_timeout(300)
    pg.click("#galBtn"); pg.wait_for_timeout(600)
    pg.fill("#q", "keys, wallet")
    pg.click("#findBtn"); pg.wait_for_timeout(2600)
    assert not pg.is_hidden("#progress")
    pg.screenshot(path=str(out / "2-running.png"))
    pg.wait_for_selector("#results:not([hidden])", timeout=15000)
    assert pg.inner_text("#resTitle") == "Found 2", pg.inner_text("#resTitle")
    assert pg.locator("#canvas .box").count() == 2
    assert pg.locator("#timing .op").count() == 2, "op breakdown rows"
    assert "GFLOP/s" in pg.inner_text("#timing")
    assert "phone warm" in pg.inner_text("#timing") and "Parallel" in pg.inner_text("#timing")
    pg.screenshot(path=str(out / "3-results.png"), full_page=True)

    pg.click("#found .item >> nth=0"); pg.wait_for_timeout(500)
    assert "scale" in pg.get_attribute("#canvas", "style")
    pg.screenshot(path=str(out / "4-zoom.png"))
    pg.click("#zoomOut"); pg.wait_for_timeout(400)

    # Prompt templates match upstream LocateAnything worker.
    pg.click("[data-m=one]"); pg.fill("#q", "the blue mug"); pg.click("#findBtn")
    pg.wait_for_selector("#results:not([hidden])", timeout=15000)
    assert pg.inner_text("#resTitle") == "Found 1", pg.inner_text("#resTitle")

    # Cancel mid-run.
    pg.click("[data-m=objects]"); pg.fill("#q", "keys"); pg.click("#findBtn"); pg.wait_for_timeout(800)
    pg.click("#cancelBtn"); pg.wait_for_timeout(300)
    assert pg.inner_text("#resTitle").startswith("Stopped"), pg.inner_text("#resTitle")

    pg.click("#settingsBtn"); pg.wait_for_timeout(400)
    pg.screenshot(path=str(out / "5-settings.png"))
    pg.click("#sheetDone"); pg.wait_for_timeout(300)
    assert not pg.is_visible("#scrim")

    pg.click("[data-s=none]"); pg.wait_for_timeout(300)
    assert not pg.is_hidden("#setup")
    pg.screenshot(path=str(out / "6-setup.png"), full_page=True)
    pg.click("#dlBtn"); pg.wait_for_timeout(2300)
    assert not pg.is_hidden("#dlProgress")
    pg.screenshot(path=str(out / "7-downloading.png"))
    b.close()

if errors:
    print("PAGE ERRORS:", *errors, sep="\n  "); sys.exit(1)
print("UI flow passed; screenshots in", out)
