from pathlib import Path
import functools, http.server, threading, json
from playwright.sync_api import sync_playwright, expect
import os

root = Path(__file__).resolve().parents[1]
evaluation=json.loads((root/"assets/evaluation.json").read_text())
server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(http.server.SimpleHTTPRequestHandler, directory=root))
threading.Thread(target=server.serve_forever, daemon=True).start()
try:
    with sync_playwright() as p:
        executable=os.getenv("CHROMIUM_PATH")
        browser=p.chromium.launch(executable_path=executable, channel=os.getenv("PLAYWRIGHT_CHANNEL"), args=["--no-sandbox"] if executable and os.name!="nt" else [])
        page=browser.new_page(viewport={"width":1440,"height":1100}, reduced_motion="reduce")
        errors=[]
        page.on("pageerror",lambda err: errors.append(str(err)))
        page.goto(f"http://127.0.0.1:{server.server_port}/")
        page.wait_for_function("document.querySelector('#pad').getAttribute('aria-disabled') === 'false' && !document.querySelector('#random').disabled")
        # Rasterize a genuine, held-out UCI sample as a dark-on-light PNG.
        import zlib,struct
        def png(values,width,height):
            def chunk(t,d): return struct.pack(">I",len(d))+t+d+struct.pack(">I",zlib.crc32(t+d))
            raw=b"".join(b"\0"+bytes(values[y*width:(y+1)*width]) for y in range(height))
            return b"\x89PNG\r\n\x1a\n"+chunk(b"IHDR",struct.pack(">IIBBBBB",width,height,8,0,0,0,0))+chunk(b"IDAT",zlib.compress(raw))+chunk(b"IEND",b"")
        source=evaluation["samples"][0]["pixels"]
        image=png([round(255*(1-source[(y//20)*8+x//20]/16)) for y in range(160) for x in range(160)],160,160)
        page.locator("#local-image").set_input_files({"name":"held-out.png","mimeType":"image/png","buffer":image})
        expect(page.locator("#origin")).to_have_text("LOCAL IMAGE")
        expect(page.locator("#status")).to_contain_text("Local image input")
        assert page.locator("#digit").inner_text()!="—"
        bad=png([255]*1600,40,40)
        page.locator("#local-image").set_input_files({"name":"blank.png","mimeType":"image/png","buffer":bad})
        expect(page.locator("#image-status")).to_contain_text("No visible digit ink")
        expect(page.locator("#origin")).to_have_text("LOCAL IMAGE")
        # A rectangular tinted background must not become ink from letterboxing.
        wide_blank=png([180]*(280*80),280,80)
        page.locator("#local-image").set_input_files({"name":"wide-blank.png","mimeType":"image/png","buffer":wide_blank})
        expect(page.locator("#image-status")).to_contain_text("No visible digit ink")
        expect(page.locator("#origin")).to_have_text("LOCAL IMAGE")
        wide_digit=png([round(180*(1-source[(y//10)*8+(x-100)//10]/16)) if 100<=x<180 else 180 for y in range(80) for x in range(280)],280,80)
        page.locator("#local-image").set_input_files({"name":"wide-digit.png","mimeType":"image/png","buffer":wide_digit})
        expect(page.locator("#image-status")).to_contain_text("Image analyzed locally")
        expect(page.locator("#comparison")).to_have_text(f"Linear predicts {evaluation['samples'][0]['label']} · Neural predicts {evaluation['samples'][0]['label']}")
        page.locator("#random").click()
        assert "Actual label:" in page.locator("#status").inner_text()
        page.locator('[data-model="linear"]').click()
        assert "Linear predicts" in page.locator("#comparison").inner_text()
        page.locator("#filter").select_option("wrong")
        m=evaluation["models"]["linear"]["confusion"]
        errors_count=sum(m[i][j] for i in range(10) for j in range(10) if i!=j)
        assert page.locator("#galleryCount").inner_text().startswith(f"{errors_count} examples")
        i,j=next((i,j) for i in range(10) for j in range(10) if i!=j and m[i][j])
        page.locator(f'button[aria-label="Actual {i}, predicted {j}: {m[i][j]} samples"]').click()
        assert page.locator("#galleryCount").inner_text().startswith(f"{m[i][j]} examples")
        page.locator("#gallery button").first.click()
        assert "misclassified" in page.locator("#status").inner_text()
        expect(page.locator("#studio")).to_be_focused()
        page.locator("#occlusion summary").click()
        expect(page.locator("#occlusionGrid span")).to_have_count(64)
        expect(page.locator("#occlusionSummary")).to_contain_text("original score")
        page.locator("#clear").click()
        expect(page.locator("#occlusionGrid span")).to_have_count(0)
        page.locator("#occlusion summary").click()
        assert page.locator("#digit").inner_text()=="—"
        page.locator("#pad").scroll_into_view_if_needed()
        box=page.locator("#pad").bounding_box()
        assert box is not None
        page.mouse.move(box["x"]+130,box["y"]+60)
        page.mouse.down()
        page.mouse.move(box["x"]+130,box["y"]+220,steps=15)
        page.mouse.up()
        assert page.locator("#digit").inner_text()!="—"
        assert "Freehand mode" in page.locator("#status").inner_text()
        # Keyboard selection can replace an interrupted pointer gesture. A held
        # pointer must never mutate the 8×8 sample while it retains a real label.
        page.locator("#clear").click()
        page.locator("#pad").scroll_into_view_if_needed()
        box=page.locator("#pad").bounding_box()
        page.mouse.move(box["x"]+80,box["y"]+60)
        page.mouse.down()
        page.evaluate("window.previousRandom=Math.random; Math.random=()=>0")
        page.locator("#random").focus()
        page.keyboard.press("Space")
        page.evaluate("Math.random=window.previousRandom; delete window.previousRandom")
        expect(page.locator("#origin")).to_have_text(f"HELD-OUT #{evaluation['samples'][0]['id']}")
        expected_pixels=page.locator("#pixels").evaluate("el=>el.toDataURL()")
        expected_scores=page.locator("#comparison").inner_text()
        page.mouse.move(box["x"]+220,box["y"]+220,steps=5)
        page.mouse.up()
        assert page.locator("#pixels").evaluate("el=>el.toDataURL()")==expected_pixels, "An interrupted pointer stroke changed a labeled held-out sample"
        assert page.locator("#comparison").inner_text()==expected_scores
        expect(page.locator("#status")).to_contain_text(f"Actual label: {evaluation['samples'][0]['label']}")
        page.locator("#clear").click()
        page.locator("#pixelEditor summary").click()
        first=page.locator("#editGrid button").first
        first.focus()
        first.press("Space")
        assert first.get_attribute("aria-label").endswith("50 percent")
        first.press("ArrowRight")
        second=page.locator("#editGrid button").nth(1)
        assert second.evaluate("el => el === document.activeElement")
        second.press("Enter")
        second.press("Enter")
        assert second.get_attribute("aria-label").endswith("100 percent")
        assert "Custom pixel input" in page.locator("#status").inner_text()
        assert page.locator("#otherScore").inner_text().startswith("Neural network:")
        assert page.locator("#digit").inner_text()!=chr(8212)
        page.locator("#random").click()
        assert "Actual label:" in page.locator("#status").inner_text()
        first.click()
        assert "Actual label:" not in page.locator("#status").inner_text()
        assert page.locator("#origin").inner_text()=="CUSTOM PIXELS"
        page.locator("#digitReport summary").click()
        assert page.locator("#digitMetrics tr").count()==10
        expected=m[0][0]/sum(m[0])*100
        assert page.locator("#digitMetrics tr").first.locator("td").last.inner_text()==f"{expected:.1f}%"
        assert page.locator("#digitCaption").inner_text().startswith("Logistic regression")
        page.locator('[data-model="neural"]').click()
        assert page.locator('[data-model="neural"]').get_attribute("aria-pressed")=="true"
        assert page.locator("#digitCaption").inner_text().startswith("Neural network")
        assert page.locator("#otherScore").inner_text().startswith("Logistic regression:")
        page.locator("#pixelEditor summary").click()
        page.locator("#digitReport summary").click()
        page.locator("#resetFilter").click()
        page.locator("#gallery button").first.click()
        page.evaluate("window.scrollTo(0,0)")
        if os.getenv("UPDATE_SCREENSHOTS"): page.screenshot(path=root/"docs"/"studio.png", full_page=True)
        page.set_viewport_size({"width":390,"height":844})
        page.locator("#pixelEditor summary").click()
        page.locator("#digitReport summary").click()
        assert page.evaluate("document.documentElement.scrollWidth<=window.innerWidth")
        if os.getenv("UPDATE_SCREENSHOTS"): page.screenshot(path=root/"docs"/"mobile.png",full_page=True)
        assert not errors, errors
        browser.close()
        print("Browser: draw, clear, toggle, random sample, filter, matrix selection, gallery, keyboard editor, per-digit metrics, mobile viewport all passed")
finally:
    server.shutdown()
