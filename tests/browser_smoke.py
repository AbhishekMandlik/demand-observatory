"""Exercise a running instance. CHROME_PATH may point to a local Chrome binary."""

import os
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile
import pandas as pd
from playwright.sync_api import sync_playwright, expect


def run():
    root = Path(__file__).resolve().parents[1]
    folder = root / "reports/screenshots"
    folder.mkdir(exist_ok=True, parents=True)
    with sync_playwright() as pw, TemporaryDirectory() as tmp:
        browser = pw.chromium.launch(
            executable_path=os.getenv("CHROME_PATH"),
            args=["--disable-background-networking"],
        )
        page = browser.new_page(
            viewport={"width": 1536, "height": 1050}, device_scale_factor=1
        )
        page.set_default_timeout(30000)
        page.goto(os.getenv("APP_URL", "http://127.0.0.1:8501"))

        def charts():
            expect(page.locator(".js-plotly-plot").first).to_be_visible(timeout=90000)

        def navigate(name):
            page.get_by_text(name, exact=True).first.click()
            expect(page.get_by_role("heading", name=name, exact=True)).to_be_visible()

        def select(label, value):
            widget = page.locator('[data-testid="stSelectbox"]').filter(
                has=page.get_by_text(label, exact=True)
            )
            widget.locator('[data-baseweb="select"]').click()
            page.get_by_text(value, exact=True).last.click()
            expect(widget).to_contain_text(value)
            page.wait_for_timeout(800)

        def download(label):
            with page.expect_download() as event:
                page.get_by_text(label, exact=True).last.click()
            dest = Path(tmp) / event.value.suggested_filename
            event.value.save_as(dest)
            return dest

        def shot(name):
            expect(page.locator('[data-testid="stException"]')).to_have_count(0)
            expect(page.get_by_role("button", name="Stop", exact=True)).to_have_count(0)
            page.wait_for_timeout(550)
            page.screenshot(path=str(folder / (name + ".png")), animations="disabled")

        charts()
        shot("overview")
        navigate("Synthetic data explorer")
        select("State", "Kerala")
        df = pd.read_csv(download("Download selected observations"))
        assert len(df) == 1827 and set(df.state) == {"Kerala"}
        navigate("Forecasting laboratory")
        select("Model", "Multivariate LSTM")
        select("Scenario", "Heatwave")
        charts()
        f = pd.read_csv(download("Download this forecast"))
        assert len(f) == 15 and f.model.iat[0] == "Multivariate LSTM"
        page.locator('[data-testid="stMain"]').evaluate("(e)=>e.scrollTo(0,0)")
        shot("forecast")
        select("Forecast horizon (days)", "3")
        assert len(pd.read_csv(download("Download this forecast"))) == 3
        navigate("Model comparison")
        charts()
        assert len(pd.read_csv(download("Download leaderboard"))) == 10
        navigate("Scenario robustness")
        select("Intervention", "Unexpected shock")
        slider = page.get_by_role("slider").first
        slider.focus()
        slider.press("ArrowRight")
        tbl = pd.read_csv(download("Download paired scenario scores"))
        assert len(tbl) == 20 and "Unexpected shock" in tbl.scenario.values
        navigate("Methodology & downloads")
        with ZipFile(download("Download Python source")) as z:
            assert {"app.py", "LICENSE", "CITATION.cff"}.issubset(z.namelist())
            for name in z.namelist():
                assert z.read(name) == (root / name).read_bytes()
        assert (
            len(pd.read_parquet(download("Download evaluation paths · seed 24")))
            == 70200
        )
        assert "Abstract" in download("Download technical report").read_text()
        expect(page.locator('[data-testid="stException"]')).to_have_count(0)
        browser.close()
    print(
        "Six pages, model/state/scenario/horizon/severity controls and downloads verified."
    )


if __name__ == "__main__":
    run()
