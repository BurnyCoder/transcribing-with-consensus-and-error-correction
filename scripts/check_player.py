# /// script
# requires-python = ">=3.12"
# dependencies = ["playwright==1.66.0"]
# ///
"""Check a generated local player against its text in muted desktop and phone browsers."""
import argparse
from pathlib import Path

from playwright.sync_api import Browser, sync_playwright


def check(browser: Browser, player: Path, expected: list[str], width: int, screenshots: bool) -> None:
    """Verify the rendered text, flag toggle, local MP3, seek buttons and viewport fit."""
    # https://playwright.dev/python/docs/emulation
    phone = width < 600
    context = browser.new_context(offline=True, viewport={"width": width, "height": 780},
                                  has_touch=phone, is_mobile=phone)
    page = context.new_page()
    errors = []
    page.on("pageerror", errors.append)
    page.on("request", lambda r: errors.append("Non-local request") if not r.url.startswith("file:") else None)
    page.goto(player.as_uri())
    page.wait_for_function("Number.isFinite(document.querySelector('audio').duration)")
    turns = page.locator("li")
    actual = turns.evaluate_all("""rows => rows.map(row =>
        '[' + row.querySelector('button').textContent + '] ' + row.querySelector('b').textContent
        + ': ' + row.querySelector('span').textContent)""")
    assert actual == expected, "Player text differs from the selected transcript"
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth"), "Page scrolls sideways"
    flagged = [line for line in expected if "[?]" in line or "[~]" in line]
    for filtered, count in [(False, len(expected)), (True, len(flagged))]:
        page.get_by_role("checkbox").set_checked(filtered)
        assert page.locator("li:visible").count() == count
        if screenshots:
            page.screenshot(path=player.with_name(f"player-{width}-{'flags' if filtered else 'all'}.png"))
    page.get_by_role("checkbox").uncheck()
    for row in (turns.last, turns.first):
        target = int(row.get_attribute("data-time"))
        button = row.get_by_role("button")
        button.tap() if phone else button.click()
        page.wait_for_function("""target => {
            const audio = document.querySelector('audio');
            return !audio.paused && Math.abs(audio.currentTime - target) < 1 &&
                Array.from(document.querySelectorAll('li.current')).some(row => +row.dataset.time === target)
        }""", arg=target, timeout=5000)
    assert not errors, f"Detected {len(errors)} browser errors or non-local requests"
    context.close()
    print(f"{width}px: {len(expected)} lines, {len(flagged)} flagged, first and last seek verified")


def main() -> None:
    """Use a local browser. Screenshots are optional because they contain transcript data."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("player", type=Path)
    parser.add_argument("text", type=Path)
    parser.add_argument("--channel", default="chrome", help="installed browser, e.g. chrome or msedge")
    parser.add_argument("--executable", type=Path, help="custom Chrome or Edge executable")
    parser.add_argument("--screenshots", action="store_true", help="save private screenshots beside the player")
    args = parser.parse_args()
    expected = args.text.read_text(encoding="utf-8-sig").strip().splitlines()
    launch = {"executable_path": args.executable} if args.executable else {"channel": args.channel}
    with sync_playwright() as runtime:
        browser = runtime.chromium.launch(**launch, headless=True, args=["--mute-audio"])
        for width in (1152, 390):
            check(browser, args.player.resolve(), expected, width, args.screenshots)
        browser.close()


if __name__ == "__main__":
    main()
