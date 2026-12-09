"""dff_login.py - DFF login helper.  Double-click  dff_login.bat  (or run:  python dff_login.py).

1. A browser window opens on DFF.  Log in, check you can see the full projections table, then CLOSE the window.
2. The script then opens the saved login the same way the web app does (hidden) and downloads the projections to
   PROVE the login works.  You get either
       LOGIN OK - DFF sent N players        (full access - go ahead and use Refresh DFF)
   or  STILL LOGGED OUT - DFF sent only 25  (DFF's free tier; the login did not take - it offers to try again).
   When DFF has no slate up (after the day's games) it says COULD NOT CONFIRM - run it again when a slate is posted.
DFF shows its Download button to logged-out users too, so a button is no proof of a login; the player count is.
"""
import csv
import os
import tempfile
import time

from playwright.sync_api import sync_playwright

HERE = os.path.dirname(os.path.abspath(__file__))
DFF_PROFILE_DIR = os.path.join(HERE, "dff_profile")
URL = "https://www.dailyfantasyfuel.com/nba/projections/fanduel/"
FREE_TIER_ROWS = 25


def login_window():
    with sync_playwright() as p:
        context = p.chromium.launch_persistent_context(
            user_data_dir=DFF_PROFILE_DIR,
            headless=False,
            viewport={"width": 1280, "height": 900},
        )
        page = context.pages[0] if context.pages else context.new_page()
        page.goto(URL, timeout=60000)
        print("Browser is open. Log in, make sure the full player table shows, then CLOSE the window.")
        try:
            page.wait_for_event("close", timeout=0)
        except Exception:
            pass


def test_download():
    """Headless download exactly like the app. Returns (players, note); players is None if it could not be tested."""
    tmp = os.path.join(tempfile.gettempdir(), "dff_login_test.csv")
    if os.path.exists(tmp):
        os.remove(tmp)
    with sync_playwright() as p:
        context = p.chromium.launch_persistent_context(user_data_dir=DFF_PROFILE_DIR, headless=True)
        try:
            page = context.pages[0] if context.pages else context.new_page()
            page.goto(URL, timeout=30000)
            page.wait_for_load_state("networkidle", timeout=30000)
            if page.locator("text=Download CSV").count() == 0:
                return 0, "no Download CSV button on the page (not logged in)"
            with page.expect_download(timeout=20000) as dl:
                page.click("text=Download CSV")
            dl.value.save_as(tmp)
        finally:
            context.close()
    with open(tmp, newline="", encoding="utf-8-sig") as f:
        n = sum(1 for row in csv.DictReader(f) if any((v or "").strip() for v in row.values()))
    return n, ""


def main():
    print("=" * 62)
    print(" DFF LOGIN HELPER")
    print("=" * 62)
    for attempt in range(1, 4):
        print()
        print(f"Attempt {attempt}: a browser window will open on DFF.")
        print("  1. Log in with your DFF account.")
        print("  2. Check you can see the full projections table.")
        print("  3. CLOSE the browser window (X).")
        print()
        login_window()
        print()
        print("Window closed. Testing the saved login the way the app uses it (takes ~20 seconds)...")
        time.sleep(3)
        try:
            n, note = test_download()
        except Exception as e:
            n, note = None, f"could not run the test: {e}"
        print()
        if n is not None and n > FREE_TIER_ROWS:
            print("*" * 62)
            print(f" LOGIN OK - DFF sent {n} players. You can use Refresh DFF now.")
            print("*" * 62)
            return
        if n is None:
            print(f"TEST FAILED: {note}")
        elif n == 0:
            print("COULD NOT CONFIRM - DFF has no projections up right now (" + (note or "empty file") + "),")
            print("so there is nothing to test against. This is normal once the day's games are over.")
            print("Your login was saved. Run this again when tomorrow's slate is up (about 30 seconds) to confirm it,")
            print("or just press Refresh DFF in the app - it now checks the player count itself and warns you.")
            return
        else:
            print(f"STILL LOGGED OUT - DFF sent only {n} players (the free tier).")
        if attempt < 3:
            ans = input("Try the login again? [Enter = yes, q = quit] ").strip().lower()
            if ans.startswith("q"):
                break
    print()
    print("Login is NOT working yet. Do not rely on Refresh DFF until this says LOGIN OK.")


if __name__ == "__main__":
    main()
