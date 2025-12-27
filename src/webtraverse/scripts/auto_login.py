"""Script to automatically login each website."""
import argparse
import glob
import os
import time
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations
from pathlib import Path

from playwright.sync_api import sync_playwright

try:
    from webtraverse.env import load_env  # absolute import for -m usage
except Exception:  # pragma: no cover - fallback when run as script
    import sys
    sys.path.append(str(Path(__file__).resolve().parents[2]))
    from webtraverse.env import load_env

load_env()

def _get_env(key: str) -> str:
    val = os.environ.get(key, "")
    if not val:
        raise ValueError(f"Missing env {key} for auto_login.py")
    return val


DATASET = os.environ.get("DATASET", "webarena")
if DATASET not in ["webarena", "visualwebarena"]:
    raise ValueError("Please set DATASET to `webarena` or `visualwebarena`.")

if DATASET == "webarena":
    REDDIT = os.environ.get("REDDIT", "")
    SHOPPING = os.environ.get("SHOPPING", "") or os.environ.get("HOMEPAGE", "")
    SHOPPING_ADMIN = os.environ.get("SHOPPING_ADMIN", "")
    GITLAB = os.environ.get("GITLAB", "")
    WIKIPEDIA = os.environ.get("WIKIPEDIA", "")
    MAP = os.environ.get("MAP", "")
    HOMEPAGE = os.environ.get("HOMEPAGE", SHOPPING or "")
elif DATASET == "visualwebarena":
    REDDIT = os.environ.get("REDDIT", "")
    SHOPPING = os.environ.get("SHOPPING", "")
    WIKIPEDIA = os.environ.get("WIKIPEDIA", "")
    HOMEPAGE = os.environ.get("HOMEPAGE", SHOPPING or "")
    CLASSIFIEDS = os.environ.get("CLASSIFIEDS", "")
    CLASSIFIEDS_RESET_TOKEN = os.environ.get("CLASSIFIEDS_RESET_TOKEN", "")
    REDDIT_RESET_URL = os.environ.get("REDDIT_RESET_URL", "")
else:
    raise ValueError(f"Dataset not implemented: {DATASET}")


ACCOUNTS = {
    "reddit": {"username": "MarvelsGrantMan136", "password": "test1234"},
    "shopping": {
        "username": "emma.lopez@gmail.com",
        "password": "Password.123",
    },
    "classifieds": {
        "username": "blake.sullivan@gmail.com",
        "password": "Password.123",
    },
    "shopping_site_admin": {"username": "admin", "password": "admin1234"},
    "shopping_admin": {"username": "admin", "password": "admin1234"},
    "gitlab": {"username": "byteblaze", "password": "hello1234"},
}

HEADLESS = True
SLOW_MO = 0


SITES = ["gitlab", "shopping", "shopping_admin", "reddit"]
URLS = [
    f"{GITLAB}/-/profile",
    f"{SHOPPING}/wishlist/",
    f"{SHOPPING_ADMIN}/dashboard",
    f"{REDDIT}/user/{ACCOUNTS['reddit']['username']}/account",
]
EXACT_MATCH = [True, True, True, True]
KEYWORDS = ["", "", "Dashboard", "Delete"]


def _launch_chromium(playwright, headless: bool, slow_mo: int = 0):
    return playwright.chromium.launch(
        headless=headless,
        slow_mo=slow_mo,
        chromium_sandbox=False,
        args=["--disable-setuid-sandbox", "--disable-seccomp-filter-sandbox", "--disable-gpu-sandbox"],
    )


def login_site(site: str, auth_folder: str = "./.auth") -> None:
    """Login a single site and save storage state."""
    required = {
        "shopping": SHOPPING,
        "reddit": REDDIT,
        "shopping_admin": SHOPPING_ADMIN,
        "gitlab": GITLAB,
    }
    if site in required and not required[site]:
        raise ValueError(f"Env for {site} is missing; please set corresponding URL before running auto_login.")
    context_manager = sync_playwright()
    playwright = context_manager.__enter__()
    browser = _launch_chromium(playwright, headless=HEADLESS, slow_mo=SLOW_MO)
    context = browser.new_context()
    page = context.new_page()

    if site == "shopping":
        username = ACCOUNTS["shopping"]["username"]
        password = ACCOUNTS["shopping"]["password"]
        page.goto(f"{SHOPPING}/customer/account/login/", timeout=60000)
        page.get_by_label("Email", exact=True).fill(username)
        page.get_by_label("Password", exact=True).fill(password)
        page.get_by_role("button", name="Sign In").click()

    if site == "reddit":
        username = ACCOUNTS["reddit"]["username"]
        password = ACCOUNTS["reddit"]["password"]
        page.goto(f"{REDDIT}/login", timeout=60000)
        page.get_by_label("Username").fill(username)
        page.get_by_label("Password").fill(password)
        page.get_by_role("button", name="Log in").click()

    if site == "shopping_admin":
        username = ACCOUNTS["shopping_admin"]["username"]
        password = ACCOUNTS["shopping_admin"]["password"]
        page.goto(f"{SHOPPING_ADMIN}", timeout=60000)
        page.wait_for_load_state("domcontentloaded")
        filled = False
        try:
            page.locator("input[name='login[username]']").fill(username)
            page.locator("input[name='login[password]']").fill(password)
            filled = True
        except Exception:
            filled = False
        if not filled:
            try:
                page.get_by_placeholder("User Name").fill(username)
                page.get_by_placeholder("Password").fill(password)
                filled = True
            except Exception:
                filled = False
        if not filled:
            page.get_by_placeholder("user name").fill(username)
            page.get_by_placeholder("password").fill(password)
        page.get_by_role("button", name="Sign in").click()

    if site == "gitlab":
        username = ACCOUNTS["gitlab"]["username"]
        password = ACCOUNTS["gitlab"]["password"]
        page.goto(f"{GITLAB}/users/sign_in", timeout=60000)
        page.get_by_test_id("username-field").fill(username)
        page.get_by_test_id("password-field").fill(password)
        page.get_by_test_id("sign-in-button").click()

    state_path = Path(auth_folder) / f"{site}_state.json"
    context.storage_state(path=state_path)
    print(f"[LOGIN] Saved storage state to {state_path}")
    context_manager.__exit__()
def is_expired(
    storage_state: Path, url: str, keyword: str, url_exact: bool = True
) -> bool:
    """Test whether the cookie is expired"""
    print(f"[CHECK] Checking cookie file: {storage_state}, url={url}")
    if not storage_state.exists():
        print(f"[CHECK-RESULT] {storage_state} not found, treat as expired.")
        return True

    context_manager = sync_playwright()
    playwright = context_manager.__enter__()
    browser = _launch_chromium(playwright, headless=True, slow_mo=SLOW_MO)
    context = browser.new_context(storage_state=storage_state)
    page = context.new_page()
    page.goto(url, timeout=100000)
    time.sleep(1)
    d_url = page.url
    content = page.content()
    context_manager.__exit__()

    if keyword:
        expired = keyword not in content
    else:
        if url_exact:
            expired = d_url != url
        else:
            expired = url not in d_url

    print(f"[CHECK-RESULT] Cookie {storage_state} expired={expired}")
    return expired


def renew_comb(comb: list[str], auth_folder: str = "./.auth") -> None:
    print(f"[LOGIN] Start renewing {comb} ...")
    context_manager = sync_playwright()
    playwright = context_manager.__enter__()
    browser = _launch_chromium(playwright, headless=HEADLESS)
    context = browser.new_context()
    page = context.new_page()

    if "shopping" in comb:
        print("[LOGIN] Shopping login ...")
        username = ACCOUNTS["shopping"]["username"]
        password = ACCOUNTS["shopping"]["password"]
        page.goto(f"{SHOPPING}/customer/account/login/")
        page.get_by_label("Email", exact=True).fill(username)
        page.get_by_label("Password", exact=True).fill(password)
        page.get_by_role("button", name="Sign In").click()
        print("[LOGIN] Shopping login done.")

    if "reddit" in comb:
        print("[LOGIN] Reddit login ...")
        username = ACCOUNTS["reddit"]["username"]
        password = ACCOUNTS["reddit"]["password"]
        page.goto(f"{REDDIT}/login")
        page.get_by_label("Username").fill(username)
        page.get_by_label("Password").fill(password)
        page.get_by_role("button", name="Log in").click()
        print("[LOGIN] Reddit login done.")

    if "shopping_admin" in comb:
        print("[LOGIN] Shopping Admin login ...")
        username = ACCOUNTS["shopping_admin"]["username"]
        password = ACCOUNTS["shopping_admin"]["password"]
        page.goto(f"{SHOPPING_ADMIN}")
        page.get_by_placeholder("user name").fill(username)
        page.get_by_placeholder("password").fill(password)
        page.get_by_role("button", name="Sign in").click()
        print("[LOGIN] Shopping Admin login done.")

    if "gitlab" in comb:
        print("[LOGIN] GitLab login ...")
        username = ACCOUNTS["gitlab"]["username"]
        password = ACCOUNTS["gitlab"]["password"]
        page.goto(f"{GITLAB}/users/sign_in")
        page.get_by_test_id("username-field").click()
        page.get_by_test_id("username-field").fill(username)
        page.get_by_test_id("username-field").press("Tab")
        page.get_by_test_id("password-field").fill(password)
        page.get_by_test_id("sign-in-button").click()
        print("[LOGIN] GitLab login done.")

    state_file = f"{auth_folder}/{'.'.join(comb)}_state.json"
    context.storage_state(path=state_file)
    print(f"[LOGIN] Saved storage state to {state_file}")

    context_manager.__exit__()
    print(f"[LOGIN] Finished {comb}.")



def get_site_comb_from_filepath(file_path: str) -> list[str]:
    comb = os.path.basename(file_path).rsplit("_", 1)[0].split(".")
    return comb


# def main(auth_folder: str = "./.auth") -> None:
#     pairs = list(combinations(SITES, 2))
#
#     max_workers = 8
#     with ThreadPoolExecutor(max_workers=max_workers) as executor:
#         for pair in pairs:
#             # TODO[shuyanzh] auth don't work on these two sites
#             if "reddit" in pair and (
#                 "shopping" in pair or "shopping_admin" in pair
#             ):
#                 continue
#             executor.submit(
#                 renew_comb, list(sorted(pair)), auth_folder=auth_folder
#             )
#
#         for site in SITES:
#             executor.submit(renew_comb, [site], auth_folder=auth_folder)
#
#     futures = []
#     cookie_files = list(glob.glob(f"{auth_folder}/*.json"))
#     with ThreadPoolExecutor(max_workers=max_workers) as executor:
#         for c_file in cookie_files:
#             comb = get_site_comb_from_filepath(c_file)
#             for cur_site in comb:
#                 url = URLS[SITES.index(cur_site)]
#                 keyword = KEYWORDS[SITES.index(cur_site)]
#                 match = EXACT_MATCH[SITES.index(cur_site)]
#                 future = executor.submit(
#                     is_expired, Path(c_file), url, keyword, match
#                 )
#                 futures.append(future)
#
#     for i, future in enumerate(futures):
#         assert not future.result(), f"Cookie {cookie_files[i]} expired."
def main(auth_folder: str = "./.auth") -> None:
    print("[MAIN] Login all sites and save states ...")
    os.makedirs(auth_folder, exist_ok=True)
    for site in SITES:
        login_site(site, auth_folder=auth_folder)
    print("[MAIN] Done. States in", auth_folder)



if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--site_list", nargs="+", default=[])
    parser.add_argument("--auth_folder", type=str, default="./.auth")
    args = parser.parse_args()
    if not args.site_list:
        main(auth_folder=args.auth_folder)
    else:
        targets = SITES if "all" in args.site_list else args.site_list
        for site in targets:
            login_site(site, auth_folder=args.auth_folder)
