"""
Visible, user-controlled browser automation for the desktop assistant.

Run: python browser_agent.py
The browser is visible. New domains require approval. Uploads and form
submissions require a separate confirmation. No shell, passwords, or payment
automation is exposed.
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path
from urllib.parse import urlparse

from playwright.sync_api import sync_playwright, TimeoutError as PlaywrightTimeoutError

MAX_TEXT = 12000
MAX_UPLOAD_BYTES = 25 * 1024 * 1024
ALLOWED_SCHEMES = {"http", "https"}


def normalize_url(value: str) -> str:
    value = value.strip()
    if not value:
        raise ValueError("A website URL is required.")
    if not re.match(r"^https?://", value, re.I):
        value = "https://" + value
    parsed = urlparse(value)
    if parsed.scheme not in ALLOWED_SCHEMES or not parsed.hostname:
        raise ValueError("Only valid HTTP and HTTPS websites are supported.")
    if parsed.username or parsed.password:
        raise ValueError("URLs containing embedded credentials are not allowed.")
    return value


class BrowserAgent:
    def __init__(self, profile_dir: str | Path = ".browser_profile"):
        self.profile_dir = str(Path(profile_dir).resolve())
        self._playwright = None
        self.context = None
        self.page = None
        self.approved_domains: set[str] = set()

    def start(self):
        if self.context:
            return
        self._playwright = sync_playwright().start()
        self.context = self._playwright.chromium.launch_persistent_context(
            self.profile_dir,
            channel="chrome",
            headless=False,
            accept_downloads=True,
            args=["--start-maximized"],
            viewport=None,
        )
        self.page = self.context.pages[0] if self.context.pages else self.context.new_page()
        self.page.set_default_timeout(10000)

    def close(self):
        if self.context:
            self.context.close()
            self.context = None
            self.page = None
        if self._playwright:
            self._playwright.stop()
            self._playwright = None

    def _require_page(self):
        if not self.page:
            raise RuntimeError("Start the browser first.")

    def open(self, url: str, approve_domain) -> str:
        self._require_page()
        url = normalize_url(url)
        domain = (urlparse(url).hostname or "").lower()
        if domain not in self.approved_domains:
            if not approve_domain(domain):
                return f"Canceled. {domain} was not approved."
            self.approved_domains.add(domain)
        self.page.goto(url, wait_until="domcontentloaded")
        return f"Opened {self.page.url}"

    def search(self, query: str, approve_domain) -> str:
        if not query.strip():
            raise ValueError("Enter a search query.")
        from urllib.parse import quote_plus
        return self.open("https://www.google.com/search?q=" + quote_plus(query), approve_domain)

    def read_page(self) -> str:
        self._require_page()
        title = self.page.title()
        text = self.page.locator("body").inner_text(timeout=5000)
        text = re.sub(r"\n{3,}", "\n\n", text).strip()
        return f"Title: {title}\nURL: {self.page.url}\n\n{text[:MAX_TEXT]}"

    def click_text(self, text: str) -> str:
        self._require_page()
        if not text.strip() or len(text) > 160:
            raise ValueError("Provide a short visible button or link label.")
        target = self.page.get_by_text(text, exact=True).first
        target.click()
        return f"Clicked visible text: {text}"

    def fill_field(self, label: str, value: str) -> str:
        self._require_page()
        if not label.strip() or len(label) > 160:
            raise ValueError("Provide a short field label.")
        if len(value) > 4000:
            raise ValueError("Text entry is limited to 4,000 characters.")
        if re.search(r"password|passcode|one.?time|verification|credit.?card|cvv", label, re.I):
            raise ValueError("Credential and payment fields are blocked.")
        field = self.page.get_by_label(label, exact=False).first
        field.fill(value)
        return f"Filled field labelled: {label}"

    def upload_file(self, label: str, file_path: str, confirm_upload) -> str:
        self._require_page()
        path = Path(file_path).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError("The selected upload file does not exist.")
        if path.stat().st_size > MAX_UPLOAD_BYTES:
            raise ValueError("Uploads are limited to 25 MB.")
        if not confirm_upload(str(path), self.page.url):
            return "Canceled. No file was uploaded."
        chooser_target = self.page.get_by_label(label, exact=False).first
        chooser_target.set_input_files(str(path))
        return f"Selected {path.name} for the upload field. Review the page and submit it yourself."

    def screenshot(self, path="browser_view.png") -> str:
        self._require_page()
        target = str(Path(path).resolve())
        self.page.screenshot(path=target, full_page=False)
        return target


def yes_no(question: str) -> bool:
    return input(question + " [y/N] ").strip().lower() == "y"


def main():
    parser = argparse.ArgumentParser(description="Visible, approval-based Chrome automation")
    parser.add_argument("--profile", default=".browser_profile")
    args = parser.parse_args()
    agent = BrowserAgent(args.profile)
    print("JARVIS Browser Control — visible Chrome session")
    print("Commands: open URL | search QUERY | read | click TEXT | fill LABEL | upload LABEL | screenshot | quit")
    agent.start()
    try:
        while True:
            try:
                raw = input("\njarvis-browser> ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if not raw:
                continue
            command, _, argument = raw.partition(" ")
            try:
                if command == "quit":
                    break
                elif command == "open":
                    print(agent.open(argument, lambda d: yes_no(f"Allow this website domain ({d})?")))
                elif command == "search":
                    print(agent.search(argument, lambda d: yes_no(f"Allow search website ({d})?")))
                elif command == "read":
                    print(agent.read_page())
                elif command == "click":
                    if yes_no(f"Click visible page text '{argument}'?"):
                        print(agent.click_text(argument))
                    else:
                        print("Canceled.")
                elif command == "fill":
                    label = argument
                    value = input("Text to enter (never enter passwords or payment details): ")
                    if yes_no(f"Fill the field '{label}' with the supplied text?"):
                        print(agent.fill_field(label, value))
                    else:
                        print("Canceled.")
                elif command == "upload":
                    label = argument
                    path = input("Full path of file to upload: ")
                    print(agent.upload_file(label, path, lambda p, u: yes_no(f"Upload {p} to {u}?")))
                elif command == "screenshot":
                    print("Screenshot saved:", agent.screenshot())
                else:
                    print("Unknown command.")
            except (ValueError, RuntimeError, OSError, PlaywrightTimeoutError) as exc:
                print("Action failed:", exc)
    finally:
        agent.close()


if __name__ == "__main__":
    main()
