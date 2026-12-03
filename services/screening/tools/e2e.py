"""Drive every screening flow of the local stack in a headless browser, checking each step and keeping
screenshots (light and dark, 1280 and 375 pixels wide) and a video per flow.

    SCREENING_ENV=local uv run python tools/e2e.py <out dir>

Needs the stack from tools/local_stack.sh with the demo data from tools/seed_demo.py. A step that does not reach
its expected state within its time limit stops the run with a screenshot of the page and a non-zero exit.
"""
import re
import subprocess
import sys
from pathlib import Path

from playwright.sync_api import expect, sync_playwright

URL = "http://localhost:5173"
SVC = Path(__file__).resolve().parents[1]
OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "e2e")
WIDE, NARROW = {"width": 1280, "height": 860}, {"width": 375, "height": 812}
LONG = 180_000  # worker steps on a CPU runner

CURSOR = """
window.addEventListener('DOMContentLoaded', () => {
  const c = document.createElement('div');
  c.style.cssText = 'position:fixed;left:0;top:0;width:18px;height:18px;margin:-9px 0 0 -9px;border-radius:50%;' +
    'background:rgba(0,85,162,.35);border:2px solid #0055a2;z-index:2147483647;pointer-events:none;' +
    'transform:translate(-50px,-50px)';
  document.body.appendChild(c);
  document.addEventListener('mousemove',
    e => { c.style.transform = `translate(${e.clientX}px,${e.clientY}px)`; }, true);
});
"""


class Run:
    def __init__(self, browser, name):
        self.name, self.n = name, 0
        self.ctx = browser.new_context(viewport=WIDE, record_video_dir=str(OUT / "video"), record_video_size=WIDE)
        self.ctx.add_init_script(CURSOR)
        self.ctx.add_init_script("try { localStorage.setItem('careers.theme', 'light') } catch (e) {}")
        self.page = self.ctx.new_page()

    def shot(self, label, all_views=False):
        """Screenshot the page; with all_views, also dark and phone width."""
        self.n += 1
        base = OUT / "screens" / f"{self.name}-{self.n:02d}-{label}"
        base.parent.mkdir(parents=True, exist_ok=True)
        self.page.screenshot(path=f"{base}.png", full_page=True)
        if all_views:
            self.page.evaluate("document.documentElement.setAttribute('data-theme', 'dark')")
            self.page.screenshot(path=f"{base}-dark.png", full_page=True)
            self.page.evaluate("document.documentElement.setAttribute('data-theme', 'light')")
            self.page.set_viewport_size(NARROW)
            self.page.screenshot(path=f"{base}-375.png", full_page=True)
            self.page.set_viewport_size(WIDE)

    def sign_in(self, role):
        self.page.goto(f"{URL}/login")
        self.page.get_by_role("button", name=re.compile(f"^{role}")).click()
        self.page.wait_for_load_state("networkidle")

    def nav(self, name):
        self.page.locator(f'a:visible:has-text("{name}")').first.click()
        self.page.wait_for_load_state("networkidle")

    def close(self):
        video = self.page.video
        self.ctx.close()
        Path(video.path()).rename(OUT / "video" / f"{self.name}.webm")


def candidate_skills(browser, files):
    r = Run(browser, "1-candidate-skills")
    p = r.page
    r.sign_in("Candidate")
    r.nav("Resumes")
    with p.expect_file_chooser() as fc:
        p.get_by_role("button", name="Upload resume").click()
    fc.value.set_files(str(files / "resume_10015.docx"))
    r.nav("Skills")
    expect(p.get_by_text(re.compile(r"\d+ skills found"))).to_be_visible(timeout=LONG)
    expect(p.get_by_text("on Wikipedia").first).to_be_visible(timeout=LONG)  # agent U's resolved terms
    r.shot("skills", all_views=True)
    first = p.get_by_role("button", name="Hide").first
    first.click()
    expect(p.get_by_text(re.compile(r"Hidden skills"))).to_be_visible()
    r.shot("skill-hidden")
    expect(p.get_by_text("We read these details from your resume")).to_be_visible(timeout=LONG)
    r.shot("profile-suggestion", all_views=True)
    r.close()


def candidate_apply(browser):
    r = Run(browser, "2-candidate-apply")
    p = r.page
    r.sign_in("Candidate")
    r.nav("Jobs")
    p.get_by_text("Senior Mechanical/HVAC Engineer").first.click()
    p.get_by_role("button", name=re.compile("Apply with my resume")).click()
    expect(p.get_by_role("dialog")).to_be_visible()
    r.shot("notice", all_views=True)
    p.get_by_role("button", name="I understand, apply").click()
    p.get_by_role("link", name="See how your resume covers this job").click()
    expect(p.get_by_role("button", name="Why").first).to_be_visible(timeout=LONG)
    r.shot("applications", all_views=True)
    p.get_by_role("button", name="Why").first.click()
    expect(p.get_by_role("dialog")).to_be_visible()
    r.shot("explanation", all_views=True)
    p.get_by_role("dialog").get_by_role("button", name="Close").last.click()
    p.get_by_role("button", name="Ask for a review").first.click()
    p.get_by_role("dialog").locator("textarea").fill("Please look at my HVAC design experience again.")
    p.get_by_role("dialog").get_by_role("button", name="Send").click()
    r.shot("review-request")
    r.close()


def employer_post(browser, files):
    r = Run(browser, "3-employer-post")
    p = r.page
    r.sign_in("Employer")
    r.nav("Company")
    p.get_by_role("button", name="Post a job").click()
    p.get_by_label("Title").fill("Failure Analysis Engineer")
    p.get_by_label("Location").last.fill("San Jose, CA")
    p.get_by_label("Description").fill((files / "job_36044.txt").read_text())
    p.get_by_placeholder("e.g. Python").first.fill("Root cause analysis")
    p.get_by_role("button", name="Save as draft").click()
    row = p.locator("li", has_text="Failure Analysis Engineer")
    row.get_by_role("button", name="Publish").click()
    expect(p.get_by_text(re.compile("requirements", re.I)).first).to_be_visible()
    r.shot("publish-needs-requirements")
    p.get_by_role("link", name="Review requirements").click()
    save = p.get_by_role("button", name=re.compile(r"^Save \d+ requirements"))
    expect(save.first).to_be_visible(timeout=LONG)
    r.shot("requirements-review", all_views=True)
    save.first.click()
    p.get_by_role("dialog").get_by_role("button", name="Save").click()
    expect(p.get_by_text("In use now")).to_be_visible(timeout=60_000)
    r.shot("requirements-saved")
    r.nav("Company")
    p.locator("li", has_text="Failure Analysis Engineer").get_by_role("button", name="Publish").click()
    subprocess.run(["uv", "run", "python", "tools/seed_demo.py", "--apply", "36044"], cwd=SVC, check=True,
                   env={**__import__("os").environ, "SCREENING_ENV": "local"}, capture_output=True)
    p.locator("li", has_text="Failure Analysis Engineer").get_by_role("link", name="Applicants").click()
    expect(p.get_by_role("button", name="Explain")).to_have_count(5, timeout=LONG * 2)
    r.shot("applicants-ranked", all_views=True)
    p.get_by_role("combobox", name=re.compile("Status of")).first.select_option("shortlisted")
    p.get_by_role("button", name="Explain").first.click()
    expect(p.get_by_role("dialog")).to_be_visible()
    r.shot("applicant-explanation", all_views=True)
    r.close()


def employer_answer(browser):
    r = Run(browser, "4-employer-review-request")
    p = r.page
    r.sign_in("Employer")
    r.nav("Company")
    p.locator("li", has_text="Senior Mechanical/HVAC Engineer").get_by_role("link", name="Applicants").click()
    expect(p.get_by_role("button", name="Explain").first).to_be_visible(timeout=LONG)
    r.shot("hvac-applicants")
    rows = p.get_by_role("button", name="Explain")
    for i in range(rows.count()):
        rows.nth(i).click()
        if p.get_by_role("dialog").get_by_text("Please look at my HVAC").count():
            break
        p.get_by_role("dialog").get_by_role("button", name="Close").last.click()
    p.get_by_role("dialog").locator("textarea").fill("We reviewed it and moved you to reviewing.")
    p.get_by_role("dialog").get_by_role("button", name="Send answer").click()
    r.shot("review-answered")
    r.close()


def admin(browser):
    r = Run(browser, "5-admin")
    p = r.page
    r.sign_in("Admin")
    p.goto(f"{URL}/admin")
    expect(p.get_by_text("Versions")).to_be_visible()
    r.shot("admin", all_views=True)
    r.close()


def logs_hold_no_resume_text():
    """No service log may contain a sentence of a resume the flows uploaded."""
    import pandas as pd
    texts = pd.read_parquet(SVC / "fixtures" / "parity" / "resumes.parquet").set_index("id").text
    sentences = {line.strip() for rid in ("10015", "3207", "3487", "1575", "4303", "988")
                 for line in texts[rid].splitlines() if len(line.strip()) > 40}
    logs = "\n".join(p.read_text(errors="replace") for p in (SVC / ".data" / "logs").glob("*.log"))
    found = [s for s in sentences if s in logs]
    if found:
        raise SystemExit(f"{len(found)} resume sentences appear in the service logs, e.g. {found[0][:60]!r}")
    print(f"logs checked: none of {len(sentences)} resume sentences appear")


def main():
    files = OUT / "files"
    subprocess.run(["uv", "run", "python", "tools/seed_demo.py", "--docx", str(files)], cwd=SVC, check=True,
                   env={**__import__("os").environ, "SCREENING_ENV": "local"})
    flows = [lambda b: candidate_skills(b, files), candidate_apply, lambda b: employer_post(b, files),
             employer_answer, admin]
    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        for flow in flows:
            try:
                flow(browser)
            except Exception:
                for ctx in browser.contexts:
                    for page in ctx.pages:
                        page.screenshot(path=str(OUT / "failed.png"), full_page=True)
                raise
        browser.close()
    logs_hold_no_resume_text()
    print(f"every flow passed; screenshots and videos in {OUT}")


if __name__ == "__main__":
    main()
