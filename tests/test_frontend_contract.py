from html.parser import HTMLParser
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]


class IdCollector(HTMLParser):
    def __init__(self):
        super().__init__()
        self.ids = []
    def handle_starttag(self, tag, attrs):
        self.ids.extend(value for key, value in attrs if key == "id")


def test_frontend_static_dom_selectors_exist_and_ids_are_unique():
    html = (ROOT / "app" / "index.html").read_text(encoding="utf-8")
    js = (ROOT / "app" / "app.js").read_text(encoding="utf-8")
    parser = IdCollector()
    parser.feed(html)
    html_ids = parser.ids
    assert len(html_ids) == len(set(html_ids)), "Duplicate HTML id attributes"

    selectors = set(re.findall(r'\$\(["\']([^"\']+)["\']\)', js))
    # "pending" is created dynamically by send(), not declared in the HTML.
    missing = selectors - set(html_ids) - {"pending"}
    assert not missing, f"JavaScript references missing DOM ids: {sorted(missing)}"


def test_setup_installs_cpu_torch_before_project_requirements():
    setup = (ROOT / "setup.bat").read_text(encoding="utf-8")
    cpu_install = setup.index("https://download.pytorch.org/whl/cpu")
    requirements_install = setup.index("pip install -r requirements.txt")
    assert cpu_install < requirements_install



def test_local_ui_server_binds_only_to_loopback():
    start = (ROOT / "start.bat").read_text(encoding="utf-8")
    assert "--bind 127.0.0.1" in start
