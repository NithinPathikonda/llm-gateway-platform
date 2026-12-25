"""The public home page: what this site is, and links to the parts people can open."""

from __future__ import annotations

from fastapi.responses import HTMLResponse

REPO_URL = "https://github.com/NithinPathikonda/llm-gateway-platform"

# The page has no scripts and loads nothing, so the browser is told to block everything else.
HOME_HEADERS = {
    "Content-Security-Policy": (
        "default-src 'none'; style-src 'unsafe-inline'; base-uri 'none'; "
        "form-action 'none'; frame-ancestors 'none'"
    ),
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
}

HOME_HTML = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Tomato AI Platform</title>
<style>
body {{ margin: 0; background: #f8f9fd; color: #1a1a2b; font: 17px/1.55 system-ui, sans-serif; }}
main {{ max-width: 680px; margin: 0 auto; padding: 48px 20px; }}
h1 {{ margin: 0 0 8px; font-size: 30px; line-height: 1.2; }}
h2 {{ margin: 32px 0 8px; font-size: 20px; }}
ul {{ list-style: none; margin: 24px 0; padding: 0; border-top: 1px solid #dfe1ea; }}
li {{ padding: 14px 0; border-bottom: 1px solid #dfe1ea; }}
a {{ color: #a33b12; font-weight: 600; }}
li span {{ display: block; color: #55566a; }}
pre {{ background: #fff; border: 1px solid #dfe1ea; border-radius: 6px; padding: 14px;
      font-size: 14px; white-space: pre-wrap; overflow-wrap: anywhere; }}
</style>
</head>
<body>
<main>
<h1>Tomato AI Platform</h1>
<p>One API for many AI models. It switches provider when one fails, controls spending,
hides personal data, and records every request.</p>
<ul>
<li><a href="/agent">Refund agent</a><span>Chat with a demo assistant that uses this gateway</span></li>
<li><a href="/admin">Dashboard</a><span>Requests, spending, prompts and evals. Needs a login</span></li>
<li><a href="{REPO_URL}#readme">Code and setup</a><span>README, test login and architecture</span></li>
<li><a href="/healthz">Health</a><span>Database and Redis status</span></li>
</ul>
<h2>Try the API</h2>
<p>Create a test key, then use this site's address with <code>/v1</code> in any OpenAI client.</p>
<pre>curl -X POST https://THIS-SITE/api/eval/team</pre>
</main>
</body>
</html>
"""


def home_page() -> HTMLResponse:
    """Return the static home page."""
    return HTMLResponse(HOME_HTML, headers=HOME_HEADERS)
