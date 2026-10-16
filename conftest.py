"""
Test-suite guard: no automated test may ever see a real AI credential.

keskustori-v2x/.env can hold a live key (OpenRouter, Anthropic, ...).
get_provider() and server.py load that file, so without this guard any test
that builds a provider -- or imports the server -- would send REAL requests
with the REAL key. This runs before any test module is imported:

  * KESKUSTORI_DOTENV=off makes load_dotenv() skip the project's own .env
    (tests that pass an explicit temporary .env still load it);
  * credential variables already exported in the shell are removed from
    this process.

Tests that need a provider build one explicitly, pointed at a local stub.
"""

import os

os.environ["KESKUSTORI_DOTENV"] = "off"
for _k in ("OPENROUTER_API_KEY", "OPENAI_API_KEY", "ANTHROPIC_API_KEY",
           "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_IDENTITY_TOKEN"):
    os.environ.pop(_k, None)
