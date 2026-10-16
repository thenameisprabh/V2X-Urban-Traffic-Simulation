"""
Safe, read-only trace of the AI provider path, following the server's own
start-up order: .env -> get_provider() -> ScenarioInterpreter.provider ->
_attach_ai_stack -> AIRuntime.llm. Prints PRESENT/MISSING for credentials,
never a value. Exit code 0 always; the verdict is in the output.
"""
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

SECRET = ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "OPENAI_API_KEY",
          "OPENROUTER_API_KEY", "ANTHROPIC_IDENTITY_TOKEN")
PLAIN = ("OPENAI_BASE_URL", "OPENROUTER_BASE_URL", "ANTHROPIC_BASE_URL",
         "KESKUSTORI_AI_PROVIDER", "KESKUSTORI_AI_STRUCTURED_OUTPUT",
         "KESKUSTORI_AI_MAX_REQUESTS", "KESKUSTORI_AI_CADENCE_HZ",
         "KESKUSTORI_AI_MODEL", "MODEL", "KESKUSTORI_AI_EFFORT",
         "KESKUSTORI_AI_TIMEOUT_S", "KESKUSTORI_AI_DECISIONS",
         "KESKUSTORI_AI_STACK", "KESKUSTORI_AI_FALLBACKS")


def env_report(label):
    out = {k: ("PRESENT" if os.environ.get(k) else "MISSING") for k in SECRET}
    out.update({k: os.environ.get(k) or None for k in PLAIN})
    return {"stage": label, **out}


def main():
    report = {"cwd": os.getcwd()}
    env_file = ROOT / ".env"
    keys = []
    if env_file.is_file():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            s = line.strip()
            if s and not s.startswith("#") and "=" in s:
                keys.append(s.split("=", 1)[0].strip())
    report["env_file"] = {"path": str(env_file), "exists": env_file.is_file(),
                          "bytes": env_file.stat().st_size if env_file.is_file() else None,
                          "keys": keys}
    report["before_dotenv"] = env_report("process env before .env")

    from src.ai.provider import AnthropicProvider, get_provider, load_dotenv
    loaded = load_dotenv()
    report["dotenv_loaded_keys"] = loaded
    report["after_dotenv"] = env_report("after load_dotenv()")

    probe = AnthropicProvider()
    report["anthropic_probe"] = {k: v for k, v in probe.describe().items()
                                 if k != "import_error"}
    provider = get_provider()
    report["get_provider"] = {"class": type(provider).__name__,
                              "describe": provider.describe()}

    from src.ai.runtime import AIRuntime
    from src.road_network import RoadNetwork
    import contextlib
    import io
    with contextlib.redirect_stdout(io.StringIO()):
        rn = RoadNetwork()
        rn.load_from_json(str(ROOT / "data" / "maps" / "keskustori.json"))
    rt = AIRuntime(rn, provider=provider)
    st = rt.status()
    report["runtime"] = {k: st.get(k) for k in (
        "mode", "provider", "model", "provider_available", "provider_state",
        "provider_error", "unavailable_reason", "connected")}
    report["runtime"]["llm_policy_constructed"] = rt.llm is not None
    text = json.dumps(report, indent=2, default=str)
    # belt and braces: no secret VALUE may appear in this output
    for k in SECRET:
        v = os.environ.get(k)
        if v and v in text:
            text = text.replace(v, "[redacted]")
    print(text)


if __name__ == "__main__":
    main()
