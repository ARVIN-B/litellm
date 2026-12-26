import os
import re
import subprocess
import tempfile
from pathlib import Path

import requests
import yaml
from dotenv import load_dotenv
import json

BASE_DIR = Path(__file__).resolve().parent
MODELS_OUTPUT = BASE_DIR / "generated_models.yaml"
ROUTER_OUTPUT = BASE_DIR / "generated_router.yaml"
COMPOSE_FILE = BASE_DIR / "docker-compose.yml"

OPENROUTER_URL = "https://openrouter.ai/api/v1/models"
GROQ_URL = "https://api.groq.com/openai/v1/models"
GEMINI_MODELS_URL = "https://generativelanguage.googleapis.com/v1beta/models"
CHATGPT_MODELS_URL = "https://chatgpt.com/backend-api/codex/models"
CHATGPT_CLIENT_VERSION = "0.162.1"
load_dotenv(BASE_DIR / ".env")

# Groq's models-list API does not currently expose a reliable modality field.
# Exclude known non-chat families; unknown future IDs are considered candidates.
GROQ_NON_CHAT_PATTERNS = (
    "whisper",
    "orpheus",
    "prompt-guard",
    "guard-",
    "speech",
    "transcription",
    "embedding",
    "tts",
)

GROQ_REASONING_MODELS = {
    "openai/gpt-oss-120b",
    "openai/gpt-oss-20b",
    "qwen/qwen3.8-27b",
    # "openai/gpt-oss-20b",
    # "openai/gpt-oss-120b",
}


GPT_PRO_MODELS = {
    "chatgpt-gpt-6-luna",
    # "chatgpt-gpt-6.1-terra",
}

MODEL_TIMEOUT = 12
MODEL_STREAM_TIMEOUT = 10


def fetch_chatgpt_models():
    token_dir = Path(os.getenv("CHATGPT_TOKEN_DIR", BASE_DIR / "chatgpt-auth"))
    auth_file = token_dir / "auth.json"

    if not auth_file.exists():
        raise RuntimeError(f"ChatGPT auth file not found: {auth_file}")

    with auth_file.open(encoding="utf-8") as file:
        auth = json.load(file)

    access_token = auth.get("access_token")
    account_id = auth.get("account_id")

    if not access_token:
        raise RuntimeError("ChatGPT access_token not found in auth.json")

    headers = {
        "Authorization": f"Bearer {access_token}",
        "Accept": "application/json",
    }

    if account_id:
        headers["ChatGPT-Account-ID"] = account_id

    response = requests.get(
        CHATGPT_MODELS_URL,
        headers=headers,
        params={"client_version": CHATGPT_CLIENT_VERSION},
        timeout=30,
    )
    response.raise_for_status()

    payload = response.json()
    models = payload.get("models")

    if not isinstance(models, list):
        raise RuntimeError("Unexpected ChatGPT models API response")

    result = []
    seen = set()

    for model in models:
        model_id = model.get("slug") or model.get("id")

        if not model_id or model_id in seen:
            continue

        if model.get("supported_in_api") is False:
            continue

        seen.add(model_id)
        result.append(model)

    if not result:
        raise RuntimeError("No available ChatGPT models found")

    return result


def require_env(name):
    value = os.getenv(name)
    if not value:
        raise RuntimeError(f"{name} not found in .env")
    return value


def get_json(url, *, headers=None, params=None):
    response = requests.get(url, headers=headers, params=params, timeout=30)
    response.raise_for_status()
    payload = response.json()
    if not isinstance(payload, dict) or not isinstance(payload.get("data"), list):
        raise RuntimeError(f"Unexpected API response from {url}")
    return payload["data"]


def fetch_gemini_models(api_key):
    models = []
    page_token = None
    seen = set()

    while True:
        params = {"pageSize": 1000}

        if page_token:
            params["pageToken"] = page_token

        response = requests.get(
            GEMINI_MODELS_URL,
            headers={"x-goog-api-key": api_key},
            params=params,
            timeout=30,
        )
        response.raise_for_status()

        payload = response.json()

        if not isinstance(payload, dict):
            raise RuntimeError("Unexpected Gemini Models API response")

        page_models = payload.get("models")

        if not isinstance(page_models, list):
            raise RuntimeError("Gemini Models API returned no valid models list")

        for model in page_models:
            name = model.get("name", "")

            if not name.startswith("models/"):
                continue

            model_id = name.split("/", 1)[1]

            methods = model.get("supportedGenerationMethods") or []

            if not model_id.startswith("gemini-"):
                continue

            if "generateContent" not in methods:
                continue

            if model_id in seen:
                continue

            seen.add(model_id)
            models.append(model)

        page_token = payload.get("nextPageToken")

        if not page_token:
            break

    return models


def get_gemini_version(model):
    model_id = model["name"].split("/", 1)[1]

    match = re.match(r"^gemini-(\d+(?:\.\d+)*)(?:-|$)", model_id)

    if not match:
        return ()

    return tuple(int(part) for part in match.group(1).split("."))


def sort_gemini_models(models):
    excluded = ("transcribe", "robotics", "tts")

    eligible = [
        model
        for model in models
        if not any(term in model["name"].lower() for term in excluded)
    ]

    return sorted(
        eligible,
        key=get_gemini_version,
        reverse=True,
    )


def make_gemini_entry(model):
    model_id = model["name"].split("/", 1)[1]

    return {
        "model_name": model_id,
        "litellm_params": {
            "model": "gemini/" + model_id,
            "api_key": "os.environ/GEMINI_API_KEY",
        },
        "model_info": {"discoverable": True},
    }


def test_gemini_model(model_id, api_key):
    """
    Returns True only if the model passes the API test.
    All failures exclude the model.
    Only HTTP 5xx errors get one retry.
    """
    import time

    url = (
        f"https://generativelanguage.googleapis.com/v1beta/models/"
        f"{model_id}:generateContent"
    )

    payload = {
        "contents": [{"parts": [{"text": "Reply with OK"}]}],
        "generationConfig": {"maxOutputTokens": 8},
    }

    headers = {
        "x-goog-api-key": api_key,
        "Content-Type": "application/json",
    }

    for attempt in range(2):
        try:
            response = requests.post(
                url,
                headers=headers,
                json=payload,
                timeout=(10, 45),
            )

            if response.status_code == 200:
                print(f"[PASS] {model_id}")
                return True

            # Only 5xx errors get one retry.
            if 500 <= response.status_code <= 599 and attempt == 0:
                print(
                    f"[RETRY 1/1] {model_id}: "
                    f"HTTP {response.status_code}; waiting 2s"
                )
                time.sleep(2)
                continue

            print(
                f"[FAILED] {model_id}: "
                f"HTTP {response.status_code} - {response.text}"
            )
            return False

        except requests.exceptions.RequestException as exc:
            print(f"[FAILED] {model_id}: {exc}")
            return False

        except Exception as exc:
            print(f"[FAILED] {model_id}: Unexpected error: {exc}")
            return False

    print(f"[FAILED] {model_id}: HTTP 5xx after retry")
    return False


def filter_gemini_models_by_test(models, api_key):
    eligible = []
    failed = []
    skipped = []

    for model in models:
        model_id = model["name"].split("/", 1)[1]

        if "tts" in model_id.lower():
            print(f"[SKIP] {model_id}: TTS model")
            skipped.append(model_id)
            continue

        if test_gemini_model(model_id, api_key):
            eligible.append(model)
        else:
            failed.append(model_id)

    print(
        f"Gemini test results: "
        f"{len(eligible)} passed, "
        f"{len(failed)} failed, "
        f"{len(skipped)} skipped."
    )

    return eligible


def as_float(value, default=1):
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def is_free_text_chat(model):
    pricing = model.get("pricing") or {}
    architecture = model.get("architecture") or {}
    if as_float(pricing.get("prompt")) != 0 or as_float(pricing.get("completion")) != 0:
        return False
    return (
        "text" in (architecture.get("input_modalities") or [])
        and "text" in (architecture.get("output_modalities") or [])
        # and "text->text" in (architecture.get("modality") or [])
    )


def alias_for(provider, model_id):
    return re.sub(
        r"[^A-Za-z0-9_.:-]+",
        "-",
        provider + "-" + model_id.replace("/", "-"),
    ).strip("-")


def fetch_openrouter(api_key, sort, supported_parameters=None):
    params = {"sort": sort, "output_modalities": "text"}
    if supported_parameters:
        params["supported_parameters"] = supported_parameters
    return get_json(
        OPENROUTER_URL,
        headers={"Authorization": f"Bearer {api_key}"},
        params=params,
    )


def make_openrouter_entry(model):
    model_id = model["id"]
    return {
        "model_name": alias_for("or", model_id),
        "litellm_params": {
            "model": "openrouter/" + model_id,
            "api_key": "os.environ/ARVIN_OPENROUTER_API_KEY",
        },
        "model_info": {"discoverable": True},
    }


def make_groq_entry(model, category=None, reasoning_effort=None):
    model_id = model["id"]
    model_name = alias_for("groq", model_id)
    params = {
        "model": "groq/" + model_id,
        "api_key": "os.environ/ARVIN_GROQ_API_KEY",
    }

    if reasoning_effort and model_id in GROQ_REASONING_MODELS:
        params["reasoning_effort"] = reasoning_effort

    if category:
        model_name += "-" + category.lower()

    return {
        "model_name": model_name,
        "litellm_params": params,
        # "model_info": {"discoverable": True},
        "model_info": {"discoverable": not bool(category)},
    }


def make_chatgpt_entry(model):
    model_id = model["slug"] if "slug" in model else model["id"]

    entry = {
        "model_name": f"chatgpt-{model_id}",
        "litellm_params": {
            "model": f"chatgpt/{model_id}",
        },
        "model_info": {
            "discoverable": True,
            "mode": "responses",
        },
    }

    if model.get("display_name"):
        entry["model_info"]["display_name"] = model["display_name"]

    if model.get("context_window"):
        entry["model_info"]["max_input_tokens"] = model["context_window"]

    return entry


def dedupe(entries):
    result, seen = [], set()
    for entry in entries:
        provider_model = entry["litellm_params"]["model"]
        if provider_model not in seen:
            result.append(entry)
            seen.add(provider_model)
    return result


def order_by_ids(models, ordered_ids):
    by_id = {m["id"]: m for m in models}
    result, seen = [], set()
    for model_id in ordered_ids:
        if model_id in by_id and model_id not in seen:
            result.append(by_id[model_id])
            seen.add(model_id)
    result.extend(m for m in models if m["id"] not in seen)
    return result


def write_if_changed(path, content):
    old = path.read_text(encoding="utf-8") if path.exists() else None
    if old == content:
        return False
    fd, temp_name = tempfile.mkstemp(
        prefix=path.name + ".", suffix=".tmp", dir=BASE_DIR, text=True
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as temp_file:
            temp_file.write(content)
        os.replace(temp_name, path)
    finally:
        if os.path.exists(temp_name):
            os.remove(temp_name)
    return True


def main():
    openrouter_key = require_env("ARVIN_OPENROUTER_API_KEY")
    groq_key = require_env("ARVIN_GROQ_API_KEY")
    # require_env("GEMINI_API_KEY")
    gemini_key = require_env("GEMINI_API_KEY")

    print("Fetching OpenRouter rankings and free text-chat models...")
    # These API sorts provide ordered lists; the model endpoint does not need
    # to expose numeric latency/throughput/intelligence fields for us to use them.
    or_latency_raw = fetch_openrouter(openrouter_key, "latency-low-to-high")
    or_throughput_raw = fetch_openrouter(openrouter_key, "throughput-high-to-low")
    or_intelligence_raw = fetch_openrouter(openrouter_key, "intelligence-high-to-low")
    or_reasoning_raw = fetch_openrouter(
        openrouter_key, "intelligence-high-to-low", supported_parameters="reasoning"
    )

    all_or = {}
    for batch in (
        or_latency_raw,
        or_throughput_raw,
        or_intelligence_raw,
        or_reasoning_raw,
    ):
        for model in batch:
            if model.get("id") and is_free_text_chat(model):
                all_or[model["id"]] = model
    if not all_or:
        raise RuntimeError(
            "No eligible free OpenRouter chat models found; existing generated files were kept."
        )

    or_models = list(all_or.values())
    latency_ids = [m.get("id") for m in or_latency_raw]
    throughput_ids = [m.get("id") for m in or_throughput_raw]
    intelligence_ids = [m.get("id") for m in or_intelligence_raw]
    reasoning_ids = [m.get("id") for m in or_reasoning_raw]

    or_latency = order_by_ids(or_models, latency_ids)
    or_throughput = order_by_ids(or_models, throughput_ids)
    or_intelligence = order_by_ids(or_models, intelligence_ids)

    # Balanced is a simple composite ranking: 60% provider intelligence rank,
    # 40% provider throughput rank. Ranks are normalized so missing benchmark
    # data naturally places a model later without inventing a numeric score.
    intelligence_rank = {model_id: i for i, model_id in enumerate(intelligence_ids)}
    throughput_rank = {model_id: i for i, model_id in enumerate(throughput_ids)}

    def balanced_score(model):
        model_id = model["id"]
        intelligence_position = intelligence_rank.get(model_id, len(intelligence_ids))
        throughput_position = throughput_rank.get(model_id, len(throughput_ids))
        intelligence_norm = intelligence_position / max(len(intelligence_ids), 1)
        throughput_norm = throughput_position / max(len(throughput_ids), 1)
        return (0.6 * intelligence_norm) + (0.4 * throughput_norm), model_id

    or_balanced = sorted(or_models, key=balanced_score)
    or_reasoning_models = [m for m in or_models if m["id"] in set(reasoning_ids)]
    or_reasoning = (
        order_by_ids(or_reasoning_models, reasoning_ids)
        if or_reasoning_models
        else or_intelligence
    )

    print("Fetching Groq active models...")
    groq_raw = get_json(GROQ_URL, headers={"Authorization": f"Bearer {groq_key}"})
    groq_models = []
    for model in groq_raw:
        model_id = model.get("id", "")
        if not model_id or model.get("active") is False:
            continue
        if any(p in model_id.lower() for p in GROQ_NON_CHAT_PATTERNS):
            continue
        groq_models.append(model)

    # Groq's models-list API has active/context metadata, but no machine-readable
    # speed score. Context is only used as a deterministic tie-breaker, not as speed.
    groq_models.sort(
        key=lambda m: (int(m.get("context_window") or 0), str(m.get("id") or "")),
        reverse=True,
    )

    or_latency_entries = [make_openrouter_entry(m) for m in or_latency]
    or_throughput_entries = [make_openrouter_entry(m) for m in or_throughput]
    or_intelligence_entries = [make_openrouter_entry(m) for m in or_intelligence]
    or_balanced_entries = [make_openrouter_entry(m) for m in or_balanced]
    or_reasoning_entries = [make_openrouter_entry(m) for m in or_reasoning]
    groq_entries = [make_groq_entry(m) for m in groq_models]

    groq_reasoning_models = [m for m in groq_models if m["id"] in GROQ_REASONING_MODELS]

    def groq_model_size(model):
        match = re.search(r"(\d+(?:\.\d+)?)b", model["id"].lower())
        return float(match.group(1)) if match else 0

    groq_reasoning_ids = {m["id"] for m in groq_reasoning_models}

    # Fast: ابتدا مدل‌های reasoning کوچک‌تر، سپس سایر مدل‌ها
    groq_fast_models = sorted(groq_reasoning_models, key=groq_model_size) + [
        m for m in groq_models if m["id"] not in groq_reasoning_ids
    ]

    # Balanced / Reasoning: ابتدا مدل‌های reasoning بزرگ‌تر،
    # سپس سایر مدل‌های فعال Groq
    groq_large_first_models = sorted(
        groq_reasoning_models, key=groq_model_size, reverse=True
    ) + [m for m in groq_models if m["id"] not in groq_reasoning_ids]

    groq_fast_entries = [make_groq_entry(m, "fast", "low") for m in groq_fast_models]

    groq_balanced_entries = [
        make_groq_entry(m, "balanced", "medium") for m in groq_large_first_models
    ]

    groq_reasoning_entries = [
        make_groq_entry(m, "reasoning", "high") for m in groq_large_first_models
    ]

    print("Fetching Gemini models dynamically...")

    gemini_raw = fetch_gemini_models(gemini_key)

    print("Testing Gemini models against the API...")
    gemini_raw = filter_gemini_models_by_test(
        gemini_raw,
        gemini_key,
    )

    gemini_raw = sort_gemini_models(gemini_raw)

    gemini_entries = [make_gemini_entry(model) for model in gemini_raw]

    print("Fetching ChatGPT models dynamically...")
    chatgpt_raw = fetch_chatgpt_models()
    chatgpt_entries = [make_chatgpt_entry(model) for model in chatgpt_raw]

    chatgpt_models_by_name = {entry["model_name"]: entry for entry in chatgpt_entries}

    if len(GPT_PRO_MODELS) != 1:
        raise RuntimeError("GPT_PRO_MODELS must contain exactly one model.")

    selected_pro_model = next(iter(GPT_PRO_MODELS))

    if selected_pro_model not in chatgpt_models_by_name:
        raise RuntimeError(
            f"GPT Pro model '{selected_pro_model}' is not available in ChatGPT catalog."
        )

    selected_entry = chatgpt_models_by_name[selected_pro_model]

    chatgpt_pro_entry = {
        "model_name": "chatgpt_pro",
        "litellm_params": dict(selected_entry["litellm_params"]),
        "model_info": dict(selected_entry.get("model_info", {})),
    }

    print(f"ChatGPT models discovered: {len(chatgpt_entries)}")
    for entry in chatgpt_entries:
        print(f"  [GPT] {entry['model_name']}")

    def alternate_providers(openrouter_entries, groq_entries):
        result = []

        max_len = max(len(openrouter_entries), len(groq_entries))

        for i in range(max_len):
            if i < len(openrouter_entries):
                result.append(openrouter_entries[i])

            if i < len(groq_entries):
                result.append(groq_entries[i])

        return dedupe(result)

    category_candidates = {
        "AUTO-Fast": alternate_providers(or_latency_entries, groq_fast_entries),
        "AUTO-Balanced": alternate_providers(
            or_balanced_entries, groq_balanced_entries
        ),
        "AUTO-Reasoning": alternate_providers(
            or_reasoning_entries, groq_reasoning_entries
        ),
        # "gemini_models": gemini_entries,
    }

    if gemini_entries:
        category_candidates["gemini_pro"] = gemini_entries

    raw_entries = (
        [make_openrouter_entry(m) for m in or_models]
        + groq_entries
        + groq_fast_entries
        + groq_balanced_entries
        + groq_reasoning_entries
        + gemini_entries
        + chatgpt_entries
        + [chatgpt_pro_entry]
    )

    aliases = [e["model_name"] for e in raw_entries]
    if len(aliases) != len(set(aliases)):
        raise RuntimeError(
            "Generated aliases collided; refusing to replace existing configuration."
        )

    def apply_model_timeouts(entries):
        for entry in entries:
            params = entry.get("litellm_params", {})
            params["timeout"] = MODEL_TIMEOUT
            params["stream_timeout"] = MODEL_STREAM_TIMEOUT

        return entries

    all_model_groups = [
        or_latency_entries,
        groq_fast_entries,
        or_balanced_entries,
        groq_balanced_entries,
        or_reasoning_entries,
        groq_reasoning_entries,
        gemini_entries,
    ]

    for group in all_model_groups:
        apply_model_timeouts(group)

    FALLBACK_COOLDOWN_SECONDS = 60

    auto_entries = []
    fallbacks = []

    for category, candidates in category_candidates.items():

        if not candidates:
            raise RuntimeError(
                f"No candidates for {category}; existing files were kept."
            )

        auto_entries.append(
            {
                "model_name": category,
                "litellm_params": dict(candidates[0]["litellm_params"]),
                "model_info": {
                    "discoverable": True,
                    "allowed_fails": 0,
                    "cooldown_time": FALLBACK_COOLDOWN_SECONDS,
                },
            }
        )

        fallback_names = [candidate["model_name"] for candidate in candidates[1:]]

        if not fallback_names:
            print(f"WARNING: {category} has no fallback candidate.")

        fallbacks.append({category: fallback_names})

    generated_models = raw_entries + auto_entries

    all_aliases = [entry["model_name"] for entry in generated_models]

    if len(all_aliases) != len(set(all_aliases)):
        raise RuntimeError(
            "Generated aliases collided; " "refusing to replace existing configuration."
        )

    max_fallbacks = max(
        (len(names) for entry in fallbacks for names in entry.values()),
        default=0,
    )

    model_yaml = yaml.safe_dump(
        {"model_list": generated_models},
        sort_keys=False,
        allow_unicode=True,
    )

    router_yaml = yaml.safe_dump(
        {
            "router_settings": {
                "fallbacks": fallbacks,
                "num_retries": 0,
                "max_fallbacks": max(1, max_fallbacks),
            }
        },
        sort_keys=False,
        allow_unicode=True,
    )

    # Validate before writing. API errors and empty inventories never overwrite
    # the last known-good configuration.
    if not yaml.safe_load(model_yaml).get("model_list"):
        raise RuntimeError("Generated model list is empty.")
    if not yaml.safe_load(router_yaml)["router_settings"].get("fallbacks"):
        raise RuntimeError("Generated fallback configuration is empty.")

    models_changed = write_if_changed(MODELS_OUTPUT, model_yaml)
    router_changed = write_if_changed(ROUTER_OUTPUT, router_yaml)

    print()
    print("=" * 52)
    print(f"OpenRouter free chat models: {len(or_models)}")
    print(f"Groq active chat candidates: {len(groq_models)}")

    # MARK: Gemini is currently fixed to a single model; this may change in the future.
    print(f"Gemini models: {len(gemini_entries)} (dynamically discovered)")
    print(f"Raw models: {len(raw_entries)}")
    print(f"AUTO groups: {len(auto_entries)}")
    print("=" * 52)

    print(f"ChatGPT models: {len(chatgpt_entries)} (dynamically discovered)")

    if models_changed or router_changed:
        print(
            "Generated configuration changed; recreating LiteLLM to apply config and mounts..."
        )
        subprocess.run(
            [
                "docker",
                "compose",
                "-f",
                str(COMPOSE_FILE),
                "up",
                "-d",
                "--force-recreate",
                "litellm",
            ],
            cwd=BASE_DIR,
            check=True,
        )
        print("LiteLLM restarted.")
    else:
        print("No model or fallback changes detected; restart not required.")


if __name__ == "__main__":
    main()
