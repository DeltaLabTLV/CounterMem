from tools.anthropic_cached_chat import build_cached_payload, MIN_CACHE_TOKENS_SONNET


def test_build_cached_payload_attaches_cache_control_to_long_system():
    long_system = "This is a long rubric. " * 200  # ~4600 chars, > 1024 tokens
    payload = build_cached_payload(
        model="claude-sonnet-4-6",
        system=long_system,
        user_prompt="hello",
        max_tokens=100,
        temperature=0.0,
    )
    assert isinstance(payload["system"], list)
    assert payload["system"][0]["type"] == "text"
    assert payload["system"][0]["cache_control"] == {"type": "ephemeral"}
    assert payload["system"][0]["text"] == long_system


def test_build_cached_payload_skips_cache_for_short_system():
    short_system = "short rubric"
    payload = build_cached_payload(
        model="claude-sonnet-4-6",
        system=short_system,
        user_prompt="hello",
        max_tokens=100,
        temperature=0.0,
    )
    assert isinstance(payload["system"], str)
    assert payload["system"] == short_system


def test_min_cache_tokens_sonnet_is_1024():
    assert MIN_CACHE_TOKENS_SONNET == 1024


def test_build_cached_payload_user_prompt_in_messages():
    payload = build_cached_payload(
        model="claude-sonnet-4-6",
        system="short",
        user_prompt="my question",
        max_tokens=50,
        temperature=0.0,
    )
    assert payload["messages"] == [{"role": "user", "content": "my question"}]
    assert payload["max_tokens"] == 50
    assert payload["temperature"] == 0.0


def test_cached_chat_anthropic_wraps_chatanthropic():
    """CachedChatAnthropic instantiates and exposes a chat-like interface."""
    from tools.anthropic_cached_chat import CachedChatAnthropic
    chat = CachedChatAnthropic(model="claude-sonnet-4-6", temperature=0.0, max_tokens=512)
    assert hasattr(chat, "invoke")
    assert hasattr(chat, "model")
    assert chat.model == "claude-sonnet-4-6"
