#!/usr/bin/env python3
from __future__ import annotations

import re
from typing import Any, Optional

import dpo


HH_TURN_RE = re.compile(r"(?:^|\n\n)(Human|Assistant):")


def hh_prompt_to_messages(prompt: str) -> Optional[list[dict[str, str]]]:
    """Convert an HH-RLHF transcript ending in `Assistant:` to chat messages."""
    text = prompt.strip()
    turns = list(HH_TURN_RE.finditer(text))
    if not turns or turns[0].group(1) != "Human" or turns[0].start() != 0:
        return None

    messages: list[dict[str, str]] = []
    for index, turn in enumerate(turns):
        end = turns[index + 1].start() if index + 1 < len(turns) else len(text)
        content = text[turn.end():end].strip()
        if content:
            messages.append(
                {
                    "role": "user" if turn.group(1) == "Human" else "assistant",
                    "content": content,
                }
            )

    if not messages or messages[-1]["role"] != "user":
        return None
    return messages


def normalize_prompt_to_messages(prompt_field: Any) -> Optional[list[dict[str, str]]]:
    if isinstance(prompt_field, str):
        if not prompt_field.strip():
            return None
        return hh_prompt_to_messages(prompt_field) or [
            {"role": "user", "content": prompt_field.strip()}
        ]

    if isinstance(prompt_field, list):
        messages: list[dict[str, str]] = []
        for message in prompt_field:
            if not isinstance(message, dict):
                return None
            role = message.get("role")
            content = message.get("content")
            if role not in {"system", "user", "assistant"} or not isinstance(content, str):
                return None
            if content.strip():
                messages.append({"role": role, "content": content.strip()})
        return messages or None

    return None


def require_native_chat_template(tokenizer: Any) -> None:
    if not tokenizer.chat_template:
        raise ValueError(
            f"Tokenizer {tokenizer.name_or_path!r} has no native chat template; "
            "chat-based DPO requires one."
        )


def main() -> None:
    dpo.normalize_prompt_to_messages = normalize_prompt_to_messages
    dpo.ensure_chat_template = require_native_chat_template
    dpo.chat_terminator = dpo.eos_terminator
    dpo.main()


if __name__ == "__main__":
    main()
