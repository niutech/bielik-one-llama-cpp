from __future__ import annotations

import json
import re
from collections.abc import Sequence
from typing import Any

# Legacy Bielik-One v3.1 control-token sanitizer.
_CONTROL_TOKEN_RE = re.compile(r"<\|[^|\r\n]{1,100}\|>|</?(?:think|s)\s*>", re.IGNORECASE)

WORD_JOINER = "\u2060"
DEFAULT_SPECIAL_STRINGS: tuple[str, ...] = (
    "<|im_start|>",
    "<|im_end|>",
    "<|endoftext|>",
    "<|fim_prefix|>",
    "<|fim_middle|>",
    "<|fim_suffix|>",
    "<tool_call>",
    "</tool_call>",
    "<think>",
    "</think>",
    "<s>",
    "</s>",
)

NATIVE_CHOICE_SYSTEM = (
    "You are a decision model. Read the state and the question, then answer "
    "with the letter of the single best option. Use only the information in the state."
)
NATIVE_LABELS_SYSTEM = (
    "You are a decision model. Read the state and the question, then answer "
    "with the letters of every option that applies. Use only the information in the state."
)
NATIVE_NOUL_SYSTEM = (
    "You are a decision model. Read the state and the question, then answer "
    "yes or no. Use only the information in the state."
)
NATIVE_SCORE_SYSTEM = (
    "You are a decision model. Read the state and the question, then answer "
    "with the score digit. Use only the information in the state."
)
NATIVE_SINGLE_TAIL = "Answer with the letter of the correct option."
NATIVE_LABELS_TAIL = "Answer with the letters of all options that apply."
NATIVE_NOUL_TAIL = "Answer yes or no."
NATIVE_SCORE_TAIL = "Answer with the score digit."
PER_OPTION_DECISION = "Does this candidate belong to the correct answer set?"
SEMANTIC_TYPES = ("noul", "score")


def as_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False)


def span_text(key: str, description: Any) -> str:
    text = as_text(description)
    return text if text.strip() else key


def neutralize_control_tokens(text: str) -> str:
    """Keep untrusted strings literal rather than allowing control-token injection (legacy marker)."""
    return _CONTROL_TOKEN_RE.sub(lambda match: match.group(0).replace("<", "‹").replace(">", "›"), text)


_SORTED_DEFAULT_SPECIALS: tuple[str, ...] = tuple(
    sorted((s for s in DEFAULT_SPECIAL_STRINGS if len(s) > 1), key=len, reverse=True)
)


def neutralize_native_text(text: str, extra_specials: Sequence[str] = ()) -> str:
    """Insert WORD_JOINER after the opening char of any control token, matching bielik-one."""
    specials: Sequence[str]
    if extra_specials:
        specials = sorted(
            {s for s in (*_SORTED_DEFAULT_SPECIALS, *extra_specials) if len(s) > 1},
            key=len,
            reverse=True,
        )
    else:
        specials = _SORTED_DEFAULT_SPECIALS
    for special in specials:
        if special in text:
            text = text.replace(special, special[0] + WORD_JOINER + special[1:])
    # Also neutralize any arbitrary <|...|> or </?think> / </?s> tags not in DEFAULT_SPECIAL_STRINGS.
    return _CONTROL_TOKEN_RE.sub(lambda m: m.group(0)[0] + WORD_JOINER + m.group(0)[1:], text)


def _clean(value: Any) -> str:
    return neutralize_control_tokens(as_text(value)).strip()


def native_system_prompt(question_type: str) -> str:
    if question_type == "noul":
        return NATIVE_NOUL_SYSTEM
    if question_type == "score":
        return NATIVE_SCORE_SYSTEM
    if question_type == "labels":
        return NATIVE_LABELS_SYSTEM
    return NATIVE_CHOICE_SYSTEM


def _render_native_user_body(
    *,
    state_str: str,
    instructions_str: str,
    question_type: str,
    options: Sequence[tuple[str, Any]],
    labels: Sequence[str] | None,
) -> str:
    if question_type in SEMANTIC_TYPES:
        lines = [f"{key}: {span_text(key, desc)}" for key, desc in options]
        tail = NATIVE_NOUL_TAIL if question_type == "noul" else NATIVE_SCORE_TAIL
    else:
        if labels is None or len(labels) != len(options):
            raise ValueError("choice/labels prompts require one label symbol per option")
        lines = [f"{labels[i]}. {key}: {span_text(key, desc)}" for i, (key, desc) in enumerate(options)]
        tail = NATIVE_LABELS_TAIL if question_type == "labels" else NATIVE_SINGLE_TAIL

    context = (
        f"State:\n{state_str}\n\n"
        if state_str.strip() and state_str.strip() != instructions_str.strip()
        else ""
    )
    return f"{context}Question: {instructions_str}\n\nOptions:\n" + "\n".join(lines) + "\n\n" + tail


def render_native_messages(
    *,
    question_id: str,
    state: Any,
    instructions: Any,
    question_type: str,
    options: Sequence[tuple[str, Any]],
    labels: Sequence[str] | None = None,
    canonical_options: Sequence[tuple[str, Any]] | None = None,
    questions_preview: Sequence[dict[str, Any]] | None = None,
    read_twice: bool = False,
    questions_before_state: bool = False,
    extra_specials: Sequence[str] = (),
) -> list[dict[str, str]]:
    """Build ChatML messages matching speakleash/bielik-one native Bielik 3.2 format."""
    state_str = as_text(state)
    instructions_str = as_text(instructions)
    system_msg = native_system_prompt(question_type)

    def _build_content(opts: Sequence[tuple[str, Any]]) -> tuple[str, str]:
        user_text = _render_native_user_body(
            state_str=state_str,
            instructions_str=instructions_str,
            question_type=question_type,
            options=opts,
            labels=labels,
        )
        body, tail = user_text.rsplit("\n\n", 1)
        if questions_before_state:
            preview = list(questions_preview) if questions_preview else [
                {
                    "id": question_id,
                    "type": question_type,
                    "instructions": instructions_str,
                    "options": {k: as_text(v) for k, v in opts},
                }
            ]
            body = (
                "Questions for this state:\n"
                + json.dumps(preview, ensure_ascii=False)
                + "\n\n"
                + body
                + "\n\nTarget question: "
                + json.dumps(question_id, ensure_ascii=False)
            )
        return body, tail

    content, tail = _build_content(options)
    if read_twice:
        if (
            question_type in SEMANTIC_TYPES
            and canonical_options is not None
            and list(canonical_options) != list(options)
        ):
            first_content, _ = _build_content(canonical_options)
        else:
            first_content = content
        content = first_content + "\n\nRead the input again:\n" + content

    safe_user = neutralize_native_text(content + "\n\n" + tail, extra_specials=extra_specials)
    return [
        {"role": "system", "content": system_msg},
        {"role": "user", "content": safe_user},
    ]


def render_native_prompt(
    *,
    question_id: str,
    state: Any,
    instructions: Any,
    question_type: str,
    options: Sequence[tuple[str, Any]],
    labels: Sequence[str] | None = None,
    canonical_options: Sequence[tuple[str, Any]] | None = None,
    questions_preview: Sequence[dict[str, Any]] | None = None,
    read_twice: bool = False,
    questions_before_state: bool = False,
    bos_token: str = "<s>",
    empty_think: bool = True,
    extra_specials: Sequence[str] = (),
) -> str:
    """Render the complete native Bielik 3.2 ChatML prompt string up to the answer token."""
    chat = render_native_messages(
        question_id=question_id,
        state=state,
        instructions=instructions,
        question_type=question_type,
        options=options,
        labels=labels,
        canonical_options=canonical_options,
        questions_preview=questions_preview,
        read_twice=read_twice,
        questions_before_state=questions_before_state,
        extra_specials=extra_specials,
    )
    prefix = bos_token or ""
    body = "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in chat)
    suffix = "<|im_start|>assistant\n" + ("<think></think>" if empty_think else "")
    return prefix + body + suffix


def render_decision_prompt_parts(
    *,
    state: Any,
    instructions: Any,
    options: Sequence[tuple[str, Any]],
    question_type: str,
    candidate: tuple[str, Any] | None = None,
    context_options: Sequence[tuple[str, Any]] | None = None,
    read_twice: bool = False,
    questions_before_state: bool = False,
) -> tuple[str, str]:
    """Legacy Bielik-One v3.1 prompt builder retained for v3.1 GGUF compatibility."""
    state_text = _clean(state)
    instruction_text = _clean(instructions)
    visible_options = context_options if candidate is not None and context_options is not None else options

    header = (
        "<s><|im_start|>user\n"
        "Read the state and answer the decision question using the available options.\n"
        "Do not explain your answer. Select only from the options provided.\n\n"
    )
    state_block = f"STATE:\n{state_text}"
    if read_twice:
        state_block += f"\n\n{state_text}"

    question_lines = ["QUESTION:", instruction_text, "", "OPTIONS:"]
    for index, (key, description) in enumerate(visible_options):
        desc = _clean(description) if description is not None else key
        if not desc:
            desc = key
        question_lines.append(f"{index}. {key}: {desc}")

    if candidate is not None:
        key, description = candidate
        desc = _clean(description) if description is not None else key
        question_lines.extend(
            [
                "",
                f"CANDIDATE: {key}: {desc}",
                "Does this candidate belong to the correct answer set?",
            ]
        )
    elif question_type == "labels":
        question_lines.extend(["", "For each option, assess independently whether it belongs to the correct answer set."])
    elif question_type == "score":
        question_lines.extend(
            [
                "",
                "The options represent ordered levels from lowest to highest in the original request, "
                "regardless of their displayed order.",
            ]
        )

    question_block = "\n".join(question_lines)
    if questions_before_state:
        prefix = header
        suffix_body = question_block + "\n\n" + state_block
    else:
        prefix = header + state_block + "\n\n"
        suffix_body = question_block

    suffix = suffix_body + "<|im_end|>\n<|im_start|>assistant\n"
    return prefix, suffix


def render_decision_prompt(
    *,
    state: Any,
    instructions: Any,
    options: Sequence[tuple[str, Any]],
    question_type: str,
    candidate: tuple[str, Any] | None = None,
    context_options: Sequence[tuple[str, Any]] | None = None,
    read_twice: bool = False,
    questions_before_state: bool = False,
) -> str:
    """Render a complete legacy v3.1 prompt (convenience wrapper used by tests/tools)."""
    prefix, suffix = render_decision_prompt_parts(
        state=state,
        instructions=instructions,
        options=options,
        question_type=question_type,
        candidate=candidate,
        context_options=context_options,
        read_twice=read_twice,
        questions_before_state=questions_before_state,
    )
    return prefix + suffix
