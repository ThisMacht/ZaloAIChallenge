"""Fit business evidence to the actual chat budget without truncating instructions or questions."""

from __future__ import annotations

import re
from typing import Any

from datamate.agent.knowledge_graph import normalized


def _smaller_systems(system: str, question: str):
    """Drop optional examples first, then retain whole table definitions in relevance order."""
    before, marker, schema = system.rpartition("\n## Compiled DuckDB Schema & Shadow Columns\n")
    if not marker:
        return
    schema, sep, suffix = schema.partition("\n## ")
    suffix = sep + suffix
    schema = re.sub(r"(?m)^- \*\*Sample Row 1\*\*: .*?\n", "", schema)
    if "- **Sample Row 1**" in system:
        yield before + marker + schema + suffix

    before = before.partition("\n## Business `README.md`\n")[0]
    prefix = before + "\nCompact schema. Inspect information_schema for omitted details." + marker
    tables = []
    for block in re.split(r"(?m)(?=^### )", schema):
        if block.startswith("### "):
            lines = block.splitlines()
            columns = [line for line in lines if line.startswith((
                "- **Raw Columns", "- **Typed Shadow Columns", "- **Columns (DuckDB types",
            ))]
            tables.append("\n".join([lines[0], *columns]))
    if not tables:
        return
    yield prefix + "\n".join(tables) + suffix
    question = question.rpartition("**Question**:")[-1].partition("Write the ```python")[0]
    terms = set(normalized(question).split())
    tables.sort(key=lambda table: len(terms.intersection(normalized(table).split())), reverse=True)
    while len(tables) > 1:
        tables = tables[:len(tables) // 2]
        yield prefix + "\n".join(tables) + suffix
    yield prefix + tables[0].splitlines()[0] + suffix


def prepare_chat_prompts(
    tokenizer: Any,
    conversations: list[list[dict[str, str]]],
    *,
    input_budget: int,
    enable_thinking: bool,
    add_generation_prompt: bool = True,
    prompt_suffix: str = "",
) -> tuple[list[tuple[int, str]], list[str]]:
    """Preserve batch indices and check each rendered prompt, including repair history."""
    def render(messages):
        kwargs = {"tokenize": False, "add_generation_prompt": add_generation_prompt}
        try:
            prompt = tokenizer.apply_chat_template(
                messages, **kwargs, enable_thinking=enable_thinking and len(messages) <= 2
            )
        except TypeError:
            prompt = tokenizer.apply_chat_template(messages, **kwargs)
        prompt += prompt_suffix
        return prompt, len(tokenizer.encode(prompt, add_special_tokens=False))

    accepted: list[tuple[int, str]] = []
    outputs = [""] * len(conversations)
    for index, messages in enumerate(conversations):
        prompt, size = render(messages)
        if size > input_budget and len(messages) >= 2 and messages[0]["role"] == "system":
            for system in _smaller_systems(messages[0]["content"], messages[1]["content"]):
                prompt, size = render([{**messages[0], "content": system}, *messages[1:]])
                if size <= input_budget:
                    break
        if size > input_budget:
            reason = (
                f"Context budget exceeded: prompt has {size} tokens; "
                f"{input_budget} input tokens available after reserving generation. "
                "Rulebook and question were preserved; inference was skipped."
            )
            outputs[index] = f"```python\nraise ValueError({reason!r})\n```"
        else:
            accepted.append((index, prompt))
    return accepted, outputs
