"""A: solo agent codes directly; B: solo agent plans then codes; C: planner hands off plan to coder."""

import ast
import re

from .mbpp import build_prompt

PLANNER_SYSTEM_PROMPT = (
    "You are a precise senior Python architect writing an implementation specification "
    "for a Python developer who will NOT see the original problem statement or test suite. "
    "Keep your plan concise, self-contained, exact, and unambiguous. "
    "Always preserve the exact case-sensitive function name character-for-character."
)

SOLO_PLANNER_SYSTEM_PROMPT = (
    "You are an expert Python 3 programmer. "
    "Write a very short, accurate implementation plan before writing code. "
    "Always copy the function name character-for-character with exact capitalization. "
    "Do not write Python solution code yet during the planning step."
)

CODER_SYSTEM_PROMPT = (
    "You are an expert Python 3 programmer. "
    "Write clean, general, bug-free Python code that strictly matches the exact case-sensitive "
    "function name, parameter count and order, return type, and edge cases. "
    "Never rename or change the capitalization of the required function name. "
    "Always include every `import` statement (such as `import math`, `import re`) used in your code. "
    "Before answering, check that every name you use is defined in your code or imported: "
    "if you call `math.`, `re.`, `collections.` or any other module, its `import` must be at the top. "
    "Respond with exactly one ```python code block with no explanations, test assertions, or example calls."
)

SOLO_PLANNING_INSTRUCTION = """\
Write a very short implementation plan (4-6 bullet lines, under 80 words total).
- Signature (line 1): The exact signature as plain text, e.g. `def my_Func(a, b):`, with the function name copied verbatim from ONE `assert` call (preserve uppercase and lowercase letters exactly) and one parameter per argument in that call.
- Return & Imports: Exact return type/format, formula or regex rule, and any needed stdlib `import`s (e.g. `math`, `re`).
- Logic: 2-3 brief algorithm steps and key edge cases.
- Check: Before finalizing, mentally run your formula or rule on every `assert` input; if any result differs from the expected output, fix the plan (prefer the simplest rule that matches all tests).
Do NOT write Python code blocks or long explanations (the one-line signature on line 1 is allowed).
"""

HANDOFF_PLANNING_INSTRUCTION = """\
Write a concise, self-contained implementation plan for a Python coder who will ONLY see your plan (not the task statement or test code).

CRITICAL:
- Line 1 of your plan must be the exact signature as plain text, e.g. `def my_Func(a, b):`, copied from the tests.
- Copy the exact function name verbatim from the `assert` calls, preserving uppercase and lowercase letters exactly. Never rename or lowercase it.
- Count the exact number of arguments passed to ONE function call in the `assert` tests (e.g., 1 argument -> 1 parameter; 2 arguments -> 2 parameters). Never invent extra parameters or combine arguments across multiple test calls.

Use these exact sections (under 200 words):

1. Exact Function Signature (case-sensitive):
   - Exact function name copied verbatim from the tests, exact parameter count matching a single test call, and each parameter's type and meaning.
2. Return Contract & Imports:
   - Exact return type/literals, formula (`/` vs `//`) or regex rule, and every required stdlib module (e.g. `math`, `re`, or "None").
3. Algorithm & Edge Cases:
   - Short numbered steps and key edge cases.
4. Expected Input -> Output Examples:
   - Concrete inputs and exact expected outputs (with Python types/quotes) for every supplied case.

Rules:
- Do NOT write Python code blocks, raw `assert` statements, or copy the prompt verbatim (the one-line signature on line 1 is allowed).
- Ensure sections 1-3 match every example in section 4.
- Check: Before finalizing, mentally run your formula or rule on every `assert` input; if any result differs from the expected output, fix the plan (prefer the simplest rule that matches all tests).
"""

CODING_INSTRUCTION_A = (
    "Implement the complete, general Python solution.\n"
    "- CRITICAL: Copy the exact function name verbatim from the `assert` tests, preserving uppercase and lowercase letters exactly.\n"
    "- Match the exact parameter count/order of a single test call and return types; solve the general problem including edge cases (do not hardcode test inputs).\n"
    "- Include every required `import` statement (e.g. `import math`, `import re`) at the top of the code block.\n"
    "- Return ONLY one ```python code block with no explanations, assertions, or example calls."
)

CODING_INSTRUCTION_B = (
    "Now write the complete, general Python solution.\n"
    "- CRITICAL: Copy the exact function name verbatim from the `assert` tests above, preserving uppercase and lowercase letters exactly, even if the plan above changed its capitalization.\n"
    "- Use the plan above, verifying exact parameter count/order, formula/logic, return types, and edge cases directly against the task and every test assertion. If anything in the plan conflicts with a test, follow the task and tests.\n"
    "- Include every required `import` statement (e.g. `import math`, `import re`) at the top of the code block and do not hardcode test inputs.\n"
    "- Return ONLY one ```python code block with no explanations, assertions, or example calls."
)

CODING_INSTRUCTION_C = (
    "Implement the complete, general Python solution strictly following this plan:\n\n"
    "{plan}\n\n"
    "Requirements:\n"
    "- CRITICAL: Use the signature on line 1 of the plan exactly: same function name, same capitalization, same parameters.\n"
    "- Match the exact parameter count/order, return type, rules, edge cases, and expected input -> output examples in the plan (do not hardcode examples).\n"
    "- Include every required `import` statement (e.g. `import math`, `import re`) at the top of the code block.\n"
    "- Return ONLY one ```python code block with no explanations, assertions, or example calls."
)

_FENCE_RE = re.compile(r"```(?:python|py)?[ \t]*\n(.*?)(?:```|\Z)", re.DOTALL | re.IGNORECASE)
_CODE_START_RE = re.compile(r"^[ \t]*(?:import |from |def |class |@)", re.MULTILINE)
_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)


def strip_thinking(text):
    """Remove <think>...</think> reasoning blocks, keeping only the final answer."""
    cleaned = re.sub(r"</?think>", "", _THINK_RE.sub("", text)).strip()
    return cleaned or re.sub(r"</?think>", "", text).strip()


def _is_pure_imports(block):
    lines = [line.strip() for line in block.splitlines() if line.strip() and not line.strip().startswith("#")]
    return bool(lines) and all(line.startswith(("import ", "from ")) for line in lines)


def _defined_names(block):
    return set(re.findall(r"^[ \t]*(?:def|class)[ \t]+([A-Za-z_]\w*)", block, re.MULTILINE))


def extract_code(text):
    """Extract Python code from a model reply, handling multiple/cased fences and stray prose."""
    blocks = [block.strip() for block in _FENCE_RE.findall(text) if block.strip()]
    if blocks:
        def_indices = [i for i, block in enumerate(blocks) if _defined_names(block)]
        if not def_indices:
            return blocks[0]
        last_idx = def_indices[-1]
        last_names = _defined_names(blocks[last_idx])
        parts = []
        for i, block in enumerate(blocks[:last_idx]):
            names = _defined_names(block)
            if _is_pure_imports(block) or (names and names.isdisjoint(last_names)):
                parts.append(block)
        parts.append(blocks[last_idx])
        return "\n\n".join(parts)

    stripped = text.strip()
    try:
        ast.parse(stripped)
        return stripped
    except SyntaxError:
        start = _CODE_START_RE.search(stripped)
        return stripped[start.start():] if start else stripped


def setup_a(task, coder, _planner=None):
    """The coding model solves the task directly."""
    messages = [
        {"role": "system", "content": CODER_SYSTEM_PROMPT},
        {"role": "user", "content": build_prompt(task) + "\n" + CODING_INSTRUCTION_A},
    ]
    reply = coder.generate(messages)
    reply["role"] = "coder"
    return {"code": extract_code(reply["text"]), "plan": "", "calls": [reply]}


def setup_b(task, coder, _planner=None):
    """Solo agent sees the task and tests, plans it, and codes it in the same conversation."""
    planning_prompt = build_prompt(task) + "\n" + SOLO_PLANNING_INSTRUCTION
    plan = coder.generate([
        {"role": "system", "content": SOLO_PLANNER_SYSTEM_PROMPT},
        {"role": "user", "content": planning_prompt},
    ])
    plan["role"] = "planner"

    coding_prompt = [
        {"role": "system", "content": CODER_SYSTEM_PROMPT},
        {"role": "user", "content": planning_prompt},
        {"role": "assistant", "content": plan["text"]},
        {"role": "user", "content": CODING_INSTRUCTION_B},
    ]
    reply = coder.generate(coding_prompt)
    reply["role"] = "coder"
    return {"code": extract_code(reply["text"]), "plan": plan["text"], "calls": [plan, reply]}


def setup_c(task, coder, planner):
    """Planner agent sees the task and tests; coding agent sees ONLY the planner's plan."""
    planning_prompt = build_prompt(task) + "\n" + HANDOFF_PLANNING_INSTRUCTION
    plan = planner.generate([
        {"role": "system", "content": PLANNER_SYSTEM_PROMPT},
        {"role": "user", "content": planning_prompt},
    ])
    plan["role"] = "planner"
    clean_plan = strip_thinking(plan["text"])

    coding_prompt = [
        {"role": "system", "content": CODER_SYSTEM_PROMPT},
        {"role": "user", "content": CODING_INSTRUCTION_C.format(plan=clean_plan)},
    ]
    reply = coder.generate(coding_prompt)
    reply["role"] = "coder"
    return {"code": extract_code(reply["text"]), "plan": clean_plan, "calls": [plan, reply]}
