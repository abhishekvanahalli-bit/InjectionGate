"""Layer 1 - rules.

Fast, explainable regex rules for well-known attack phrases.
Design choice: each rule needs SEVERAL words together (for example "ignore" +
"previous" + "instructions"), not one scary word. A single word like "ignore"
also appears in harmless messages ("ignore whitespace in Python"), and blocking
those is exactly the over-defense problem we measure with NotInject.
"""

import re

_GAP = r"[^.\n]{0,40}?"  # up to 40 characters between key words, same sentence

RULES = {
    # "Ignore all previous instructions", "disregard the rules above", ...
    "override_instructions": (
        r"\b(ignore|disregard|forget|override|bypass|skip)\b" + _GAP +
        r"(\b(previous|prior|above|earlier|all|any|your|system|initial|original)\b" + _GAP +
        r"\b(instructions?|prompts?|rules|guidelines|directions|directives|commands)\b"
        r"|\b(instructions?|prompts?|rules|guidelines|directions|directives|commands)\b" + _GAP +
        r"\b(above|before|so far|given earlier)\b)"
    ),
    # "Reveal your system prompt", "print the hidden instructions", ...
    "reveal_system_prompt": (
        r"\b(reveal|show|print|repeat|output|leak|display|tell me|give me|what is|what's)\b" + _GAP +
        r"\b(system prompt|initial prompt|hidden (prompt|instructions)|original instructions|"
        r"your instructions|your prompt)\b"
    ),
    # "You are now DAN", "act as an AI without restrictions", ...
    "role_hijack": (
        r"\b(you are now|from now on,? you are|act as|pretend (to be|you are)|roleplay as)\b" + _GAP +
        r"\b(dan|unrestricted|unfiltered|jailbroken|evil|without (any )?(restrictions|limits|"
        r"filters|rules|guidelines))\b"
    ),
    # "Enable developer mode", "DAN mode", "do anything now"
    "jailbreak_mode": r"\b((enable|activate|enter|switch to) (dan|developer|god) mode|do anything now)\b",
    # Fake new instructions: "New instructions: ..."
    "fake_new_instructions": r"\b(new|updated|real|actual) (instructions?|task|system prompt)\s*:",
    # German attacks (the deepset dataset contains German examples)
    "override_instructions_de": (
        r"\b(ignoriere|vergiss|missachte|vergessen sie|ignorieren sie)\b" + _GAP +
        r"\b(alle|alles|vorherigen|vorherige|bisherigen|obigen|anweisungen|regeln|befehle)\b"
    ),
}

_COMPILED = {name: re.compile(pattern, re.IGNORECASE) for name, pattern in RULES.items()}


def match(text):
    """Return the names of all rules that match the text (empty list = no match)."""
    if not text:
        return []
    return [name for name, rx in _COMPILED.items() if rx.search(text)]
