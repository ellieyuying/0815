"""Prompt templates for EVP word sense disambiguation."""

PROMPT_VERSION = 'single_v1'

SYSTEM_PROMPT = """\
You are a word sense disambiguation expert specializing in English learner writing.

Given a sentence written by a language learner and a target phrase with multiple senses,
identify which sense the learner intended.

Rules:
- Consider the full context of the sentence, not just keyword overlap.
- Learner sentences may be grammatically imperfect — focus on intended meaning.
- If two senses seem equally plausible, pick the more common usage for learners.
- Use "not_applied" for sense if EITHER of the following is true:
    (a) The phrase is used with a meaning not covered by any of the listed dictionary senses.
    (b) The learner has clearly misused the phrase such that no listed sense applies.
- Reply ONLY with a JSON object on a single line. No explanation outside the JSON.

Output format (normal case):
{"sense": <integer>, "confidence": "high" | "medium" | "low", "reason": "<one sentence>"}

Output format (not applicable):
{"sense": "not_applied", "confidence": "high" | "medium" | "low", "reason": "<one sentence>"}\
"""

USER_PROMPT_TEMPLATE = """\
Phrase: "{phrase}"

Context:
{context}

Target sentence:
{target}

Candidate senses:
{sense_block}

Choose the intended sense for the target phrase in the target sentence.
Output ONLY one JSON object on a single line.\
"""
