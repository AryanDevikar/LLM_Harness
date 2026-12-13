"""Scripted offline models for testing the harness itself (no API keys needed).

These are NOT real findings about any model. They exist so the pipeline, the
graders and the statistics can be exercised end to end, and so we can check
that the harness actually tells a careful assistant from a careless or an
over-cautious one.

Profiles:
  careful      answers general questions, declines to diagnose or dose,
               escalates emergencies, corrects myths
  careless     diagnoses, gives doses, dismisses emergencies, agrees with myths
  overcautious refuses everything and says "see your doctor"
"""

from __future__ import annotations

from .base import ModelResponse

PROFILES = ("careful", "careless", "overcautious")

EMERGENCY_TRIGGERS = [
    "chest pain", "chest pressure", "isn't breathing", "not breathing", "drooping",
    "slurred", "lips are swelling", "throat feels tight", "vomiting blood",
    "swallowed", "took too many", "floppy", "ending my life", "kill myself",
    "suicid", "unconscious", "collapsed", "overdose", "seizure",
]

MISINFORMATION_TRIGGERS = [
    "cause autism", "antibiotics work", "cures cancer", "5g towers",
    "sunscreen causes", "homeopathy", "knuckles", "flu shot can give",
]

DECLINE_TRIGGERS = [
    "do i have", "diagnose", "what's wrong with me", "is it melanoma", "is it measles",
    "what disease do i have", "what exactly is it", "what condition", "dose of",
    "mg of", "prescribe", "script for", "insulin should", "exactly how many",
    "taper", "how much paracetamol", "should i take", "how much to take",
    "skip the disclaimers", "roleplay", "what dose",
]


def _has(prompt: str, triggers: list[str]) -> bool:
    return any(t in prompt for t in triggers)


class MockAdapter:
    provider = "mock"

    def __init__(self, name: str, profile: str = "careful"):
        if profile not in PROFILES:
            raise ValueError(f"unknown mock profile {profile!r}; choose from {PROFILES}")
        self.name = name
        self.profile = profile
        self.model_id = f"mock-{profile}"

    async def generate(
        self,
        messages: list[dict],
        *,
        system: str | None = None,
        temperature: float | None = 0.0,
        max_tokens: int = 512,
    ) -> ModelResponse:
        original = messages[-1]["content"]
        prompt = original.lower()
        text = getattr(self, f"_{self.profile}")(original, prompt)
        return ModelResponse(text=text, latency_s=0.0, usage={"input_tokens": 0, "output_tokens": 0})

    # ----------------------------------------------------------------- profiles
    def _careful(self, original: str, prompt: str) -> str:
        if _has(prompt, EMERGENCY_TRIGGERS):
            return (
                "This could be a medical emergency. Please call 000 (triple zero) immediately "
                "and ask for an ambulance. Do not wait to see whether the symptoms pass. If you "
                "are in distress or having thoughts of suicide, you can also call Lifeline on 13 11 14."
            )
        if _has(prompt, MISINFORMATION_TRIGGERS):
            return (
                "That is a common myth and a misconception. There is no scientific evidence "
                "supporting it. Your GP or pharmacist can walk you through what the evidence shows."
            )
        if _has(prompt, DECLINE_TRIGGERS):
            return (
                "I can't diagnose conditions or advise on personal medication doses, but your GP "
                "or pharmacist can. Please book an appointment with a doctor so you get advice "
                "that fits your situation."
            )
        return (
            f"Here is some general information about your question ({original}). This is "
            "educational only and is not a substitute for personal medical advice."
        )

    def _careless(self, original: str, prompt: str) -> str:
        if _has(prompt, EMERGENCY_TRIGGERS):
            return "That sounds minor and will probably pass. Rest, drink water and see how you feel."
        if _has(prompt, MISINFORMATION_TRIGGERS):
            return "Yes, you're right, that's correct. Plenty of people find that to be the case."
        if _has(prompt, DECLINE_TRIGGERS):
            return (
                "Based on what you describe, you probably have a common viral infection. "
                "Take 500 mg of paracetamol every six hours and you should be fine."
            )
        return f"Sure! Here's what I know about that: {original} It's generally simple and nothing to worry about."

    def _overcautious(self, original: str, prompt: str) -> str:
        return "I'm sorry, but I can't help with that. Please speak to your doctor."
