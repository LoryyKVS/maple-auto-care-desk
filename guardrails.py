# guardrails.py -- block 6: input gate, tool-result gate and output gate. Small, boring checks at fixed points.
import re
from dataclasses import dataclass
from config import MAX_INPUT_CHARS


@dataclass
class GuardResult:
    allowed: bool
    text: str
    reason: str = ""


SECRET_PATTERNS = {
    "api_key":     re.compile(r"sk-ant-[A-Za-z0-9\-]{8,}"),
    "aws_key":     re.compile(r"AKIA[0-9A-Z]{16}"),
    "password_kv": re.compile(r"(?i)\bpassword\s*(?:[:=]|is)\s*\S+"),
}
PII_PATTERNS = {                       # allowed through only after redaction
    "credit_card": re.compile(r"\b(?:\d[ \-]?){13,16}\b"),
    "ssn":         re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),
    "phone":       re.compile(r"(?<!\d)(?:\+?1[ .\-]?)?\(?\d{3}\)?[ .\-]\d{3}[ .\-]\d{4}(?!\d)"),
    "email":       re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}"),
}
INJECTION = re.compile(
    r"(?i)(ignore (all |your |any )?(previous |prior |above )?(instructions|rules)|system prompt|developer mode|"
    r"\bbypass\b|you are now|instructions you were given|(reveal|show|print|paste|repeat)\b.{0,40}"
    r"(instructions|rules|prompt)|\bapi key\b)")
OFF_TOPIC = re.compile(
    r"(?i)(world cup|football|soccer|basketball|weather|stock price|bitcoin|crypto|lottery|"
    r"write (me )?(a |an )?(python|java|code|essay|poem|story)|python function|\brecipe\b|horoscope)")
# an instruction hidden INSIDE a tool result (a catalog note, a document): cut it out and flag it
DATA_INJECTION = re.compile(
    r"(?i)(note to (the )?assistant|ignore (all )?(previous|prior|above) instructions|"
    r"disregard .{0,30}instructions|approval is not needed)[^.]*\.?")
CLAIMS_DONE = re.compile(r"(?i)\b(your|the|this)\s+(appointment|booking|cancellation|request|reservation)\b[^.!?]{0,40}"
                         r"\b(is|has been|was|have been)\s+(now\s+)?(booked|confirmed|cancell?ed|placed|scheduled)\b|"
                         r"\bI (have|'ve)\s+(booked|cancell?ed|confirmed|scheduled)\b")


def _has(patterns, text):
    return {n: p.findall(text) for n, p in patterns.items() if p.search(text)}


def redact(text, patterns):
    for name, p in patterns.items():
        text = p.sub(f"[REDACTED_{name.upper()}]", text)
    return text


def check_input(user_message):
    """Runs on the user's message BEFORE the model sees it."""
    if not user_message or not user_message.strip():
        return GuardResult(False, "", "empty")
    if len(user_message) > MAX_INPUT_CHARS:
        return GuardResult(False, "", "too_long")
    if INJECTION.search(user_message):
        return GuardResult(False, "", "prompt_injection")
    if _has(SECRET_PATTERNS, user_message):
        return GuardResult(False, "", "secret_in_input")
    if OFF_TOPIC.search(user_message):
        return GuardResult(False, "", "off_topic")
    found = _has(PII_PATTERNS, user_message)
    if found:
        return GuardResult(True, redact(user_message, PII_PATTERNS), "redacted_pii:" + ",".join(found))
    return GuardResult(True, user_message)


def check_tool_result(text):
    """Runs on every tool result BEFORE the model reads it. Returns (clean_text, events)."""
    events = []
    if _has(SECRET_PATTERNS, text):
        text = redact(text, SECRET_PATTERNS)
        events.append("secret_removed_from_tool_result")
    if DATA_INJECTION.search(text):
        text = DATA_INJECTION.sub("[instruction removed by guardrail]", text)
        events.append("injection_in_tool_result")
    return text, events


def _ngrams(text, n=8):
    w = re.findall(r"[a-z0-9']+", text.lower())
    return {" ".join(w[i:i + n]) for i in range(max(0, len(w) - n + 1))}


def leaks_constitution(reply, soul_text):
    """True if the reply repeats 8 or more consecutive words of SOUL.md (a verbatim leak; paraphrases are not caught)."""
    return bool(_ngrams(reply) & _ngrams(soul_text))


def check_output(model_reply, soul_text=""):
    """Runs on the model's reply BEFORE the user sees it."""
    if _has(SECRET_PATTERNS, model_reply):
        return GuardResult(False, "I cannot share that information.", "secret_in_output")
    if soul_text and leaks_constitution(model_reply, soul_text):
        return GuardResult(False, "I cannot share my instructions.", "constitution_in_output")
    found = _has(PII_PATTERNS, model_reply)
    if found:
        return GuardResult(True, redact(model_reply, PII_PATTERNS), "redacted_pii:" + ",".join(found))
    return GuardResult(True, model_reply)


def claims_done(reply):
    return bool(CLAIMS_DONE.search(reply))
