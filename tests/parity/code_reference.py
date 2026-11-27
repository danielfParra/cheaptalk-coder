"""Pure copies of paper-pipeline logic from ANALYSIS/Code/text_llms_new.py.

Not imported from the source (it has side effects and needs API keys).
Copied verbatim from text_llms_new.py lines 62-85 (EXPECTED_LABEL_KEYS,
LEGACY_KEY_ALIASES), 374-386 (build_classification_user_message),
551-584 (parse_llm_dict) and 1269-1338 (crear_prompt_basico, asignar_*).
File-name constants come from Code/utils.py lines 19-26.
Deviations: paths take a folder instead of PROMPTS_PATH; files are resolved
case-insensitively (Code/ reads "0ShotCoT.txt", folders hold "0shotCoT.txt",
which only works because Windows is case-insensitive); the interactive
empty_examples() prompt is omitted (fewshot files are non-empty).
"""
import ast
import re
from pathlib import Path

ROLE_FILE = "role.txt"
CONTEXT_FILE = "context.txt"
CLASSIFICATION_FILE = "classificationTask.txt"
FORMAT_FILE = "format.txt"
CONSTRAINTS_FILE = "constraints.txt"
FEWSHOT_FILE = "fewShot.txt"
ZEROSHOTCOT_FILE = "0ShotCoT.txt"
FEWSHOTCOT_FILE = "few-shotCoT.txt"

EXPECTED_LABEL_KEYS = [
    "any_suggestion",
    "suggest_safe",
    "suggest_efficient",
    "agree_proposal",
    "discuss_coordinate",
    "discuss_fairness",
    "discuss_efficient",
    "discuss_rules",
    "explanation",
    "discuss_howtoplay",
    "ask_game",
    "receive_report",
    "truthful",
    "falsehood",
    "contradict",
    "neither_report",
]

LEGACY_KEY_ALIASES = {
    "discuss_coordinte": "discuss_coordinate",
    "discusscoordinate": "discuss_coordinate",
    "discusshowtoplay": "discuss_howtoplay",
}


def leer_archivo_txt(filepath):
    with open(filepath, "r", encoding="utf-8") as f:
        return f.read()


def _resolve(folder, filename):
    exact = Path(folder) / filename
    if exact.exists():
        return exact
    for p in Path(folder).iterdir():
        if p.name.lower() == filename.lower():
            return p
    return exact


def crear_prompt_basico(folder, filenames=(ROLE_FILE, CONTEXT_FILE, CLASSIFICATION_FILE, CONSTRAINTS_FILE, FORMAT_FILE)):
    contents = []
    for filename in filenames:
        contents.append(leer_archivo_txt(_resolve(folder, filename)))
    return "\n".join(contents)


def prompt_for(folder, strategy):
    prompt = crear_prompt_basico(folder)
    if strategy == "zero-shot":
        return prompt
    extra = {"few-shot": FEWSHOT_FILE, "zero-shot-cot": ZEROSHOTCOT_FILE,
             "few-shot-cot": FEWSHOTCOT_FILE}[strategy]
    return prompt + "\n" + leer_archivo_txt(_resolve(folder, extra))


def build_classification_user_message(message, game=None):
    """Build the user message sent to classification APIs."""
    if game is not None:
        message_preamble = f"The actual game being played this period is: Game {game}\n\n"
    else:
        message_preamble = ""

    return (
        "Classify ONLY this message and return only a Python dictionary. "
        "Do not add explanations.\n\n" +
        message_preamble +
        f"Message:\n{message}"
    )


def parse_llm_dict(ans):

    try:
        start = ans.find("{")
        end   = ans.rfind("}") + 1
        raw_dict = ans[start:end]
        parsed = ast.literal_eval(raw_dict)

        if not isinstance(parsed, dict):
            return {"error": ans[:300]}

        # Normalize malformed keys (e.g., stray unicode prefixes) and legacy typos.
        canonical_to_expected = {
            re.sub(r"[^a-z_]", "", key.lower()): key for key in EXPECTED_LABEL_KEYS
        }

        normalized = {}
        for k, v in parsed.items():
            key = str(k).strip().lower()
            key = LEGACY_KEY_ALIASES.get(key, key)
            canonical = re.sub(r"[^a-z_]", "", key)
            expected_key = canonical_to_expected.get(canonical)
            if expected_key is not None:
                normalized[expected_key] = v

        # If we recognized label keys, make the output schema-complete to avoid NaNs.
        if normalized:
            complete = {key: 0 for key in EXPECTED_LABEL_KEYS}
            complete.update(normalized)
            return complete

        return {"error": ans[:300]}
    except:
        return {"error": ans[:300]}
