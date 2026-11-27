"""Prompt assembly identical to the paper pipeline (Code/text_llms_new.py)."""
from dataclasses import dataclass
from pathlib import Path

STRATEGY_FOLDERS: dict[str, str] = {
    "zero-shot": "0shot",
    "few-shot": "fewshot",
    "zero-shot-cot": "0shot_cot",
    "few-shot-cot": "fewshot_cot",
}

CODE_ORDER = ("role", "context", "classification", "constraints", "format")
MANUSCRIPT_ORDER = ("role", "context", "classification", "format", "constraints")


@dataclass(frozen=True)
class PromptSections:
    role: str
    context: str
    classification: str
    constraints: str
    format: str
    few_shot: str = ""
    zero_shot_cot: str = ""
    few_shot_cot: str = ""


_REQUIRED = {
    "role": "role.txt",
    "context": "context.txt",
    "classification": "classificationTask.txt",
    "constraints": "constraints.txt",
    "format": "format.txt",
}
_OPTIONAL = {
    "few_shot": "fewShot.txt",
    "zero_shot_cot": "0shotCoT.txt",
    "few_shot_cot": "few-shotCoT.txt",
}


def load_prompt_dir(path: Path) -> PromptSections:
    path = Path(path)
    by_lower = {p.name.lower(): p for p in path.iterdir() if p.is_file()}

    def read(filename: str) -> str | None:
        p = by_lower.get(filename.lower())
        if p is None:
            return None
        with open(p, encoding="utf-8") as f:
            return f.read()

    values = {}
    for field, filename in _REQUIRED.items():
        text = read(filename)
        if text is None:
            raise FileNotFoundError(f"Missing required prompt file {filename} in {path}")
        values[field] = text
    for field, filename in _OPTIONAL.items():
        values[field] = read(filename) or ""
    return PromptSections(**values)


def assemble_prompt(sections: PromptSections, strategy: str,
                    order: tuple[str, ...] = CODE_ORDER) -> str:
    extra = {"zero-shot": None, "few-shot": sections.few_shot,
             "zero-shot-cot": sections.zero_shot_cot,
             "few-shot-cot": sections.few_shot_cot}
    if strategy not in extra:
        raise ValueError(f"Unknown strategy: {strategy}")
    prompt = "\n".join(getattr(sections, name) for name in order)
    if extra[strategy] is not None:
        if not extra[strategy].strip():
            filename = {"few-shot": "fewShot.txt", "zero-shot-cot": "0shotCoT.txt",
                        "few-shot-cot": "few-shotCoT.txt"}[strategy]
            raise ValueError(f"Strategy {strategy} needs {filename} in the prompts folder, but the file is "
                             "missing or empty. Add it, or choose another strategy.")
        prompt += "\n" + extra[strategy]
    return prompt


def user_message(message: str, game: object | None = None) -> str:
    preamble = f"The actual game being played this period is: Game {game}\n\n" if game is not None else ""
    return ("Classify ONLY this message and return only a Python dictionary. "
            "Do not add explanations.\n\n" + preamble + f"Message:\n{message}")
