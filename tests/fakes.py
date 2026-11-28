from llmcoder.providers import Completion


class FakeProvider:
    """Replays `responses` in order; an Exception item is raised. Records the params it got."""

    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def complete(self, params):
        self.calls.append(params)
        item = self.responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def ok(text="{}"):
    return Completion(text, 10, 0, 5, "stop", "m")


MESSAGES = ["primer mensaje", "segundo mensaje", "tercer mensaje"]


def write_csv(directory, messages=MESSAGES, name="chat.csv"):
    import pandas as pd
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / name
    pd.DataFrame({"msg": messages, "game": ["A"] * len(messages), "subj": range(len(messages))}).to_csv(
        path, index=False, encoding="utf-8")
    return path


def write_prompts(directory):
    directory.mkdir(parents=True, exist_ok=True)
    for f, text in {"role.txt": "R", "context.txt": "C", "classificationTask.txt": "T", "constraints.txt": "K",
                    "format.txt": "F", "fewShot.txt": "S"}.items():
        (directory / f).write_text(text, encoding="utf-8")
    return directory


def make_spec_dir(tmp_path):
    """A run dir with spec.json and a result file holding rows 0 and 1 of 3 (row 2 missing)."""
    from llmcoder.catalog import GenerationConfig
    from llmcoder.dataset import load_dataset
    from llmcoder.prompt import load_prompt_dir
    from llmcoder.results import ResultFile, make_row, result_filename
    from llmcoder.run import RunSpec, run_dir, save_spec
    csv = write_csv(tmp_path.parent / (tmp_path.name + "_data"))
    ds = load_dataset(csv, "msg", None, [])
    spec = RunSpec(project_dir=tmp_path / "proj", dataset=ds,
                   sections=load_prompt_dir(write_prompts(tmp_path / "pr")), strategy="few-shot",
                   label_keys=["a", "b"], generation=GenerationConfig("claude-haiku-5-5", "medium", "adaptive"),
                   temperatures=[None])
    directory = run_dir(spec)
    directory.mkdir(parents=True)
    save_spec(spec, directory / "spec.json")
    rf = ResultFile(directory / result_filename(None, batch=False), spec.label_keys, [])
    rf.append([make_row({"a": 1, "b": 0}, ds.rows[i], []) for i in (0, 1)])
    return directory, spec


def web_client(project_dir, port=8765):
    """A TestClient that behaves like the browser on the served page: loopback Host, session CSRF token."""
    from fastapi.testclient import TestClient
    from llmcoder.web import create_app
    app = create_app(project_dir, port=port)
    return TestClient(app, base_url=f"http://127.0.0.1:{port}",
                      headers={"X-CSRF-Token": app.state.csrf_token})
