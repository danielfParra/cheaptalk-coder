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
