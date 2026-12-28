"""Two synthetic traces. No inference or device access."""
from protocol import feedback_eligible, feedback_messages, guarded_generate


def main():
    actions = [{"action_type": "click", "x": 10, "y": 20}] * 2
    messages = [{"role": "user", "content": [{"type": "image_url",
                                              "image_url": {"url": "synthetic"}}]}]
    for unchanged in ([True, True], [True, False]):
        eligible = feedback_eligible(actions, unchanged)
        print("Unchanged:", unchanged, "Feedback eligible:", eligible)
        if eligible:
            branch = feedback_messages(messages, "feedback", 1, verified=True)
            print(branch[-1]["content"][-1]["text"])
    try:
        guarded_generate(False, 0, lambda: print("Unexpected generation"))
    except RuntimeError as exc:
        print("Blocked before generation:", exc)


if __name__ == "__main__":
    main()
