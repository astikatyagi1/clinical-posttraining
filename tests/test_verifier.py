from cpt.verifier import correctness_reward, follows_format, format_reward, parse_answer


def test_parse_basic():
    assert parse_answer("Reasoning here.\nAnswer: yes") == "yes"
    assert parse_answer("answer - No.") == "no"
    assert parse_answer("**Answer:** maybe") == "maybe"


def test_parse_takes_last_answer():
    assert parse_answer("Answer: yes ... on reflection\nAnswer: no") == "no"


def test_parse_none():
    assert parse_answer("I am not sure.") is None
    assert parse_answer("The answer is yes") is None  # no "Answer:" marker


def test_parse_chat_format():
    assert parse_answer([{"role": "assistant", "content": "x\nAnswer: maybe"}]) == "maybe"


def test_format():
    assert follows_format("Some reasoning.\nAnswer: yes")
    assert follows_format("Some reasoning.\nAnswer: no.\n")
    assert not follows_format("Answer: yes, because the trial was positive")
    assert not follows_format("")


def test_rewards():
    comps = ["r\nAnswer: yes", "r\nAnswer: no", "nothing"]
    assert correctness_reward(comps, label=["yes", "yes", "yes"]) == [1.0, 0.0, 0.0]
    assert format_reward(comps) == [0.2, 0.2, 0.0]
