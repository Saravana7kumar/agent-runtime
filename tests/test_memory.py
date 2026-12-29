import pytest

from agent_runtime import ConversationMemory, Message, Role, ToolCall


def test_system_prompt_pinned_first():
    mem = ConversationMemory("You are helpful.")
    mem.add_user("hi")
    mem.add_assistant("hello")
    msgs = mem.messages
    assert msgs[0].role is Role.SYSTEM and msgs[0].content == "You are helpful."
    assert [m.content for m in msgs[1:]] == ["hi", "hello"]
    assert len(mem) == 2


def test_first_system_message_becomes_pinned():
    mem = ConversationMemory()
    mem.add(Message.system("sys"))
    assert mem.system_prompt == "sys"
    assert len(mem) == 0


def test_max_messages_trims_oldest_keeps_system():
    mem = ConversationMemory("sys", max_messages=3)
    for i in range(5):
        mem.add_user(f"m{i}")
    assert [m.content for m in mem.history] == ["m2", "m3", "m4"]
    assert mem.messages[0].content == "sys"


def test_max_chars_trims_oldest():
    mem = ConversationMemory(max_chars=10)
    mem.add_user("aaaa")
    mem.add_user("bbbb")
    mem.add_user("cccc")
    assert [m.content for m in mem.history] == ["bbbb", "cccc"]
    assert mem.char_count <= 10


def test_char_budget_counts_system_prompt():
    mem = ConversationMemory("sssss", max_chars=10)
    mem.add_user("aaaa")
    mem.add_user("bbbb")
    assert [m.content for m in mem.history] == ["bbbb"]


def test_tool_call_groups_dropped_atomically():
    mem = ConversationMemory(max_messages=3)
    mem.add_user("question")
    mem.add(Message.assistant("", [ToolCall("c1", "t", {})]))
    mem.add(Message(Role.TOOL, "result", tool_call_id="c1"))
    mem.add_assistant("answer")
    # Dropping "question" leaves 3 messages; the tool group is intact.
    assert [m.role for m in mem.history] == [Role.ASSISTANT, Role.TOOL, Role.ASSISTANT]

    mem2 = ConversationMemory(max_messages=2)
    mem2.add_user("question")
    mem2.add(Message.assistant("", [ToolCall("c1", "t", {})]))
    mem2.add(Message(Role.TOOL, "result", tool_call_id="c1"))
    mem2.add_assistant("answer")
    # The whole assistant+tool group goes, never leaving an orphan tool message.
    assert [m.content for m in mem2.history] == ["answer"]


def test_latest_group_kept_even_if_over_budget():
    mem = ConversationMemory(max_chars=3)
    mem.add_user("a very long message")
    assert len(mem) == 1


def test_invalid_budgets_rejected():
    with pytest.raises(ValueError):
        ConversationMemory(max_messages=0)
    with pytest.raises(ValueError):
        ConversationMemory(max_chars=0)


def test_clear_keeps_or_drops_system():
    mem = ConversationMemory("sys")
    mem.add_user("x")
    mem.clear()
    assert len(mem) == 0 and mem.system_prompt == "sys"
    mem.clear(keep_system=False)
    assert mem.system_prompt is None and mem.messages == []
