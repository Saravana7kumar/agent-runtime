"""Conversation memory with system-prompt pinning and budget trimming."""

from __future__ import annotations

from typing import Iterable, Iterator

from .types import Message, Role


class ConversationMemory:
    """Ordered message history with an optional pinned system prompt.

    Trimming rules:

    * The pinned system prompt is never removed and never counts toward
      ``max_messages``.
    * ``max_messages`` caps the number of non-system history messages.
    * ``max_chars`` caps the total characters of message content, including the
      system prompt (the system prompt itself is still kept if it alone exceeds
      the budget).
    * Tool-call groups stay intact: an assistant message carrying tool calls is
      always dropped together with the tool results that follow it, so the
      history sent to a provider never contains orphaned tool messages.
    * The most recent group is always kept, even if it exceeds a budget.
    """

    def __init__(
        self,
        system_prompt: str | None = None,
        *,
        max_messages: int | None = None,
        max_chars: int | None = None,
        messages: Iterable[Message] | None = None,
    ) -> None:
        if max_messages is not None and max_messages < 1:
            raise ValueError("max_messages must be >= 1 or None")
        if max_chars is not None and max_chars < 1:
            raise ValueError("max_chars must be >= 1 or None")
        self.system_prompt = system_prompt
        self.max_messages = max_messages
        self.max_chars = max_chars
        self._messages: list[Message] = []
        for m in messages or []:
            self.add(m)

    # -- mutation ----------------------------------------------------------- #
    def add(self, message: Message) -> None:
        if message.role is Role.SYSTEM and self.system_prompt is None and not self._messages:
            # First system message becomes the pinned prompt.
            self.system_prompt = message.content
            return
        self._messages.append(message)
        self.trim()

    def add_user(self, content: str) -> None:
        self.add(Message.user(content))

    def add_assistant(self, content: str) -> None:
        self.add(Message.assistant(content))

    def extend(self, messages: Iterable[Message]) -> None:
        for m in messages:
            self.add(m)

    def clear(self, *, keep_system: bool = True) -> None:
        self._messages.clear()
        if not keep_system:
            self.system_prompt = None

    # -- access ------------------------------------------------------------- #
    @property
    def history(self) -> list[Message]:
        """History messages excluding the pinned system prompt."""
        return list(self._messages)

    @property
    def messages(self) -> list[Message]:
        """Full message list, with the pinned system prompt first if set."""
        head = [Message.system(self.system_prompt)] if self.system_prompt is not None else []
        return head + list(self._messages)

    def __len__(self) -> int:
        return len(self._messages)

    def __iter__(self) -> Iterator[Message]:
        return iter(self.messages)

    @property
    def char_count(self) -> int:
        total = len(self.system_prompt or "")
        return total + sum(m.char_count for m in self._messages)

    # -- trimming ----------------------------------------------------------- #
    def _groups(self) -> list[list[int]]:
        """Partition history indices into atomic groups."""
        groups: list[list[int]] = []
        i = 0
        n = len(self._messages)
        while i < n:
            m = self._messages[i]
            group = [i]
            i += 1
            if m.role is Role.ASSISTANT and m.tool_calls:
                while i < n and self._messages[i].role is Role.TOOL:
                    group.append(i)
                    i += 1
            groups.append(group)
        return groups

    def _over_budget(self) -> bool:
        if self.max_messages is not None and len(self._messages) > self.max_messages:
            return True
        if self.max_chars is not None and self.char_count > self.max_chars:
            return True
        return False

    def trim(self) -> int:
        """Drop oldest groups until budgets are satisfied. Returns messages dropped."""
        dropped = 0
        while self._over_budget():
            groups = self._groups()
            if len(groups) <= 1:
                break
            oldest = set(groups[0])
            self._messages = [m for i, m in enumerate(self._messages) if i not in oldest]
            dropped += len(oldest)
        return dropped
