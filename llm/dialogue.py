class Message:
    """Single dialogue message"""

    def __init__(
        self,
        role: str,
        content: str = "",
        tool_calls=None,
        tool_call_id: str = None,
    ):
        self.role = role
        self.content = content
        self.tool_calls = tool_calls  # list of tool call dicts for assistant messages
        self.tool_call_id = tool_call_id  # for tool result messages

    def to_dict(self) -> dict:
        d = {"role": self.role}
        if self.content:
            d["content"] = self.content
        if self.tool_calls:
            d["tool_calls"] = self.tool_calls
        if self.tool_call_id:
            d["tool_call_id"] = self.tool_call_id
        return d


class Dialogue:
    """Conversation history manager"""

    def __init__(self, max_messages: int = 50):
        self.messages = []  # list of Message
        self.max_messages = max_messages

    def put(self, message: Message):
        self.messages.append(message)
        self._trim()

    def clear(self):
        self.messages.clear()

    def get_messages(self) -> list:
        """Return messages as list of dicts for LLM"""
        return [m.to_dict() for m in self.messages]

    def _trim(self):
        """Keep dialogue under max_messages, preserving system and recent messages"""
        if len(self.messages) <= self.max_messages:
            return
        # Keep first system message + last N messages
        system_msgs = [m for m in self.messages if m.role == "system"]
        non_system = [m for m in self.messages if m.role != "system"]
        keep = self.max_messages - len(system_msgs)
        self.messages = system_msgs + non_system[-keep:]
