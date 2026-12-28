import json
from datetime import date
from unittest.mock import Mock

import pytest

pytest.importorskip("langchain_core")

from langchain_core.messages import HumanMessage

from core_lib.llm.langchain_adapter import CoreLibChatModel


def test_structured_dict_serializes_nested_dates():
    client = Mock()
    client.chat.return_value = {
        "structured": True,
        "content": {"jobs": [{"posted": date(2026, 12, 28)}]},
    }
    result = CoreLibChatModel(client=client)._generate([HumanMessage(content="test")])
    assert json.loads(result.generations[0].message.content) == {
        "jobs": [{"posted": "2026-12-28"}]
    }
