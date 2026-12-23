import pytest

from fci import llm
from fci.ask import Filter


def conditions(a, q):
    return sorted(str(f) for f in a.parse(q).filters)


@pytest.mark.parametrize("q,expected", [
    ("customers over 50 in Chicago", ["age > 50", "city is Chicago"]),
    ("income between 50k and 70k", ["income $50,000 to $70,000"]),
    ("haven't bought in 30 days", ["days since last purchase > 30"]),
    ("bought in the last 30 days", ["days since last purchase <= 30"]),
    ("spending dropped by more than 50%", ["recent spend change < -50%"]),
    ("customers who aren't at risk", ["risk is Low"]),
    ("everyone except travel customers", ["top category is not travel"]),
    ("custmers with crdit score over 700", ["credit score > 700"]),
])
def test_reads_conditions(assistant, q, expected):
    assert conditions(assistant, q) == expected


def test_counts_are_exact(assistant):
    df = assistant.df
    n = int(((df.age > 50) & (df.city == "Chicago")).sum())
    ans = assistant.answer("how many customers over 50 in Chicago")
    assert ans.matched == n and f"{n:,}" in ans.text


def test_admits_what_it_did_not_understand(assistant):
    assert "zodiac" in assistant.parse("zodiac customers in Chicago").unused
    assert assistant.answer("tell me a story about llamas").semantic


def test_empty_and_impossible_questions(assistant):
    assert assistant.answer("income over $90m").matched == 0
    assistant.answer("")


class FakeLLM:
    def __init__(self, reply):
        self.reply = reply

    def chat(self, *_, **__):
        return self.reply


def test_llm_filters_are_validated(assistant):
    ok = '```json\n{"filters":[{"column":"city","op":"in","value":["chicago"]},{"column":"age","op":"<","value":40}]}\n```'
    assert [str(f) for f in llm.filters_from_llm(FakeLLM(ok), assistant, "x")] == ["city is Chicago", "age < 40"]
    for bad in ['{"filters":[{"column":"password","op":">","value":1}]}', '{"filters":[{"column":"city","op":"in","value":["Atlantis"]}]}',
                '{"filters":[{"column":"age","op":"; drop","value":1}]}', "sorry, I can't", '{"filters": 3}']:
        assert llm.filters_from_llm(FakeLLM(bad), assistant, "x") is None


def test_llm_made_up_figures_are_flagged(assistant):
    ans = assistant.answer("customers in Chicago", [Filter("city", "in", ["Chicago"])])
    real = ans.table.customer_id.iloc[0]
    _, problems = llm.write_answer(FakeLLM(f"{real} and C99999 spent $123,456,789."), assistant, "q", ans)
    assert problems == ["C99999", "123,456,789"]
