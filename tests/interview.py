"""Business-mode checks with the same vehicle inputs as a fresh Git clone."""

import json
from streamlit.testing.v1 import AppTest
from pathlib import Path
from unittest.mock import patch


def run(i):
    return AppTest.from_string(
        f"""from src.views import display
from src.economics import Terms
display({i},'Review',[],False,Terms(),10000)""",
        default_timeout=45,
    ).run()


exists = Path.is_file
with patch.object(
    Path, "is_file", lambda p: False if p.name == "vehicles.parquet" else exists(p)
):
    for i in range(1, 16):
        a = run(i)
        assert not a.exception, a.exception
        assert not a.code and not a.json and not a.latex, i
        content = " ".join(e.value for e in a.markdown)
        assert "python -m" not in content
        for el in a.get("html"):
            assert "Unnamed:" not in el.proto.body
        charts = [json.loads(el.proto.spec) for el in a.get("plotly_chart")]
        if i == 1:
            assert len(charts) == 4 and not a.info
            assert all("individual makes" not in e.label for e in a.expander)
            a.radio[0].set_value("Body").run()
            assert not a.exception
        if i == 7:
            assert "log_premium" not in str(charts)
        if i == 9:
            assert len(charts[0]["data"]) == 6
        if i == 10:
            assert len(charts[0]["data"][0]["y"]) == 4
            assert not charts[-1]["layout"]["coloraxis"]["showscale"]
        if i in [4, 8, 13]:
            a.toggle[0].set_value(True).run()
            assert not a.exception
        print(i, "passed", flush=True)
