from streamlit.testing.v1 import AppTest

a = AppTest.from_file("../app.py", default_timeout=45).run()
assert not a.exception, a.exception
assert "Which renewals are worth a call?" in str([w.value for w in a.markdown])
a.number_input[0].set_value(0).run()
assert not a.exception
a.number_input[0].set_value(8000)
a.slider[0].set_value(500)
a.select_slider[0].set_value(1)
a.radio[0].set_value("Technical").run()
assert not a.exception and len(a.code)
print("Controls passed", flush=True)
for i, path in enumerate(
    "canadian1 data2 portfolio3 feature4 loss5 renewal6 model7 customer8 market9 retention10 individual11 experimentation12 deployment13 methodology14 clv-accuracy overview model-selection early-ltv".split(),
    1,
):
    a = AppTest.from_string(
        f"from src.views import display\nfrom src.economics import Terms\ndisplay({i}, '{path}', [], True, Terms(), 500)",
        default_timeout=30,
    ).run()
    print(
        path, [e.message for e in a.exception], len(a.get("plotly_chart")), flush=True
    )
    assert not a.exception
    if path == "portfolio3":
        a.multiselect[0].set_value(["TP"]).run()
        assert not a.exception
    if path == "loss5":
        for task in ["frequency", "severity"]:
            next(w for w in a.radio if w.label == "Target").set_value(task).run()
            assert not a.exception
    if path == "clv-accuracy":
        a.radio[0].set_value("Portfolio mean").run()
        a.radio[1].set_value("Individual prioritization").run()
        assert not a.exception
        for field in a.number_input:
            field.set_value(0)
        a.run()
        assert not a.exception and a.info
    if path == "early-ltv":
        for study in ["Two years", "Monthly"]:
            a.radio[0].set_value(study).run()
            assert not a.exception and a.code
        for k in [1, 6, 3]:
            a.selectbox[0].set_value(k).run()
            assert not a.exception and a.get("plotly_chart")
    if path == "customer8":
        assert not a.latex

    if path == "model-selection":
        for target in ["Frequency", "Severity", "Persistence"]:
            a.radio[0].set_value(target).run()
            assert not a.exception and a.get("html")
    if path == "retention10":
        zero = AppTest.from_string(
            "from src.views import display\nfrom src.economics import Terms\ndisplay(10,'Retention',[],False,Terms(budget=0),500)",
            default_timeout=30,
        ).run()
        assert "Hold the outreach" in str([w.value for w in zero.markdown])
