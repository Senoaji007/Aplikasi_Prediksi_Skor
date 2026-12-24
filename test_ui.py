from streamlit.testing.v1 import AppTest
at=AppTest.from_file("app.py",default_timeout=120).run()
assert not at.exception
at.button[0].click().run()
assert not at.exception and at.metric
print(at.metric[0].value)
at.radio[0].set_value("Tentang Sistem & Model").run()
assert not at.exception and len(at.dataframe)>=2
print("OK")
