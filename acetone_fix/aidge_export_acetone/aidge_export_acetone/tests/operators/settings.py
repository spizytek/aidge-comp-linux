from hypothesis import settings

settings.register_profile("operator", max_examples=100, deadline=1000)
settings.load_profile("operator")
