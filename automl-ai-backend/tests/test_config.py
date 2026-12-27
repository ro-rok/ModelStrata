from app import config


def test_origins_are_read_as_a_browser_sends_them():
    assert config.origins(" https://a.example/ ,https://b.example", "", "https://c.example//") == [
        "https://a.example",
        "https://b.example",
        "https://c.example",
    ]
