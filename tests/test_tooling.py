from utils.tooling import tools_on_path


def test_tools_on_path_keys():
    t = tools_on_path()
    assert set(t.keys()) == {"git", "pylint", "eslint"}
    assert all(isinstance(v, bool) for v in t.values())
