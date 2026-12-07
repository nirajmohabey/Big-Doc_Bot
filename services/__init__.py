__all__ = ["execute_analyze", "summarize_with_optional_rag"]


def __getattr__(name):
    if name in __all__:
        from services import analyze_service

        return getattr(analyze_service, name)
    raise AttributeError(name)
