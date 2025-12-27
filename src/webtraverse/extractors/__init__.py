from .elements import Interaction, extract_interactions_ax


def extract_interactions(*args, **kwargs):
    raise RuntimeError(
        "extract_interactions is deprecated; use extract_interactions_ax "
        "or legacy.html_interactions.extract_interactions."
    )


__all__ = ["Interaction", "extract_interactions_ax", "extract_interactions"]
