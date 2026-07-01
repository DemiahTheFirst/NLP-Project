"""Confidence scoring for the engine: the count of distinct supporting documents."""


def confidence_from_count(n_documents):
    """Confidence label from the number of distinct supporting documents."""
    if n_documents >= 3:
        return "High"
    if n_documents == 2:
        return "Medium"
    return "Low"