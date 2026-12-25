"""Request and response guardrails used by ``gateway/pipeline.py``.

Contains three modules that run around provider calls:
- ``pii.py``: redacts personal data before topic checks, budgeting, or provider calls.
- ``topics.py``: blocks disallowed topics via keywords and a free-tier classifier.
- ``schema.py``: validates client JSON schemas upfront and repairs invalid model JSON once.
"""
