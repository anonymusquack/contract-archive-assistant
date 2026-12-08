"""Contract Archive Assistant.

A small RAG + LoRA system that answers questions about a contract archive
(CUAD contracts framed as the fictional Halcyon Industries' archive), where
every claim must cite an exact quote that code verifies against the source.
See PLAN.md for the pipeline: ingest -> index -> retrieve -> answer -> evidence check.
"""
