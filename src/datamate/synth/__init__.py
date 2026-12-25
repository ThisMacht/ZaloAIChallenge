"""DataMate-Synth: Unseen-Domain & Counterfactual Rulebook Trajectory Generator (`datamate.synth`)."""

from datamate.synth.counterfactual_rules import (
    RulebookSpec,
    render_rulebook_markdown,
    sample_rulebook_spec,
)
from datamate.synth.domain_generator import (
    UNSEEN_DOMAINS,
    VerifiedSynthSample,
    build_synth_corpus,
    generate_synthetic_business_and_qa,
)

__all__ = [
    "RulebookSpec",
    "UNSEEN_DOMAINS",
    "VerifiedSynthSample",
    "build_synth_corpus",
    "generate_synthetic_business_and_qa",
    "render_rulebook_markdown",
    "sample_rulebook_spec",
]
