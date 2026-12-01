# Typo routing and document page evidence

The original question remains the authoritative history and factual-extraction input. A separate deterministic copy handles curated aliases, unique edit-distance matches and adjacent-letter transpositions. Quotes, digit-bearing identifiers, capitalized names and labelled name/address values are protected. Messages longer than 30 whitespace tokens skip spelling correction.

Native-script candidates come from the existing multilingual legal-concept vocabulary, including combining marks. A unique one-edit candidate may support routing/search; ties are left untouched. This is conservative assistance, not a guarantee that every future typo is correctable or every unlabelled proper name can be recognized. No full-document cloud spell-checker is used.

Short ambiguous control/workflow words use the existing clarification flow. Legal intent and KB availability remain separate. An empty retrieval can trigger one deterministic corrected/concept-expanded search within six seconds and the remaining request budget. It reuses the exact jurisdiction and owner filters. Reranking, relevance and grounding checks still decide what can support an answer; recovery never authorizes unsupported legal content. A recovery metric and timing record operational behavior without logging user facts.

Document QA attaches only locally verified quotes with known pages as citation metadata. The frontend fetches the original PDF using authentication, then embeds a blob URL at the cited page. The endpoint checks ownership, deletion state, PDF type and a resolved path within upload storage. Shared KB files are not exposed through this route. Old files that no longer exist fail clearly; no page or document is guessed. Evidence buttons need only page provenance, not a claim of legal validity.

Verification includes typo regressions, factual-span integrity, multilingual retrieval, identical recovery filters, owner/path isolation and the actual frontend code in a DOM harness. Native browser PDF viewer behavior still depends on browser support.
