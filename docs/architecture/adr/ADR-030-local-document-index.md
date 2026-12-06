# ADR-030: Local document indexing and hybrid retrieval (proposed)

Status: Proposed · Date: 2026-12-07

## Context

Issue #8 requests local cited document retrieval using existing SQLite and
MiniLM infrastructure. Conversation turns and documents have different
retention and permission lifecycles.

## Decision

This first slice adds an explicitly invoked CLI index/search/clear workflow.
Use a separate local WAL-mode SQLite database with FTS5 and normalized vectors
from the existing embedding provider port. Require the existing local file
read permission and installed embedding weights. Re-index replaces the
selected folder snapshot; SHA-256 and model ID skip unchanged documents.
Do not follow nested symlinks or junctions. Bound file, chunk and scan sizes.
Rank lexical BM25 and semantic cosine candidates with reciprocal rank fusion,
returning source paths and Markdown headings.

## Rationale

No network client, new dependency, vector database or automatic file access.
A separate index avoids modifying conversation retention/migrations, and can
be cleared without touching conversation history.

## Consequences

The CLI is a preview: UTF-8 Markdown and plain text only, explicit re-index
required after edits. FTS5 is required. The index stores plaintext and vectors;
clearing is logical removal, not a forensic secure-erasure guarantee.
PDF extraction, optional watching, and permission-gated ContextBuilder
integration with untrusted-source handling remain follow-up work. Do not
close issue #8 until those acceptance criteria are addressed.

## Alternatives rejected

A cloud embedding API violates offline operation. A vector database adds
installation and maintenance overhead. Automatic background indexing before
an explicit folder selection risks accessing unintended private files.
