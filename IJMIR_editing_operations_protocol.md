# Controlled Operation-wise Non-Oracle Editing Protocol

## Goal

Evaluate the effect of different scene-graph editing operations **without retraining the model** and without using target-image information or retrieval results to determine the edits.

This analysis extends the existing controlled non-oracle refinement experiment and is intended to address the reviewer request on **different editing operations**.

The four operations are:

1. Object-label replacement
2. Relationship-label replacement
3. Addition of missing semantics
4. Removal of distractor semantics

---

## Common Experimental Protocol

Use the same **200 Visual Genome (VG) queries** as the controlled non-oracle refinement experiment.

For each query \(q\):

1. Load the complete annotated query-side scene graph:
   \[
   G_q^{GT}.
   \]

2. Before creating any corruption, determine:
   - the primary target used for Hit@10;
   - the top-5 relevance set used for nDCG@10;

   using the same Jaccard-based evaluation protocol as the main experiment.

3. Freeze the following throughout all editing-operation experiments:
   - query image;
   - target and relevance labels;
   - model checkpoint;
   - FAISS index;
   - retrieval database;
   - random seed.

4. For each editing operation, construct a corrupted graph \(G_{\text{before}}\).

5. Run retrieval using \(G_{\text{before}}\).

6. Apply exactly one corrective edit to obtain \(G_{\text{after}}\).

7. Run retrieval again using \(G_{\text{after}}\).

8. Record at least:
   - Hit@10 before / after;
   - nDCG@10 before / after;
   - target rank before / after.

### Non-oracle constraint

Do **not** use any of the following to select the corruption or corrective edit:

- target image;
- target graph;
- retrieval results;
- target rank.

The corruption/edit trajectory must be constructed exclusively from the query-side graph and fixed vocabularies.

---

## Operation 1: Object-label replacement

Randomly select one triplet:

\[
t=\langle s,r,o\rangle \in G_q^{GT}.
\]

Randomly choose either the subject or object label for corruption.

### Subject corruption

\[
\langle s,r,o\rangle
\rightarrow
\langle s',r,o\rangle,
\]

where:

\[
s'\neq s.
\]

### Object corruption

\[
\langle s,r,o\rangle
\rightarrow
\langle s,r,o'\rangle,
\]

where:

\[
o'\neq o.
\]

The replacement label should:

- be sampled from the VG object vocabulary;
- differ from the original label;
- produce a corrupted triplet that does not already exist in \(G_q^{GT}\).

The corrective edit restores the original label.

Therefore:

\[
G_{\text{before}}
\xrightarrow{\text{object-label correction}}
G_{\text{after}}=G_q^{GT}.
\]

> Implementation note: if the current representation treats SRO triplets independently, a triplet-level replacement is sufficient and easier to reproduce.

---

## Operation 2: Relationship-label replacement

Randomly select:

\[
\langle s,r,o\rangle \in G_q^{GT}.
\]

Sample another relation \(r'\) from the VG relation vocabulary such that:

\[
r'\neq r
\]

and:

\[
\langle s,r',o\rangle \notin G_q^{GT}.
\]

Construct the corrupted triplet:

\[
\langle s,r,o\rangle
\rightarrow
\langle s,r',o\rangle.
\]

The corrective edit restores the original relationship:

\[
r'\rightarrow r.
\]

Therefore:

\[
G_{\text{before}}
\xrightarrow{\text{relationship-label correction}}
G_{\text{after}}=G_q^{GT}.
\]

---

## Operation 3: Addition

Randomly select one valid triplet:

\[
t=\langle s,r,o\rangle \in G_q^{GT}.
\]

Remove it:

\[
G_{\text{before}}
=
G_q^{GT}\setminus\{t\}.
\]

The corrective edit adds the missing triplet back:

\[
G_{\text{after}}
=
G_{\text{before}}\cup\{t\}
=
G_q^{GT}.
\]

This operation evaluates whether restoring missing semantics improves retrieval.

---

## Operation 4: Removal

Create a distractor triplet using the query-side graph.

Randomly select:

\[
\langle s,r,o\rangle \in G_q^{GT}.
\]

Sample another relation \(r'\) such that:

\[
r'\neq r
\]

and:

\[
\langle s,r',o\rangle \notin G_q^{GT}.
\]

Define:

\[
t_{\text{dist}}
=
\langle s,r',o\rangle.
\]

Add the distractor:

\[
G_{\text{before}}
=
G_q^{GT}\cup\{t_{\text{dist}}\}.
\]

The corrective operation removes it:

\[
G_{\text{after}}
=
G_{\text{before}}\setminus\{t_{\text{dist}}\}
=
G_q^{GT}.
\]

This creates a semantically related distractor rather than completely random noise.

---

## Important Sanity Check

For all four editing operations:

\[
\boxed{
G_{\text{after}}=G_q^{GT}
}
\]

Therefore, if exactly the same 200 queries are used for every operation, the **After** scores should be identical, apart from numerical nondeterminism.

Recommended assertion:

```python
assert normalize_graph(after_graph) == normalize_graph(gt_graph)
```

If the After scores differ noticeably across operations, inspect:

- sample-set consistency;
- duplicate triplets;
- graph normalization;
- triplet ordering;
- retrieval state/cache;
- preprocessing differences.

---

## Suggested Pseudocode

```python
for query in queries_200:
    gt_graph = load_gt_graph(query)

    # Determine evaluation labels before corruption.
    target, relevance_set = build_targets(gt_graph)

    for operation in [
        "object_replace",
        "relation_replace",
        "addition",
        "removal",
    ]:
        before_graph, edit_info = corrupt_graph(
            gt_graph,
            operation=operation,
            rng=rng,
        )

        after_graph = apply_corrective_edit(
            before_graph,
            edit_info,
        )

        assert normalize_graph(after_graph) == normalize_graph(gt_graph)

        before_result = retrieve(
            query_image=query.image,
            graph=before_graph,
        )

        after_result = retrieve(
            query_image=query.image,
            graph=after_graph,
        )

        save_result(
            query_id=query.id,
            operation=operation,
            target=target,
            relevance_set=relevance_set,
            before_result=before_result,
            after_result=after_result,
        )
```

---

## Metrics to Save

For each query and each operation, save:

- `hit10_before`
- `hit10_after`
- `ndcg10_before`
- `ndcg10_after`
- `rank_before`
- `rank_after`

Also save:

```text
improved = rank_after < rank_before
unchanged = rank_after == rank_before
degraded = rank_after > rank_before
```

Optional aggregate metric:

\[
\text{Improvement Rate}
=
\frac{
\#\{q:\operatorname{rank}_{after}(q)<\operatorname{rank}_{before}(q)\}
}{N}.
\]

This metric can be useful if the reviewer asks about edit success.

---

## Suggested Result Table

| Editing operation | Hit@10 Before | Hit@10 After | nDCG@10 Before | nDCG@10 After |
|---|---:|---:|---:|---:|
| Object-label replacement |  |  |  |  |
| Relationship-label replacement |  |  |  |  |
| Addition |  |  |  |  |
| Removal |  |  |  |  |

Optional:

| Editing operation | Delta Hit@10 | Delta nDCG@10 | Improvement Rate |
|---|---:|---:|---:|
| Object-label replacement |  |  |  |
| Relationship-label replacement |  |  |  |
| Addition |  |  |  |
| Removal |  |  |  |

---

## Relation to the Existing Non-Oracle Experiment

The existing experiment evaluates:

\[
G_0 \rightarrow G_1 \rightarrow G_2 \rightarrow G_3
\]

through progressive restoration of three removed triplets.

It primarily validates **multi-step addition/restoration of missing semantics**.

The operation-wise analysis complements it by separately evaluating:

- object-label correction;
- relation-label correction;
- addition;
- removal.

Both analyses can remain under the same subsection:

**Controlled Non-Oracle Scene-Graph Refinement**

The progressive experiment validates multi-step refinement, while the operation-wise experiment validates the individual editing operations supported by the framework.
