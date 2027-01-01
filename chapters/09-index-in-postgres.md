---
chapter_id: index-in-postgres
---

# Put the index in PostgreSQL

By the end of this chapter you can keep vectors in the database that holds the papers, tell an exact answer from an approximate one there, fill a page that a filter empties, and delete a paper and its vector at once.

One of the 30,000 papers that this chapter searches is {{out:delete-and-vacuum:opening_withdrawn}}. It has been withdrawn, and the university's database says so. A security engineer reads it anyway. It is number {{out:delete-and-vacuum:opening_place}} in the true ten for the title {{out:delete-and-vacuum:opening_title}}, and it reaches the page because the [finder of chapter 1](#the-collection) searches its own copy of the vectors, in a Python process that never reads the database's flag.

Two copies drift apart. This chapter keeps one: the vectors move into PostgreSQL, where the pgvector extension stores each one in the same row as the paper's title and field. Delete the row, and the paper and its vector go together.

The move has a price. Your code used to say which index a search went through, and when a filter was applied. PostgreSQL now settles both for each query, by a rule that never looks at recall. The same few lines of SQL can be exact on one server and approximate on another. So before you trust the database with the finder, you need four things from it: an exact answer to measure against, a way to see which kind of answer you got, a filter that doesn't lose papers, and a delete that leaves nothing behind.

Every recall here is for title queries. The chapter loads only the first 30,000 papers, so that each example can start a server and build its own index in seconds, and its figures don't compare with those of earlier chapters.

## Get an exact answer that stays exact {#exact-first}

Every recall in this book needs a [true ten](#ground-truth) to be measured against. With the papers in a database, the natural place to compute it is a query, and the query looks simple: sort by score, break ties by row, keep ten.

pgvector writes the score as `<#>`, which is the inner product with its sign changed. PostgreSQL's indexes can return rows only from the lowest value up, and the changed sign puts the highest score first ([pgvector's README](https://github.com/pgvector/pgvector/blob/v0.8.7/README.md)). The query is then this, with the numbers of the vector left out:

```sql
SELECT row_id FROM papers
ORDER BY emb <#> '[...]', row_id
LIMIT 10;
```

Whether that is exact depends on what PostgreSQL does with an index on the vectors. Take three papers. Row 4 scores 9, and rows 9 and 12 both score 7. The true order is 4, 9, 12. The index returns papers by score alone, and an approximate index can miss one: say it returns 4 and 12, and never reaches 9. Sorting by row afterwards can't help. A sort puts in order what it was given, and row 9 was never given to it.

PostgreSQL 16 never gets into that position. It uses an index for sorting only if the index supplies the whole order, and a vector index holds no order for `row_id`. The tie-break rules the index out, so the query reads every paper. PostgreSQL 17 [dropped that condition](https://github.com/postgres/postgres/blob/REL_17_0/src/backend/optimizer/path/indxpath.c#L922-L934). It can take the order by score from the index, and then sort only the papers that tie. The example runs {{out:exact-in-sql:postgresql_18}}, which keeps the change. There the plan for this query is {{out:exact-in-sql:plan_on_18}}: the index is walked, and only the ties are sorted.

[Example: exact-in-sql](../examples/exact-in-sql.py)

An upgrade therefore turns this query from exact to approximate, with no change to its text. On PostgreSQL {{out:exact-in-sql:postgresql_16}} it gave the true ten for all {{out:exact-in-sql:title_queries}} titles. On {{out:exact-in-sql:postgresql_18}}, over the same papers and with the same pgvector, {{out:exact-in-sql:wrong_lists_on_18}} of the lists were wrong. Had this been your ground truth, every recall measured since the upgrade would be a comparison of one approximate search with another.

The repair is to say what you mean. Turn index scans off, for this one transaction:

```sql
BEGIN;
SET LOCAL enable_indexscan = off;
SELECT row_id FROM papers
ORDER BY emb <#> '[...]', row_id
LIMIT 10;
COMMIT;
```

Without index scans there is nothing left but to read every paper and sort. `SET LOCAL` lasts until the transaction ends, so the next query on the same connection can use the index again. In this form both versions gave the true ten for every title.

**Working rule:** Run every query that serves as the truth with index scans turned off, in its own transaction. After each upgrade of PostgreSQL or pgvector, compare it with a truth computed outside the database, as this example does with NumPy.

## Read the plan to see which answer you got {#read-the-plan}

An exact ten and an approximate one come back in the same form. What differs is how the database found them, and PostgreSQL shows you that when you put `EXPLAIN` in front of the query.

A **query plan** is the list of steps that a database follows to run a query, such as reading an index or sorting a whole table. Two plans can return the same rows at very different costs. They can also return different rows, when one of them reads an approximate index and the other doesn't.

Five papers show how. To find the nearest two, one plan walks the vector index and stops when it has two. Another reads all five, sorts them and keeps two. The walk can miss a paper, and the sort can't. PostgreSQL's planner compares the two by [an estimate of how long each will take](https://www.postgresql.org/docs/16/sql-explain.html), and runs the cheaper. Recall has no place in the estimate.

[Example: does-the-plan-use-the-index](../examples/does-the-plan-use-the-index.py)

Here are the plans for six queries on PostgreSQL {{out:exact-in-sql:postgresql_16}}. `Index Scan` walks the vector index. `Seq Scan` reads the whole table. The two `Bitmap` steps look up the matching rows in an ordinary index and fetch them, and `Filter` marks a step that drops the rows failing a condition.

| Query | Plan, from the top down | Answer |
| --- | --- | --- |
| nearest ten | {{out:does-the-plan-use-the-index:nearest_ten_plan}} | approximate |
| with a tie-break | {{out:does-the-plan-use-the-index:tie_break_plan}} | exact |
| ten from the index, then sorted | {{out:does-the-plan-use-the-index:stable_plan}} | approximate |
| all papers, no limit | {{out:does-the-plan-use-the-index:no_limit_plan}} | exact |
| nearest ten in math | {{out:does-the-plan-use-the-index:math_plan}} | approximate |
| nearest ten in economics | {{out:does-the-plan-use-the-index:econ_plan}} | exact |

The second and third rows answer a need that the finder has every day. When two papers score the same, their order on the page should not change between one request and the next. The tie-break gives that on PostgreSQL 16 by giving up the index: of 50 titles, {{out:does-the-plan-use-the-index:tie_break_walks_of_50}} got a plan that walks it. To keep the index and the order, let the index supply ten papers, and sort those ten outside:

```sql
SELECT row_id FROM (
  SELECT row_id, emb <#> '[...]' AS distance
  FROM papers ORDER BY distance LIMIT 10
) AS nearest
ORDER BY distance + 0, row_id;
```

The inner query has no tie-break, so the planner can keep the index for it. On PostgreSQL 16 it did, for {{out:does-the-plan-use-the-index:stable_walks_of_50}} of the 50 titles. The `+ 0` changes no value. Without it, PostgreSQL may treat the inner order as already right and sort only the ties, which gives a wrong order once a [filter](#filters-come-back-short) is involved. This form has one limit: if two papers tie for tenth place, the index still settles which of them is in the ten.

So a finder needs two queries: the exact one, with index scans off, to measure against, and this one to serve. A tie-break added to a plain query is neither, since what it does depends on the version.

The last two rows show what an estimate without recall leads to. {{fig:two-plans}} draws the plan for the nearest ten beside the one for economics.

![Two plan trees: the nearest ten over all papers walks the vector index in one Index Scan, and economics reads the field's index and then sorts the papers that match](../examples/figures/two-plans.svg "The plans for the nearest ten over all papers and for the economics filter, as node names.")

Economics has only {{out:does-the-plan-use-the-index:econ_papers}} papers here. Reading and sorting them is cheap, so the planner does that, and the answer is exact. [Chapter 5's rule](#a-routing-rule) also scans a filter this small, but only after recall has been measured both ways. The planner gets there by cost alone, and for math the same arithmetic goes the other way. Sorting {{out:does-the-plan-use-the-index:math_papers}} papers is estimated at about {{out:does-the-plan-use-the-index:math_cost_of_sorting_over_walking}} times the cost of walking the index, so math gets the walk. The next section shows what that saving loses.

The estimate also depends on how many papers a filter keeps, and after a load the planner has only a default guess until `ANALYZE` samples the table. Before `ANALYZE` ran, the guess for math was {{out:does-the-plan-use-the-index:math_rows_guessed_before_analyze}} papers. Run `ANALYZE` at the end of every load.

So run `EXPLAIN` on each kind of query that the finder sends, with its limit and its filter, before you release it and after every upgrade. If the vector index is anywhere in the plan, the answer is approximate and needs a recall. If it isn't, the answer is exact, and the thing to watch is its cost as the table grows.

## Fill the page that a filter empties {#filters-come-back-short}

A robotics researcher wants the mathematics behind a method. They type a title from their own field and ask for papers in math only. This is chapter 5's [question from outside the filter](#related-questions), and the plan for math says what will happen to it: the index hands over its nearest papers, and `Filter` drops those that aren't in math.

The index hands over 40 papers by default, the search width that pgvector calls `hnsw.ef_search`. Math is about a fifth of the papers, so if the filter had nothing to do with the question, the 40 would hold nearly a page of math papers. But it has everything to do with it. For a title from math, {{out:filtered-in-sql:inside_math_in_nearest_40}} of the true 40 nearest papers are in math on average. For a title from outside, {{out:filtered-in-sql:outside_math_in_nearest_40}} are. For {{out:filtered-in-sql:outside_titles_with_none_in_40}} of the {{out:filtered-in-sql:outside_titles}} outside titles there are none, and a search that stops at 40 has nothing to put on the page.

An **iterative scan** is a way to search a vector index that goes back for more candidates when a filter or deleted rows leave too few results. It stops when it has enough, or at a limit on the rows visited or memory used. pgvector has two kinds, and leaves both off by default in {{out:exact-in-sql:pgvector_16}}.

The kinds differ in what they do with a paper that turns up late. Suppose that the page needs two math papers. The first batch from the index has one, with a score of 7. The scan goes back, and the next batch has one that scores 8, which the walk had not reached before. `strict_order` promises papers from nearest to farthest. It has already returned the 7, so it [drops the 8](https://github.com/pgvector/pgvector/blob/v0.8.7/src/hnswscan.c#L318-L324) and looks further. `relaxed_order` returns 7 and then 8: the right papers in the wrong order. The [outer sort](#read-the-plan) puts that right, and neither paper is lost:

```sql
BEGIN;
SET LOCAL hnsw.iterative_scan = relaxed_order;
SELECT row_id FROM (
  SELECT row_id, emb <#> '[...]' AS distance
  FROM papers WHERE "group" = 'math'
  ORDER BY distance LIMIT 10
) AS nearest
ORDER BY distance + 0, row_id;
COMMIT;
```

The mode is a setting of the session, not part of the query. `SET LOCAL` matters for that reason: with a plain `SET` on a pooled connection, one reader's mode would carry over to the next reader's search.

[Example: filtered-in-sql](../examples/filtered-in-sql.py)

Every build of an HNSW index in PostgreSQL comes out [a little different](#build-with-threads), and its recall with it. So this chapter gives each recall as a bar that the search reached or didn't.

| Search | Titles from math | Titles from outside | Short lists |
| --- | --- | --- | --- |
| no iterative scan | {{out:filtered-in-sql:off_inside}} | {{out:filtered-in-sql:off_outside}} | {{out:filtered-in-sql:off_short_lists}} |
| strict order | {{out:filtered-in-sql:strict_inside}} | {{out:filtered-in-sql:strict_outside}} | {{out:filtered-in-sql:strict_short_lists}} |
| relaxed order | {{out:filtered-in-sql:relaxed_inside}} | {{out:filtered-in-sql:relaxed_outside}} | {{out:filtered-in-sql:relaxed_short_lists}} |
| index on math alone | {{out:filtered-in-sql:partial_inside}} | {{out:filtered-in-sql:partial_outside}} | {{out:filtered-in-sql:partial_short_lists}} |
| the same, width 100 | {{out:filtered-in-sql:partial_wider_inside}} | {{out:filtered-in-sql:partial_wider_outside}} | {{out:filtered-in-sql:partial_wider_short_lists}} |

Relaxed order wins back most of what the outside titles lost. It doesn't win back all of it, and a full page won't tell you so: every list in that row holds ten papers, and some of the ten are the wrong ones. The scan's own limits can't help with that. `hnsw.max_scan_tuples` stops it after about 20,000 rows, and `hnsw.scan_mem_multiplier` caps its memory. Raising them helps a list that is still short. Once ten papers have passed, the scan has already stopped.

What helps is an index in which every paper passes. A **partial index** is a database index that covers only the rows of a table that meet a fixed condition. It is smaller than a full index, and a search through it meets no row that fails the condition. This one covers math:

```sql
CREATE INDEX math_emb_hnsw ON papers
USING hnsw (emb vector_ip_ops)
WHERE ("group" = 'math');
```

The walk now stays among math papers, whoever is asking. With no iterative scan and a width of 100, titles from outside reach the same high bar as titles from math. The cost is one more index to build and store for each value, so it suits a filter with few values, such as the field. For a filter with many, pgvector's README suggests [partitioning the table](https://github.com/pgvector/pgvector/blob/v0.8.7/README.md#filtering). There is also a trap in how the query is sent. PostgreSQL matches a partial index [when it plans the query](https://www.postgresql.org/docs/16/indexes-partial.html), so a prepared statement that is planned with a parameter in place of `'math'` can't use it. Write the value into the query, from a list in your own code, and check the plan.

**Working rule:** For a filter that few papers pass, add the filter to the [exact query](#exact-first), which loses nothing. For the rest, start with relaxed order and the outer sort, and measure titles from inside and outside the filter apart. If the outside ones miss your bar, give that value a partial index, and widen `hnsw.ef_search` until both kinds reach it.

## Withdraw a paper, then clean the index {#deletes-and-vacuum}

Return to the withdrawn paper that the engineer was shown. With one store, one statement takes it out and writes down that it went:

```sql
WITH gone AS (
  DELETE FROM papers WHERE withdrawn RETURNING id
)
INSERT INTO withdrawals SELECT id FROM gone;
```

A single statement is a single transaction, so either both halves happen or neither does. The {{out:delete-and-vacuum:withdrawals_recorded}} withdrawn papers among the 30,000 were deleted this way. Each was then searched for with its own vector, the question likeliest to bring it back, and {{out:delete-and-vacuum:withdrawn_returned_after_delete}} came back.

If you'd rather keep the row and set a flag, the flag is a filter. Every query must carry it, and it can shorten a page as any filter can.

The `DELETE` settles what readers see. It doesn't settle what the index holds. The paper's entry is still in the graph, and the walk still goes through it.

**VACUUM** is the PostgreSQL command that reclaims the space of deleted and replaced rows, in a table and, when there are enough of them, in its indexes. It doesn't hide a deleted row: later queries stop seeing it once the delete commits.

What the dead entries do is take up places. An index hands over four papers for a page that needs three. Two of the four are deleted, so PostgreSQL drops them, and the page has two papers left. No filter is involved. The papers that would have filled the page were fifth and sixth, and nobody asked for them. With 40 places and ten needed, that takes at least 31 dead entries near one question. Scattered withdrawals never do it. A cleared-out subject can.

[Example: delete-and-vacuum](../examples/delete-and-vacuum.py)

To see it happen, the example deletes the 35 papers nearest to each of 60 titles, {{out:delete-and-vacuum:papers_in_second_delete}} in all, and searches for those titles again. This is the worst case on purpose, with every deletion where a question will land. Lists came back short for {{out:delete-and-vacuum:short_before_vacuum}} titles, though the table still held {{out:delete-and-vacuum:papers_left}} papers. After a VACUUM, lists came back short for {{out:delete-and-vacuum:short_after_vacuum}} titles.

VACUUM takes the dead entries out of the graph and [repairs the links of their neighbours](https://github.com/pgvector/pgvector/blob/v0.8.7/src/hnswvacuum.c). Relaxed order, which goes back for more, left {{out:delete-and-vacuum:short_before_vacuum_relaxed}} lists short before the VACUUM, at the cost of a longer walk whenever a search has to go back.

Don't assume that VACUUM has done this for you. PostgreSQL's autovacuum starts on a table when its dead rows pass [50 plus 20 per cent of the table](https://www.postgresql.org/docs/16/routine-vacuuming.html#AUTOVACUUM) by default, which is 6,050 of these 30,000 rows. The second delete removed {{out:delete-and-vacuum:papers_in_second_delete}} papers, a third of that, and those deletions are what shortened the lists. And even a VACUUM that runs may leave the indexes alone: [when very few rows are dead](https://www.postgresql.org/docs/16/sql-vacuum.html), it skips them. After the 32 withdrawals, it did.

So lower the threshold for a table that has a vector index, for example with `ALTER TABLE papers SET (autovacuum_vacuum_scale_factor = 0.02)`, and run VACUUM yourself after any large delete. Use relaxed order as the default for unfiltered searches too if deletions are frequent. For a large graph, pgvector's README advises [`REINDEX INDEX CONCURRENTLY` first](https://github.com/pgvector/pgvector/blob/v0.8.7/README.md#vacuuming), because the VACUUM is slow without it. No example runs the `ALTER` or the `REINDEX`; both are as those documents describe them.

## Check a file that has no dot product {#one-file-search-too}

A single file might suit a research group that has 30,000 papers and nobody to run a server. SQLite is one, and the sqlite-vec extension adds a table that searches vectors. It offers [L1, L2 and cosine distance](https://github.com/asg017/sqlite-vec/blob/v0.1.9/sqlite-vec.c#L2436-L2450) and no inner product, the case that [chapter 2](#same-measure) warned about: an engine that can't use the measure your truth uses.

The two can disagree only where papers differ in length, since cosine divides a score by the paper's length and L2 charges for it. The collection's vectors are almost equally long, so expect close calls to swap and nothing else.

[Example: one-file-search](../examples/one-file-search.py)

The first paper agreed with the truth for {{out:one-file-search:cosine_first_paper_agrees}} of 100 titles, under L2 and cosine alike. A check that stopped there would call the file exact. The tens as a whole tell more: {{out:one-file-search:cosine_tens_that_differ}} of them differed from the truth under cosine and {{out:one-file-search:l2_tens_that_differ}} under L2, by one paper each. The file isn't skipping papers. NumPy, sorting every paper by the same distances, gave the same ten for all {{out:one-file-search:cosine_tens_same_as_numpy}} titles. The difference is the measure's doing.

{{out:one-file-search:cosine_tens_that_differ}} lists in 100, each out by one paper, is a price that this group could accept. Vectors that vary more in length would cost more, and there is a repair for them: scale every vector to the same length before you store it, and compute the truth on the scaled vectors too. L2, cosine and the inner product then rank papers alike.

## Run it in service {#postgres-in-service}

One store ends the disagreement that this chapter opened on. What can still change without anyone touching your code is the way a query runs, so most of these records are about that.

1. **Versions, and what an upgrade changes.** Record both, here PostgreSQL {{out:exact-in-sql:postgresql_16}} and pgvector {{out:exact-in-sql:pgvector_16}}. The next major version, pgvector 1.0.0, turns iterative scans on for HNSW, in [strict order](https://github.com/pgvector/pgvector/blob/v1.0.0/src/hnsw.c#L107-L109), which no example here ran. By its source, a filtered query that never set a mode would move from the first row of [the filter table](#filters-come-back-short) to something like the strict row: its pages fill, and each search does more work. It doesn't get relaxed order unless you set it. Queries that keep only papers within some distance can slow down, and the [upgrade notes](https://github.com/pgvector/pgvector/blob/v1.0.0/README.md#10) show how to rewrite them. Run `SHOW hnsw.iterative_scan` before and after, and set the mode in each transaction, so that no default applies.

2. **The other index has a default too.** Before 1.0.0, pgvector's IVFFlat, the [inverted file](#inverted-file) of chapter 3, opened one list for each query unless told otherwise. From 1.0.0 it opens [the square root of the number of lists](https://github.com/pgvector/pgvector/blob/v1.0.0/CHANGELOG.md). Set `ivfflat.probes` yourself, and record it.

3. **The plan of each kind of query.** Keep the node names from `EXPLAIN`, with the limit and the filter. When a plan gains the vector index, measure its recall before you release it. When one loses the index, look for a missing `LIMIT`, a new tie-break, or a load without `ANALYZE`.

4. **Recall for each filter, inside and outside apart.** Keep the mode, the width and the bar beside it. If the outside figure falls, try a partial index before a wider search.

5. **Dead rows and short lists.** Read `n_dead_tup` and `last_autovacuum` for the table in `pg_stat_user_tables`, and count the unfiltered searches that return fewer than ten papers. When that count rises above zero, run VACUUM.

6. **The memory that each build had.** An HNSW build slows down sharply once its graph no longer fits in `maintenance_work_mem`, and pgvector [prints a notice](https://github.com/pgvector/pgvector/blob/v0.8.7/README.md#index-build-time) with the number of rows at which that happened. The builds here had 1 GB. Record the number of papers and the setting, and raise it when the notice appears.

What this chapter decided:

- Vectors live in the same row as the paper, and a withdrawal deletes the row and records it in one statement.
- The truth is computed with index scans turned off. The page is served by the index, with a sort outside it.
- Filtered searches use relaxed order, set for one transaction. A field whose outside questions still lose papers gets its own index.
- An engine without the inner product is judged on its whole ten, never on the first paper alone.
