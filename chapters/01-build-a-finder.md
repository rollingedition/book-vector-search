---
chapter_id: build-a-finder
---

# Build a paper finder that misses nothing

By the end of this chapter you can search 100,000 papers by meaning without skipping one, put an approximate index beside that search, and count the papers that the index loses.

A university runs a paper finder over 100,000 papers from arXiv, and this is one of them: `{{out:find-by-title:first_lost}}`. A researcher types that title into the finder, word for word, and gets ten papers back. The one that they asked for isn't among them. The ten look reasonable and the page shows no error, so the researcher concludes that the university doesn't have the paper, and stops looking.

You can't catch this by reading the results, because a list with the right paper missing is still a list of ten papers. You need a second list to hold beside it, from a search that skips no paper. So this chapter builds that search first. Then it adds what the finder runs in its place, a vector index, and sends the same 2,000 titles through both. A vector index is a structure that finds stored vectors near a query with less work than comparing the query with every one in full. Most kinds may miss some of the nearest in return. That is wider than the [approximate nearest-neighbour index](https://rollingedition.com/primer-on-search-relevance/s/hnsw-recall-for-speed) of *A Primer on Search Relevance*, because some of this book's indexes look at every vector, in a shortened form.

The university and its finder are invented. The papers are real, and so is every miss.

## Load 100,000 papers and their vectors {#the-collection}

Everything that the finder can return is in one table and one set of vectors. The table, `papers.parquet`, has a row for each paper in the order they were submitted, from Aug 28 to Nov 13, 2026, with its arXiv identifier, title, field, licence and a flag for withdrawal. The vectors come in five files of 20,000, `vectors-1.npz` to `vectors-5.npz`, which the loader joins in the same order. That order is all that connects the two. A search compares vectors and returns row numbers, and row 0 of the vectors belongs to row 0 of the table. Sort one side without the other, and every result names the wrong paper without raising an error.

Each vector is an embedding. An embedding is a list of numbers, a vector, that a neural network computes for an item such as a piece of text. Items close in meaning tend to get vectors that point in nearly the same direction, so a program can compare them by arithmetic. The Primer shows [how a model is trained to make one](https://rollingedition.com/primer-on-search-relevance/s/turn-text-into-embeddings). Here the model is `bge-small-en-v1.5`, pinned to one revision, and the list is 384 numbers long. The model read each paper's title and abstract up to 256 tokens, so the end of a long abstract isn't in its vector. We then scaled every vector to length 2,000 and rounded its numbers to whole ones, which makes the scores exact: a 32-bit float holds every whole number up to about 16.7 million, and no [dot product](#what-near-means) here goes much above 4 million. When two searches in this chapter disagree about a paper, rounding in the scores is never the reason.

Before you choose how to search a collection, find out what it takes to hold it in memory:

[Example: load-the-papers](../examples/load-the-papers.py)

At {{out:load-the-papers:bytes_per_vector}} bytes a vector, all {{out:load-the-papers:papers}} take {{out:load-the-papers:megabytes_in_all}} MB. They fit in one process, so this chapter can afford to compare a question with every one of them. [Chapter 6](#shrink-vectors) takes up a collection that doesn't fit.

The table flags {{out:load-the-papers:withdrawn}} papers as withdrawn. This chapter's finder never reads that flag, so it can still show one. [Chapter 9](#index-in-postgres) starts from a withdrawn paper that is still shown, because the database and a separate index disagree about it.

The licence column matters sooner: {{out:load-the-papers:cc_by_4_0}} papers are under CC BY 4.0, and [a later section](#the-filter-comes-last) filters for them. That licence covers the paper itself, which isn't in the collection. The titles and other metadata that are here come under CC0 1.0, by arXiv's [terms of use](https://info.arxiv.org/help/api/tou.html), and the table has no column for authors. We thank arXiv for use of its open access interoperability. arXiv hasn't reviewed or endorsed this book.

## Near means a dot product {#what-near-means}

To rank the papers, the finder needs one number for each that says how near it is to the query, and it uses the dot product. The dot product of two vectors is the number you get by multiplying them position by position and adding up the results. Among vectors of the same magnitude, or length, it is larger the more nearly they point the same way. Take `a`, which is 3, 0, 4, and `b`, which is 1, 2, 2. Their products are 3, 0 and 8, which add up to {{out:near-by-hand:a with b}}. Against `c`, which is -4, 1, 3, the products are -12, 0 and 12, which cancel to {{out:near-by-hand:a with c}}. Numbers that agree in sign push the sum up, and numbers that disagree pull it down.

Length pushes it up too. Double every number in `b` and its score against `a` doubles, though it points the same way as before. So a dot product measures nearness only among vectors of the same length, which is why every vector in the collection has length 2,000, to within rounding. **Cosine similarity** is [the cosine of the angle](https://rollingedition.com/primer-on-search-relevance/s/compare-with-cosine-similarity) between two vectors: 1 when they point the same way, -1 when they point in opposite directions. It is their dot product divided by the product of their lengths, so it compares directions and ignores length. The finder ranks by the dot product and prints the cosine, which you can read without knowing the scale.

How high does a pair of unrelated papers score? The code checks the sums above, then takes the first two mathematics papers in the collection: one is about colouring graphs, and the other about finite elements, a way to solve equations numerically.

[Example: near-by-hand](../examples/near-by-hand.py)

The two papers share a field and little else, and their cosine is {{out:near-by-hand:cosine of the pair}}. That would be a strong match on a scale that used its whole range, but this model's scores sit high: half of the collection scores above {{out:near-by-hand:median cosine of row 0 with the rest}} against the first of the two. A cut-off of 0.5, which sounds strict, would let more than half of them through. What carries meaning is the order, which paper scores higher than which for the same query, so the finder returns a ranked list and not a verdict on each paper.

## A question typed in words {#ask-in-words}

A question has to become a vector before the finder can score papers against it. The finder puts the model's query prefix, a fixed instruction, in front of the question, embeds the two together with the same model, and then takes the dot product with every paper. The papers carry no prefix. A title typed as a query does.

What remains is to sort the scores and keep ten. This is exact search. Exact search compares a query with every vector in a collection and returns the ones that score highest, so it never misses a nearest neighbour. Its cost grows in step with the collection. Exact search has [nothing to build and nothing to tune](https://rollingedition.com/primer-on-search-relevance/s/exact-nearest-neighbours-numpy), and you can check that it's complete by reading two lines of the code: `vectors @ question_vector` scores every paper, and the sort sees every score. If a paper isn't among the ten, ten others scored at least as high.

Here is a question that a researcher might ask: "What methods can detect fraud in financial transactions?"

[Example: ask-a-question](../examples/ask-a-question.py)

The answers fit. All ten are computer-science papers. Nine are about fraud or money laundering, and the one at rank 2 is about finding anomalies in accounting ledgers, a neighbouring subject whose title never uses the word "fraud".

They are also the ten highest scores in the collection, and you know that from how they were found, not from how they look. A search that skipped most of the papers would have returned a page much like this one. The [next section](#find-a-title) runs such a search and counts the difference.

The last printed line is a check on that count. The book embeds its 2,000 title queries once and stores them, so a stored query has to behave like one typed live. The example embeds the first 20 again, and no number in any of them moves by more than {{out:ask-a-question:live_vs_shipped_max_difference}}, in vectors of length 2,000. A difference that small can swap two papers with nearly equal scores.

## Count the titles a graph index misses {#find-a-title}

[Exact search](#ask-in-words) finds the right ten by comparing each question with all 100,000 papers, and that work grows with the collection. A [graph index](#neighbour-graph) avoids most of it. When the index is built, each paper is linked to papers near it. A search starts at one paper, scores the papers that it links to, moves to those nearer the query and scores their links in turn, and all the while keeps the best few that it has met. It stops when no link leads to anything nearer. The Primer describes [this kind of graph](https://rollingedition.com/primer-on-search-relevance/s/hnsw-recall-for-speed), and [chapter 4](#walk-a-graph) builds one.

What the walk skips is every paper that no step led to. Those papers are never compared with the query, so one of them can be the best answer in the collection and leave no trace in the results.

To count how often that happens, ask for papers whose right answer is known. A title query is a paper's own title, asked as a question, and it has found its paper when that paper is among the ten returned. The book has 2,000 of them, all for papers in the collection, and exact search should find nearly every one. The graph is faiss's `IndexHNSWFlat`, at faiss's defaults except one: the metric. Its constructor measures squared distance unless told otherwise, so the example names the inner product, which is another name for the dot product.

Make a guess before you read on. How many of the 2,000 titles will the graph lose?

[Example: find-by-title](../examples/find-by-title.py)

It loses {{out:find-by-title:titles_lost}} titles that exact search finds, more than one in twenty. **Titles found** is how many of the 2,000 title queries get their own paper back in the first ten: exact search finds {{out:find-by-title:titles_found_exact}}, and the graph {{out:find-by-title:titles_found_index}}. {{fig:titles-found-by-default-graph}} puts the two on one line, whose axis starts at 1,800, so the gap looks larger than it is as a share of 2,000.

![Two dots on a line from 1,800 to 2,040 titles found: the default graph at 1,882 and exact search at 1,997, with 115 titles lost between them.](../examples/figures/titles-found-by-default-graph.svg "Titles found, of 2,000, by exact search and by the default graph")

The first of the lost is the title that opened this chapter, and what the graph returned for it shows how a loss happens. Its top result is `{{out:find-by-title:graph_first_instead}}`, which exact search ranks second. So the walk reached the right neighbourhood and stopped one paper short. It never compared the title with the paper that it names, because that paper's score, the highest in the collection, would have put it first. Most of the losses are like this one: for {{out:find-by-title:lost_ranked_first_by_exact}} of the {{out:find-by-title:titles_lost}}, exact search ranks the paper first and the graph never met it. The walk compares each title with about {{out:find-by-title:compared_per_title}} papers out of 100,000, and any one of the papers it skips can be the best of all.

Exact search misses a few titles too, for another reason. It did compare the title with the paper, and at least ten other papers scored higher. No index can repair that, because the fault is in the vectors and not in the search.

No one chose to lose these papers. The graph runs at settings that came with the library, and they decide how many links each paper gets and how widely a search looks before it stops. [Chapter 4](#search-width) widens the search and measures what each title won back costs.

**Working rule:** Use exact search until it's too slow or too large for you. At 100,000 papers we judge that it's neither. When you do need an index, keep exact search beside it, and before you ship the defaults, count what they lose on queries whose answers you know.

## A filter after the search empties lists {#the-filter-comes-last}

An index isn't the only way to lose a paper. A filter can do it after [a search that skipped nothing](#ask-in-words). A filter is a condition that an item must meet to appear in search results, such as a date range or a licence. It limits what may be returned, and says nothing about how well an item matches the query. Here a researcher wants only papers under CC BY 4.0. The quickest version to write searches first and filters second: it takes the ten nearest papers, then removes those under any other licence.

The trouble is in that order. A score measures how near a paper's subject is and takes no account of its licence, so the search fills its ten places as if there were no filter, and every place that the filter clears stays empty. About four papers in ten are under CC BY 4.0. Expect about four results where the researcher asked for ten, and for some questions none.

This time exact search answers the 2,000 title queries, so whatever goes missing is the filter's doing:

[Example: filter-afterwards](../examples/filter-afterwards.py)

The average page keeps {{out:filter-afterwards:cc_by_left_of_ten_mean}} of its ten papers, and for {{out:filter-afterwards:cc_by_queries_with_none}} of the 2,000 titles it's empty. An empty page looks like an answer: the university has nothing on this under that licence. It's misleading every time. For each of those titles, the nearest paper under CC BY 4.0 sat between rank {{out:filter-afterwards:first_cc_by_rank_nearest}} and rank {{out:filter-afterwards:first_cc_by_rank_deepest}}, below the ten that the search handed over.

Asking the search for more than ten would fill these pages, but no one length suits every filter. [Chapter 5](#filter-results) takes that up.

## What this finder leaves out {#what-is-rough}

The finder answers questions, and it fails in three ways that raise no error. Each leaves something that you can record:

- **Lost papers.** Send a fixed set of titles through the index and through exact search each time you build the index, and record how many titles were lost.
- **Settings by default.** Write the metric and the settings beside that count. Without them, you can't tell whether a change came from the papers or from the index.
- **Emptied pages.** Record each query that has fewer than ten papers left after its filter.

The rest of the book closes the gaps that this version leaves, in this order:

1. A count of lost titles says nothing about the other nine places on the page, or about a researcher who pastes an abstract. We need [a measure of all ten](#recall-at-ten), on [two sets of queries](#two-query-sets).
2. Someone has to choose an index's settings: [how many clusters to search](#nprobe-dial), and [how widely to walk a graph](#search-width).
3. A filter shouldn't empty a page that the collection could fill, which takes [a rule for choosing how to search](#a-routing-rule).
4. {{out:load-the-papers:bytes_per_vector}} bytes a paper is a lot for a small server. We measure [what each byte buys](#what-each-byte-buys), and win back what short codes lose by [rescoring the first candidates](#rescore-the-short-list).
5. The collection doesn't stop on Nov 13. Papers are [deleted](#deletes) and [revised](#revised-papers). Others [arrive while older ones leave](#churn).
6. A paper withdrawn in the university's database should leave the index too. That is simplest when both are in [one database](#exact-first).
7. Once it runs, you have to know [when exact search is enough](#the-exact-baseline) and [when a change is safe to ship](#gate-a-change).
