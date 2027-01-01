---
chapter_id: walk-a-graph
---

# Walk a graph to the nearest papers

By the end of this chapter you can walk a small graph of papers by hand, set how widely to search a large one, and list the papers that no width can reach.

One paper in the collection is called {{out:clusters-or-graph:opening_paper}}. Exact search ranks it first for its own title. Chapter 3's [clusters](#inverted-file) file that paper in the {{out:clusters-or-graph:opening_list_rank}}th nearest list to the title, far past the 16 that the book opens, so a researcher who types that title doesn't get it. Opening enough lists to reach it takes {{out:clusters-or-graph:opening_comparisons_by_clusters}} comparisons, more than a quarter of the work of comparing every paper.

The fault is in the borders: a list ends at one, though the papers on either side may be close together. A graph index has no lists. When it is built, each paper is linked to papers near it, and a search starts at one paper and follows the links toward the question. In return for that freedom, the graph brings a loss of its own. Some papers end up with no link leading to them, and no setting of the search brings those back.

The graph in this chapter is HNSW, from [the 2016 paper that introduced it](https://arxiv.org/abs/1603.09320). HNSW, short for hierarchical navigable small world, is a graph index built in layers. A search starts on a sparse top layer to get near the query quickly, and does its full walk on the bottom layer, which holds every vector. You'll walk a five-paper graph by hand, build a small HNSW graph a part at a time, and then measure the library's version on all 100,000 papers.

## Walk to a neighbour, one step at a time {#neighbour-graph}

A graph index is a vector index that links each vector to others near it. A search starts at one vector and follows the links towards the query, so it compares the query with only a small part of the collection. The toy below has five papers, A to E. It is made up for this section, so its scores are invented, but the rule it tests is the library's. Each paper has a score against one question, and a higher score means a nearer paper:

- A scores 1 and links to B and C.
- B scores 5 and links to A and D.
- C scores 4 and links to A and E.
- D scores 2 and links to B.
- E scores 7 and links to C and D.

E is the nearest paper to the question, and the only link into it comes from C.

Start the walk at A, the entry paper, and keep only one paper at a time. A **greedy walk** is a search of a graph index that always moves to the linked vector nearest the query, and stops when none is nearer. It makes few comparisons, and it can stop at a dead end short of the best answer. From A, this one scores B and C, and moves to B, the better of the two. B's links are A, which is already scored, and D, which scores 2. Nothing beats B, so the walk stops and returns B. E is never scored.

Now let the walk keep two papers. It starts at A and scores B and C. Both beat A, so A drops out and the two places hold B and C. It opens B first, meaning that it scores the papers that B links to. D scores 2, below C's 4, so D doesn't enter the list. Then it opens C. C's link to E scores 7, so E goes in and C leaves. Opening E leads to nothing new, and the walk returns E.

The second place is what let the walk leave B. B was a dead end, and C, the runner-up, was the way out. **Search width** is how many of the best vectors found so far a graph search keeps while it walks. A wider search opens more links, so it misses less and costs more. With more than one place, the walk is often called a best-first or beam search.

When should a walk stop? It stops when its list is full and the best paper that it hasn't opened scores below the worst one that it keeps. That is a bet that such a paper leads nowhere better, and the bet can lose. At width 1, C scored below B, so the walk stopped without opening C, and C was the way to E. A wider list has a lower worst score, so the walk opens more papers before it stops. That is why width finds more, and why it costs more.

The same thing happens on real papers.

[Example: greedy-walk](../examples/greedy-walk.py)

This walk covers the first 5,000 papers, each linked to its 16 nearest. It starts at row 0, an arbitrary entry, and heads for the first abstract query. At width 1 it stops at the second paper that it opens, which isn't among the true ten. At width 16 it opens the same second paper, then falls back to a third with a lower score, and from there the scores climb past both.

By the time it stops, the wider walk has scored {{out:greedy-walk:distances_taken}} papers and left {{out:greedy-walk:never_scored}} alone, and it returns {{out:greedy-walk:true_ten_found}} of the true ten. The one that it misses is ranked {{out:greedy-walk:missed_true_rank}}th by exact search, so the walk lost a paper from the middle of the list while finding others that score lower.

The book's own walk is `search_layer` in `lib/graph.py`. It uses heaps in place of the example's sorted lists, and two of its lines carry the rule:

```python
if len(kept) >= ef and -negative < kept[0][0]:
    break                                        # the best paper still to open scores below the worst one kept
if len(kept) < ef or s > kept[0][0]:             # a new paper is kept, and later opened, only if it beats the worst one
```

The hand-built graphs in the next section are searched with it. After that, the graphs and the searches are faiss's.

## Add two-way links and layers {#links-and-layers}

A [walk](#neighbour-graph) reaches a paper only along a link that leads to it, and linking each paper to its nearest doesn't make sure that there is one. Being among a paper's 16 nearest isn't mutual: a paper on the edge of its subject has 16 nearest papers like any other, and may be on nobody else's list. Of the first 5,000 papers, {{out:hnsw-by-hand:one_way_links_no_link_in}} are on no list at all, so no walk that starts elsewhere can find them.

[Example: hnsw-by-hand](../examples/hnsw-by-hand.py)

The repair is to make each link in both directions, so that a paper that nothing pointed to gets a way in from every paper it points to. With two-way links, every one of the 5,000 has a link in. Over 1,000 abstract queries at width 32, recall at ten rises from {{out:hnsw-by-hand:one_way_links_recall_abstracts}} to {{out:hnsw-by-hand:two_way_links_recall_abstracts}}, for about two-thirds more [work](#inverted-file), the comparisons that each query takes.

Not all of that gain comes from the direction. Reversing the links also adds some, and a two-way paper holds {{out:hnsw-by-hand:two_way_links_mean_links}} on average where a one-way paper holds 16. One-way links to the 24 nearest, about as many, reach {{out:hnsw-by-hand:one_way_24_links_recall_abstracts}}. So the larger part of the gain is the extra links, and the rest is that they lead both ways.

HNSW then adds layers. Each paper draws a top layer at random, and most papers stay on the bottom one. A search begins on the top layer, keeps one best paper there, and moves down, so only the bottom layer gets the full walk. Because few papers sit on the upper layers, their links span longer distances, and a few comparisons bring the search close to the question before the wide walk begins. The [Primer's section on HNSW](https://rollingedition.com/primer-on-search-relevance/s/hnsw-recall-for-speed) draws the layers.

At this size the layers save little. Walking the bottom layer alone from row 0 takes {{out:hnsw-by-hand:bottom_layer_fixed_entry_work}} comparisons a query, and entering from the top takes {{out:hnsw-by-hand:whole_hnsw_neighbour_rule_work}}, with the same recall. Layers give the walk a better start. They don't find papers that a walk along the bottom would lose.

The last part is the **neighbour rule**, which decides which links a paper gets. Suppose that a new paper may take two links, and has three candidates. P scores 9 with it, Q scores 8 and R scores 5. The two nearest are P and Q. But P and Q score 10 with each other, so they are nearer to each other than to the new paper, and a walk that reaches P finds Q without a second link. The rule therefore keeps a candidate only if it scores higher with the new paper than with every neighbour already kept. It takes P, passes over Q, and takes R, which scores only 2 with P and leads somewhere else. faiss applies the same rule in [its own build](https://raw.githubusercontent.com/facebookresearch/faiss/v1.16.1/faiss/impl/HNSW.cpp), and the HNSW paper reports that it helps most at high recall and on clustered data.

On these 5,000 papers the rule does as well with fewer links. A paper on its bottom layer holds {{out:hnsw-by-hand:whole_hnsw_neighbour_rule_mean_links}} links on average, against {{out:hnsw-by-hand:whole_hnsw_plain_nearest_mean_links}} when each paper takes its plain nearest. Recall is {{out:hnsw-by-hand:whole_hnsw_neighbour_rule_recall_abstracts}} against {{out:hnsw-by-hand:whole_hnsw_plain_nearest_recall_abstracts}}, for nearly the same work. The difference in recall is small and comes from one build, so take the shorter lists as the result.

faiss's graph, built with the same settings, reaches the same recall as the hand-built one for nearly the same work: {{out:hnsw-by-hand:faiss_hnsw_work}} comparisons a query, against {{out:hnsw-by-hand:whole_hnsw_neighbour_rule_work}}. What you have built by hand is what the library runs.

Two settings fix a graph's shape when it is built. `M` sets how many links a paper may keep: at most M on each upper layer, and twice that on the bottom one. `efConstruction` is the width of the walk that looks for a new paper's candidates. The book's own graph uses M 16 and efConstruction 80. That is our choice, inside the range of 5 to 48 that [the HNSW paper](https://arxiv.org/pdf/1603.09320) calls reasonable for M. The [default graph](#find-a-title) of chapter 1 keeps faiss's settings, M 32 and efConstruction 40, so its figures differ from these.

## Widen the search and count what it wins {#search-width}

Once a graph is built, a search can still change one thing: the [width of its walk](#neighbour-graph), which faiss calls `efSearch`. Here the same graph of all 100,000 papers is searched at five widths, each double the last.

[Example: ef-sweep](../examples/ef-sweep.py)

Widening the search wins titles back, and each title costs more than the one before:

| Width | Titles found, of 2,000 | Recall, titles | Recall, abstracts | Comparisons per title |
| --- | --- | --- | --- | --- |
| 16 | {{out:ef-sweep:efSearch_16_titles_found}} | {{out:ef-sweep:efSearch_16_recall_titles}} | {{out:ef-sweep:efSearch_16_recall_abstracts}} | {{out:ef-sweep:efSearch_16_work_titles}} |
| 32 | {{out:ef-sweep:efSearch_32_titles_found}} | {{out:ef-sweep:efSearch_32_recall_titles}} | {{out:ef-sweep:efSearch_32_recall_abstracts}} | {{out:ef-sweep:efSearch_32_work_titles}} |
| 64 | {{out:ef-sweep:efSearch_64_titles_found}} | {{out:ef-sweep:efSearch_64_recall_titles}} | {{out:ef-sweep:efSearch_64_recall_abstracts}} | {{out:ef-sweep:efSearch_64_work_titles}} |
| 128 | {{out:ef-sweep:efSearch_128_titles_found}} | {{out:ef-sweep:efSearch_128_recall_titles}} | {{out:ef-sweep:efSearch_128_recall_abstracts}} | {{out:ef-sweep:efSearch_128_work_titles}} |
| 256 | {{out:ef-sweep:efSearch_256_titles_found}} | {{out:ef-sweep:efSearch_256_recall_titles}} | {{out:ef-sweep:efSearch_256_recall_abstracts}} | {{out:ef-sweep:efSearch_256_work_titles}} |

Going from width 16 to 64 wins {{out:ef-sweep:from_16_to_64_titles_won}} titles and adds {{out:ef-sweep:from_16_to_64_work_added}} comparisons to every search. Going from 64 to 256, four times as wide again, wins {{out:ef-sweep:from_64_to_256_titles_won}} and adds {{out:ef-sweep:from_64_to_256_work_added}}. Every search pays for the wider walk, though only a few titles need it, and in the second step a title costs about ten times what it did in the first.

The width is picked in the same way as [chapter 3's lists](#nprobe-dial): the smallest setting on the sweep whose recall on the tuning half of the abstracts reaches 0.97. Width 32 falls short there, at {{out:ef-sweep:efSearch_32_tuning_recall_abstracts}}, so the choice is {{out:ef-sweep:chosen_ef_search}}. On the judging half, which took no part in the choice, it reaches {{out:ef-sweep:judging_recall_abstracts}}.

On titles the same width stays under 0.97, as the table shows. The clusters fell short there too, because the target was set on abstracts alone. [Chapter 10](#tune-then-judge) repairs the target, and until then the book keeps width 64, so that its chapters can be compared.

## Set the graph against the clusters {#graph-against-clusters}

A graph and a set of clusters can be compared fairly only where they find the same share of the answers. At their reference settings they don't: on titles, the graph's recall is higher than [the clusters'](#nprobe-dial). So hold the graph at width 64, and open more lists until the clusters match it.

[Example: clusters-or-graph](../examples/clusters-or-graph.py)

The clusters do {{out:clusters-or-graph:work_ratio_titles}} times the graph's work for the same recall on titles. The graph reaches {{out:clusters-or-graph:graph_efSearch_64_recall_titles}} at {{out:clusters-or-graph:graph_efSearch_64_work_titles}} comparisons a title. The first setting at which the clusters match it is 24 lists, and that takes {{out:clusters-or-graph:clusters_nprobe_24_work_titles}}.

![At every recall that both lines reach, the graph's line lies to the left of the clusters', at fewer comparisons per title.](../examples/figures/recall-against-work-on-titles.svg "Recall at ten on titles against comparisons per title, for the graph by width and the clusters by lists probed")

{{fig:recall-against-work-on-titles}} shows that the gap isn't special to one setting. Pick a recall that both lines reach and read across: the graph's line is always to the left, at less work. A cluster search has to score a whole list to find the few papers in it that matter, while a walk scores only the links of papers that already look promising.

The ratio belongs to these 316 clusters. A finer split does better: with 1,265 clusters, [chapter 3](#the-rule-of-thumb) reached the same recall on abstracts as with 316 for about a fifth less work, so the gap to the graph may be narrower.

Nor does it say that the graph answers eight times faster. The count leaves out following the links and fetching each vector from wherever it lies in memory, while a cluster's list is read in order. Time both on your own server before you choose on speed.

The researcher's title, at least, is settled. The graph returns its paper at widths 16, 32 and 64, where the clusters needed {{out:clusters-or-graph:opening_list_rank}} lists. But at this size [exact search](#ask-in-words) still finds everything, and a graph is worth its misses only where the work that it saves matters to you.

## Find the papers with no way in {#papers-with-no-way-in}

Widening the walk works only if some link leads to the paper. A paper that no other paper links to on the bottom layer, where the full walk runs, has **no way in**.

How can there be one, when [links are made both ways](#links-and-layers)? They are made both ways, but they aren't kept both ways. When a paper joins, each neighbour that it picks links back to it. If that makes a neighbour's list too long, its links are picked again by the neighbour rule, and the link back may be dropped. The new paper still links out to that neighbour, but nothing returns. If all its neighbours do the same, the paper can lead a walk elsewhere and never be found by one.

[Example: papers-nobody-can-reach](../examples/papers-nobody-can-reach.py)

In the book's graph, {{out:papers-nobody-can-reach:no_way_in}} of the 100,000 papers have no way in. One is {{out:papers-nobody-can-reach:example_no_way_in}}. Search for it with its own stored vector, the best query that it could have, and exact search ranks it first. The graph misses it at widths 16, 64 and 256, and misses the others at every one of those widths too.

Most misses aren't like that. In a sample of 10,000 papers, each searched with its own vector, {{out:papers-nobody-can-reach:sample_missed_efSearch_16}} are missed at width 16, and only {{out:papers-nobody-can-reach:sample_missed_efSearch_256}} at 256. Those that came back had links leading to them, and the narrow walk stopped too early. Of those still missing, {{out:papers-nobody-can-reach:sample_missed_efSearch_256_no_way_in}} have no way in.

A paper can also be cut off when it does have links in, if they all come from papers that are cut off themselves. So the example checks from the other end as well: it follows every bottom-layer link outward from the entry paper and lists what it never reaches. Here the two lists are the same.

You can run the check on any graph whose links your library lets you read. Follow the links from the entry paper, collect the papers never reached, and search for each with its own vector. That last step needs vectors of [equal length](#what-near-means), or a longer vector may outscore a paper on its own query. If the library hides its links, search for every paper by its own vector at a large width, and what stays missing is your list.

The repair doesn't have to touch the graph. Keep the list, score those papers exactly beside every walk, and merge the two results. Here that adds {{out:papers-nobody-can-reach:no_way_in}} comparisons to a search and makes every one of them findable.

**Working rule:** When a graph misses a paper that exact search finds, search for it again at a much larger width. If it comes back, the width was too small, and you can weigh what the wider search costs. If it doesn't, stop widening: look for a way in, and score the paper beside the graph if there is none.

## Build twice, get one graph? {#build-with-threads}

The [papers with no way in](#papers-with-no-way-in) depend on which links each paper happened to keep, so a list of them is good only for the graph that it came from. If you build again from the same papers, do you get the same graph? [Exact search](#whole-numbers) gives the same ten at any thread count. A build has more to go wrong, because each paper is linked to papers that joined before it, and threads that add papers side by side can finish in a different order each time.

Two libraries answer differently. The second is **usearch**, which has a graph index of its own and appears in later chapters.

[Example: one-graph-or-many](../examples/one-graph-or-many.py)

Each graph is built over the first 20,000 papers and identified by a digest of its bytes, so two builds with one digest are the same graph. faiss gives one graph whether it builds with one, two or four threads. usearch gives one graph three times over with one thread, and with two threads its three builds aren't all the same.

The difference reaches the reader. The three one-thread graphs return the same ten papers for every title, and the two-thread graphs don't agree on every one of them. A recall measured on one two-thread build is therefore a figure for that build, and the next may return different papers.

faiss repeats because of how it adds papers, not by luck. Its [source at {{version:faiss-cpu}}](https://raw.githubusercontent.com/facebookresearch/faiss/v1.16.1/faiss/impl/HNSW.h) says that `add()` uses only a deterministic build without locks. According to the [changelog](https://raw.githubusercontent.com/facebookresearch/faiss/v1.16.1/CHANGELOG.md), release 1.15.1 brought that build in and removed the older one, which used locks. A graph built with an earlier release carries no such promise.

## Run a graph index in service {#graphs-in-service}

A graph that worked on the day it was built can lose papers later without any change to the code that searches it. Four records would show it.

1. **List the papers with no way in, at every build.** Recall can't show them: {{out:papers-nobody-can-reach:no_way_in}} papers in 100,000 are too few to move an average, and each is lost to any search that doesn't start on it. Record their IDs beside the graph, and make the list again after any change to the collection, the library or the settings. The counts in this chapter hold for this collection only.

2. **Write the query set beside every recall.** At width 64 the graph reaches {{out:ef-sweep:efSearch_64_recall_titles}} on titles and {{out:ef-sweep:efSearch_64_recall_abstracts}} on abstracts. Record both, since either one alone would describe a different index.

3. **Record the library's version, the build threads and the graph's digest.** Build twice at each upgrade and compare the digests. If they differ, every measurement needs the digest of the graph that it was made on.

4. **Budget memory for the links.** They take {{out:ef-sweep:link_bytes_per_paper}} bytes a paper here, beside 1,536 for the vector, and `M` fixes that when the graph is built. Record the size of the saved index as well as its work. [Chapter 6](#where-the-bytes-go) adds up the rest.

What this chapter decided:

- The book's own graph uses M 16 and efConstruction 80, and is searched at width 64 until chapter 10 repairs the target.
- faiss builds every graph of 100,000 papers. usearch is used at 50,000 or fewer, always with one build thread.
- Two indexes are compared by their work at equal recall, on one named query set.
- Width repairs a walk that stopped too early. It can't repair a missing link, so those papers are listed and scored beside the graph.
