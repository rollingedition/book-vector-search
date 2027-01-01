---
chapter_id: keep-index-true
---

# Keep the index true as papers arrive, change and leave

By the end of this chapter you can say what growth, deletes, revisions and turnover each cost an index, and tell from a weekly check when a rebuild pays.

Nobody changed a setting in the finder, and it got worse. When the collection had 10,000 papers, the graph's recall on titles was {{out:same-settings-more-papers:recall_titles_10000}}. At 100,000 papers and the same search width it's {{out:same-settings-more-papers:recall_titles_100000}}, and each search does more work for it. Nothing was logged, because nothing failed.

Growth is one way for this to happen, and there are others. Papers from other fields join. Papers are withdrawn, and authors send revisions. A finder that shows only recent papers drops its oldest every week. This chapter measures what each of those does to an index.

The obvious measure of a change is the recall before it and after it, and that comparison misleads. Take an index of a few papers that returns two for each question. For one question the nearest two are P and Q, but the index has a fault and never finds Q. It returns P and R, so its recall is 0.5. Then Q is withdrawn. The nearest two of the papers left are P and R, the index returns P and R again, and its recall is 1.0. The fault is still there. The answer didn't change either. What moved was the truth that it's scored against.

So where it can be, a changed index is set beside a **fresh build**, which is a second index of the same kind, made from exactly the papers that remain and scored against the same true answers. Any difference between the two is what the changes did. Because recall can be bought with work, the two are compared as [chapter 4](#graph-against-clusters) compared the graph with the clusters: by the work each needs for the same recall.

## Growing with the same settings {#more-papers}

Start with the change that leaves no old index to blame. In this run each size of the collection gets a graph of its own, built from nothing with M 16 and efConstruction 80, the settings from [chapter 4](#links-and-layers), and searched at width 64.

[Example: same-settings-more-papers](../examples/same-settings-more-papers.py)

| Papers | Titles: recall, comparisons | Abstracts: recall, comparisons |
| --- | --- | --- |
| 10,000 | {{out:same-settings-more-papers:recall_titles_10000}}, {{out:same-settings-more-papers:work_titles_10000}} | {{out:same-settings-more-papers:recall_abstracts_10000}}, {{out:same-settings-more-papers:work_abstracts_10000}} |
| 20,000 | {{out:same-settings-more-papers:recall_titles_20000}}, {{out:same-settings-more-papers:work_titles_20000}} | {{out:same-settings-more-papers:recall_abstracts_20000}}, {{out:same-settings-more-papers:work_abstracts_20000}} |
| 100,000 | {{out:same-settings-more-papers:recall_titles_100000}}, {{out:same-settings-more-papers:work_titles_100000}} | {{out:same-settings-more-papers:recall_abstracts_100000}}, {{out:same-settings-more-papers:work_abstracts_100000}} |

Ten times the papers take far less than ten times the comparisons, which is what a graph is for. The price is in the other number. Recall falls on both sets of questions, and it falls at every step.

Could the titles' own papers be the cause? Each title belongs to a paper, and at 10,000 papers only {{out:same-settings-more-papers:titles_with_own_paper_10000}} of the 2,000 titles have theirs in the collection. Those titles reach {{out:same-settings-more-papers:recall_titles_with_own_paper_10000}}, and the others {{out:same-settings-more-papers:recall_titles_without_own_paper_10000}}, so the titles' own papers don't explain the fall. The abstracts belong to no paper in the collection, and they fall too.

What stayed still is the width. A search at width 64 keeps its best 64 papers as it walks, whether it walks among 10,000 or 100,000, so the same number is a smaller allowance in a larger place. That suggests the repair, and it works. At 100,000 papers, width {{out:same-settings-more-papers:width_to_match}} brings titles back to {{out:same-settings-more-papers:recall_titles_at_that_width}}, for {{out:same-settings-more-papers:work_titles_at_that_width}} comparisons. That's {{out:same-settings-more-papers:work_ratio_to_smallest}} times what the same recall cost at 10,000 papers. Building the graph again would win nothing back, since nothing has happened to this one since it was built.

**Working rule:** Measure recall again as the collection grows, at the width you serve. If it falls below your target and papers have only been added, widen the search first. If papers have also been removed or replaced, build one fresh graph and compare, as [the weekly check](#drift-in-service) does.

## What a changed mix does to the centres {#a-changed-mix}

Imagine that the finder had opened for computer science alone, with clusters whose 316 centres were learned from those papers. Later the other fields joined, and each of their papers was filed under the nearest of those centres. Nothing about this fails. Every paper has a nearest centre, however far away it is.

The trouble is how many papers share one. Picture three centres among the computer-science papers, and a thousand math papers arriving together, all off to one side. Whichever centre is nearest to that side is the nearest for all of them, so its list takes the whole thousand and the other two take none. A math question then has to compare a thousand papers to open a single list. Centres learned from all the papers would have put several among the math papers, and split them.

[Example: a-new-mix-of-fields](../examples/a-new-mix-of-fields.py)

The real papers do the same. Under the old centres, the number of lists that it takes to hold half of the math papers is {{out:a-new-mix-of-fields:old_lists_holding_half_of_math}}. Under centres learned from every paper it's {{out:a-new-mix-of-fields:fresh_lists_holding_half_of_math}}. The largest list has {{out:a-new-mix-of-fields:old_largest_list}} papers with the old centres, and {{out:a-new-mix-of-fields:fresh_largest_list}} with the fresh ones.

Recall gives no warning of this. At `nprobe` 8, math titles reach {{out:a-new-mix-of-fields:math_old_nprobe_8_recall_titles}} with the old centres and {{out:a-new-mix-of-fields:math_fresh_nprobe_8_recall_titles}} with the fresh ones, so the old centres look better. They get there with {{out:a-new-mix-of-fields:math_old_nprobe_8_work}} comparisons for each title, against {{out:a-new-mix-of-fields:math_fresh_nprobe_8_work}}.

The table compares the two at nearly the same recall, on the {{out:a-new-mix-of-fields:math_titles}} math titles and the {{out:a-new-mix-of-fields:cs_titles}} from computer science.

| Titles from | Fresh centres: `nprobe`, recall, comparisons | Old centres: `nprobe`, recall, comparisons | Old work over fresh |
| --- | --- | --- | --- |
| Math | 16, {{out:a-new-mix-of-fields:math_16_fresh_recall_titles}}, {{out:a-new-mix-of-fields:math_16_fresh_work}} | {{out:a-new-mix-of-fields:math_16_setting}}, {{out:a-new-mix-of-fields:math_16_recall_titles}}, {{out:a-new-mix-of-fields:math_16_work}} | {{out:a-new-mix-of-fields:math_16_work_ratio}} |
| Math | 32, {{out:a-new-mix-of-fields:math_32_fresh_recall_titles}}, {{out:a-new-mix-of-fields:math_32_fresh_work}} | {{out:a-new-mix-of-fields:math_32_setting}}, {{out:a-new-mix-of-fields:math_32_recall_titles}}, {{out:a-new-mix-of-fields:math_32_work}} | {{out:a-new-mix-of-fields:math_32_work_ratio}} |
| Computer science | 16, {{out:a-new-mix-of-fields:cs_16_fresh_recall_titles}}, {{out:a-new-mix-of-fields:cs_16_fresh_work}} | {{out:a-new-mix-of-fields:cs_16_setting}}, {{out:a-new-mix-of-fields:cs_16_recall_titles}}, {{out:a-new-mix-of-fields:cs_16_work}} | {{out:a-new-mix-of-fields:cs_16_work_ratio}} |

The field that joined pays {{out:a-new-mix-of-fields:math_32_work_ratio}} to {{out:a-new-mix-of-fields:math_16_work_ratio}} times as much for the same recall. The field that the centres were learned from pays {{out:a-new-mix-of-fields:cs_16_work_ratio}} times, so the people who opened the finder, and who test it with their own questions, are the last to notice.

**Working rule:** When a field joins, look at the largest list before you look at recall. If that list has grown much faster than the collection, learn the centres again from every paper, and compare the two sets at equal recall. If it hasn't, keep the centres you have.

## What a delete leaves in the graph {#deletes}

A withdrawn paper must stop appearing in answers. For clusters that's simple, because the paper can be taken out of its list. In a graph, other papers may be reached only [through the links of that one](#papers-with-no-way-in). faiss's HNSW graph doesn't offer a delete at all, and the attempt in the example below is {{out:delete-and-search:faiss_graph_remove}}. usearch, which [chapter 4](#build-with-threads) introduced as the second graph library, does offer one. It leaves the paper where it is and marks it.

A tombstone is a mark that says an item has been deleted while its record stays in place. It suits records that are costly, or unsafe, to remove at once. In a graph index, a search can still pass through a marked vector to reach others, but leaves it out of the results.

To see what that does to a walk, go back to the [five papers of chapter 4](#neighbour-graph). Their scores against the question are A 1, B 5, C 4, D 2 and E 7. A links to B and C, B to A and D, C to A and E, D to B, and E to C and D. A walk that starts at A and keeps one paper scores B and C and moves to B. From there it sees only D, which is worse, so it stops. It has scored four papers, and it returns B without ever finding E.

Remove B, leave its tombstone, and walk again:

1. The walk scores B and C. B is marked, so it can't take the one place in the list, and C takes it.
2. B still has the best score of the papers waiting, so the walk opens B first. It scores D, which is worse than C.
3. It opens C, scores E at 7, and returns E.

The walk scored B, opened it and followed its link to D, all for a paper that it can't return. That's the cost. But B no longer filled the list, so the walk didn't stop there, and it reached a better answer than before. A tombstone adds work, and the recall that you measure can go up.

usearch's source follows the same steps. A removal marks the slot that holds the paper as free and erases its key, and leaves the vector and its links alone ([index_dense.hpp, lines 1666 to 1674](https://github.com/unum-cloud/USearch/blob/v2.26.6/include/usearch/index_dense.hpp#L1666-L1674)). The search queues each new neighbour that scores well enough, and only then checks whether it may enter the answer list ([index.hpp, lines 4776 to 4782](https://github.com/unum-cloud/USearch/blob/v2.26.6/include/usearch/index.hpp#L4776-L4782)). [FreshDiskANN](https://arxiv.org/abs/2105.09613), a design for graphs that change, treats deleted points in the same way in its section 4.2. A filter in faiss does the reverse: the papers that it rejects still fill the walk's list, so in [chapter 5](#inside-the-index) a filter couldn't make a walk longer. In usearch it can.

[Example: delete-and-search](../examples/delete-and-search.py)

Here a usearch graph of 20,000 papers loses some of them at random, up to 60%. Its figures aren't those of the faiss graph of the same size in [the first section](#more-papers), since the two libraries build different graphs. Read at one width, the largest delete looks like a gain. Recall at width 64 goes from {{out:delete-and-search:before_at_64_recall_titles}} to {{out:delete-and-search:removed_60_at_64_recall_titles}}. The work goes from {{out:delete-and-search:before_at_64_work}} comparisons to {{out:delete-and-search:removed_60_at_64_work}}, which is the cost that the recall figure hides. The fair comparison is with a fresh build of the papers left, at the same recall.

| Removed | Fresh build at width 64: recall, comparisons | After the delete: width, recall, comparisons | Work over fresh |
| --- | --- | --- | --- |
| 10% | {{out:delete-and-search:removed_10_fresh_recall_titles}}, {{out:delete-and-search:removed_10_fresh_work}} | {{out:delete-and-search:removed_10_setting}}, {{out:delete-and-search:removed_10_recall_titles}}, {{out:delete-and-search:removed_10_work}} | {{out:delete-and-search:removed_10_work_ratio}} |
| 30% | {{out:delete-and-search:removed_30_fresh_recall_titles}}, {{out:delete-and-search:removed_30_fresh_work}} | {{out:delete-and-search:removed_30_setting}}, {{out:delete-and-search:removed_30_recall_titles}}, {{out:delete-and-search:removed_30_work}} | {{out:delete-and-search:removed_30_work_ratio}} |
| 60% | {{out:delete-and-search:removed_60_fresh_recall_titles}}, {{out:delete-and-search:removed_60_fresh_work}} | {{out:delete-and-search:removed_60_setting}}, {{out:delete-and-search:removed_60_recall_titles}}, {{out:delete-and-search:removed_60_work}} | {{out:delete-and-search:removed_60_work_ratio}} |

A small share of tombstones costs little, and a large one nearly doubles the work. At 60% the ratio is {{out:delete-and-search:removed_60_work_ratio_at_fresh_32}} beside a fresh search at width 32, and {{out:delete-and-search:removed_60_work_ratio_at_fresh_96}} beside one at width 96. The number of removed papers that came back, over every search, is {{out:delete-and-search:removed_returned}}.

Cutting the detours out sounds like the repair. usearch's `remove` takes `compact=True`, which deletes the links that lead to removed papers and puts nothing in their place. In the toy, that leaves D with no link to follow. On the real graph it takes recall at width 64 from {{out:delete-and-search:removed_60_at_64_recall_titles}} to {{out:delete-and-search:links_cut_at_64_recall_titles}}. The work falls as well, to {{out:delete-and-search:links_cut_at_64_work}} comparisons, because the walk runs out of links to follow.

Compaction is rewriting stored data without the parts that are deleted or out of date, so that reads stop paying for them. [Open Table Formats](https://rollingedition.com/open-table-formats/s/compaction) does it to files. For this graph, the form that keeps recall is a rebuild from the papers that remain. usearch's [Python reference](https://unum-cloud.github.io/USearch/python/reference.html) suggests marking entries deleted when an index is extremely large, and recommends rebuilding in other cases.

Clusters owe nothing here. With the same 60% taken out of their lists, the old clusters at `nprobe` {{out:delete-and-search:clusters_setting}} reach recall {{out:delete-and-search:clusters_recall_titles}}, beside {{out:delete-and-search:clusters_fresh_recall_titles}} for fresh ones at `nprobe` 16, and do {{out:delete-and-search:clusters_work_ratio}} times their work. The papers left at random, so the centres still fit those that stayed. A delete that empties one subject would be closer to the [changed mix](#a-changed-mix). One trap remains in faiss: its flat and code indexes shift the row number of every paper after a deleted one. The faiss guide to [special operations on indexes](https://github.com/facebookresearch/faiss/wiki/Special-operations-on-indexes) says so, and `IndexIDMap2` avoids it by storing each paper's number.

**Working rule:** After each batch of deletes, record the share of the graph's slots that hold removed papers. In usearch that's `1 - len(index) / index.stats.nodes`. Leave a small share alone. Plan a rebuild before it reaches the share at which the extra work is more than you'd pay, and don't cut the links instead.

## Replacing a revised paper {#revised-papers}

A revision is a delete and an add together. The paper is the same, so it keeps its row number, but its text has changed and so has its vector. What could go wrong is that the finder shows the paper twice, or goes on matching it by words that its authors have taken out. The collection has no revisions' vectors, so in this run the paper's own title query stands in for the new one.

[Example: replace-a-revised-paper](../examples/replace-a-revised-paper.py)

| Step | Slots in the graph | Papers | Old vector in the saved index |
| --- | --- | --- | --- |
| Built | {{out:replace-a-revised-paper:built_slots}} | {{out:replace-a-revised-paper:built_papers}} | {{out:replace-a-revised-paper:built_old_vector_saved}} |
| Paper removed | {{out:replace-a-revised-paper:removed_slots}} | {{out:replace-a-revised-paper:removed_papers}} | {{out:replace-a-revised-paper:removed_old_vector_saved}} |
| New vector added | {{out:replace-a-revised-paper:replaced_slots}} | {{out:replace-a-revised-paper:replaced_papers}} | {{out:replace-a-revised-paper:replaced_old_vector_saved}} |

After the removal the slot is a tombstone, with the old vector still in it. The add doesn't put a new slot beside it. It takes the freed one ([index_dense.hpp, lines 2197 to 2201](https://github.com/unum-cloud/USearch/blob/v2.26.6/include/usearch/index_dense.hpp#L2197-L2201)), writes the new vector over the old, and links it again ([lines 2232 to 2234](https://github.com/unum-cloud/USearch/blob/v2.26.6/include/usearch/index_dense.hpp#L2232-L2234)). A search for the new vector then finds the paper first, and the number of times it appears among the ten is {{out:replace-a-revised-paper:times_returned}}.

Adding the paper without removing it first is {{out:replace-a-revised-paper:added_twice}}, because usearch takes one entry for each key unless you ask for more. So a revised paper can't be there twice. It can be missing, if the removal ran and the add that should have followed didn't.

The middle row matters to anyone who has to delete a paper for good, for a legal or a privacy request. A removal hides the paper from searches, and its vector stays in memory, and in every file that the index is saved to, until another paper takes the slot. To erase it, build a new index from the papers that remain, then destroy the old index, its saved files and their backups, along with the paper's text and vector wherever else you store them.

**Working rule:** After each batch of revisions, compare the number of papers in the index with the number before. If it has fallen, find the rows that were removed and never added back, and add them. Then search for a sample of the new vectors, and check that each finds its own paper.

## A moving window of papers {#churn}

A finder of recent papers never stops changing: every week some papers arrive and as many leave. Churn is the steady replacement of a collection's items, some arriving as others leave. The collection can stay the same size while an index that is updated in place, and never rebuilt, can get worse at searching it.

In this run the finder keeps a window of 20,000 papers. Each turn removes the oldest 5,000 and adds the next 5,000 to the same graph, and after four turns not one of the first papers is left. That's 20,000 removals, more than in the delete. What would you expect the graph to look like? If removals are what cost, the work should have climbed, and recall should be as good as ever.

[Example: turn-over-the-collection](../examples/turn-over-the-collection.py)

It's the other way round. Work at width 64 has risen by {{out:turn-over-the-collection:churned_work_rise_percent}}%. Recall has gone from {{out:turn-over-the-collection:turn_0_recall_titles}} to {{out:turn-over-the-collection:turn_4_recall_titles}}. To see why the delete was no guide, the run reaches the same 20,000 papers by a second route. It adds all the arrivals first and removes the old papers afterwards, so that nothing is added after a removal.

| Graph of the last window | Slots | At width 64: recall, comparisons | Comparisons for the fresh build's recall | Over fresh |
| --- | --- | --- | --- | --- |
| Fresh build | {{out:turn-over-the-collection:fresh_slots}} | {{out:turn-over-the-collection:churned_fresh_recall_titles}}, {{out:turn-over-the-collection:churned_fresh_work}} | {{out:turn-over-the-collection:churned_fresh_work}} | 1 |
| Removed papers left in place | {{out:turn-over-the-collection:in_place_slots}} | {{out:turn-over-the-collection:in_place_64_recall_titles}}, {{out:turn-over-the-collection:in_place_64_work}} | {{out:turn-over-the-collection:in_place_work}}, at width {{out:turn-over-the-collection:in_place_setting}} | {{out:turn-over-the-collection:in_place_work_ratio}} |
| Churned, slots reused | {{out:turn-over-the-collection:churned_slots}} | {{out:turn-over-the-collection:turn_4_recall_titles}}, {{out:turn-over-the-collection:turn_4_work}} | {{out:turn-over-the-collection:churned_work}}, at width {{out:turn-over-the-collection:churned_setting}} | {{out:turn-over-the-collection:churned_work_ratio}} |

The second row is the delete again: recall holds, and the work nearly doubles. The third has no removed papers in it at all. Each arrival took a slot that a removal had freed, as the [revised paper](#revised-papers) did, so there are as many slots as papers and no detours to walk. What it has lost is recall.

So removed papers left in place cost work, and slots reused cost recall. By the time each graph gives the fresh build's recall, the two bills are much the same size. They arrive on different meters, though, and someone who watches only one of the two will miss the other.

Why reuse costs recall wasn't measured here. The source does show something that could matter. When an arrival takes a slot, usearch clears that slot's own links and makes new ones, but it leaves the links that other papers have to it ([index.hpp, lines 3431 to 3435](https://github.com/unum-cloud/USearch/blob/v2.26.6/include/usearch/index.hpp#L3431-L3435)). Those links were chosen because the old paper was near. They now lead to the paper that replaced it, wherever that is.

{{fig:churn-recall-and-work}} follows the churned graph turn by turn. The dashed line is the fresh build of the last window. In the top panel recall falls most at the first turn and by less at each turn after it, and ends well below that line. In the bottom panel the work stays close to its own dashed line.

![The churned graph's recall at ten on titles falls over four quarter-turnovers, below a dashed line for a fresh build of the same papers, while its work per query rises slightly.](../examples/figures/churn-recall-and-work.svg "Recall at ten on titles and work per query over four quarter-turnovers, for the churned graph and a fresh build of the same papers")

**Working rule:** Where papers arrive as others leave, count the papers replaced since the last build as well as the share removed. The share goes back to zero each time the slots are filled, and the count doesn't. Watch recall for the first and work for the second.

## What to record in service {#drift-in-service}

A fresh build settles whether an index has gone stale, and building one every week only to ask is wasteful. The check below builds nothing until there's a reason to.

**The weekly check.** Keep one fixed set of titles. On the day of a build, and every week after it, find each title's true ten by exact search over the current papers, then search the index at the width you serve. Write down the recall and the comparisons for each title. Decide in advance how far each may move from its value on the day of the build. Suppose the limits are a fall of 0.02 in recall and a rise of 20% in work. Those two are only for this example: yours depend on what your readers would notice and what your servers can carry. This is what the check would have said in the last two runs, which start from the same graph:

| What happened since the build | Recall | Comparisons | Limit crossed | What to do |
| --- | --- | --- | --- | --- |
| Nothing: the day of the build | {{out:turn-over-the-collection:turn_0_recall_titles}} | {{out:turn-over-the-collection:turn_0_work}} | none | keep it |
| One turn of the window | {{out:turn-over-the-collection:turn_1_recall_titles}} | {{out:turn-over-the-collection:turn_1_work}} | none: recall is down {{out:turn-over-the-collection:turn_1_recall_fall_titles}} | keep it |
| Two turns | {{out:turn-over-the-collection:turn_2_recall_titles}} | {{out:turn-over-the-collection:turn_2_work}} | recall, down {{out:turn-over-the-collection:turn_2_recall_fall_titles}} | build fresh and compare |
| 60% removed, none added | {{out:delete-and-search:removed_60_at_64_recall_titles}} | {{out:delete-and-search:removed_60_at_64_work}} | work, up {{out:delete-and-search:work_rise_percent}}% | build fresh and compare |

A crossed limit is a reason to build one fresh index, and it isn't yet a reason to serve it. Growth lowers recall and raises work too, and in [the first section](#more-papers) the graph that had fallen was itself a fresh build. So set the two side by side, at the recall you serve:

- **The fresh build needs less work for that recall, by more than you accept:** serve it. After four turns, the churned graph needs {{out:turn-over-the-collection:churned_extra_work}} more comparisons a search than the fresh one. A rebuild pays when that saving, over all the searches until the next one, is worth more than the build. Comparisons don't measure a build, so time both on your own machine.
- **The two are about the same:** the collection has changed, and the index hasn't. Widen the search, and write down the new values as the ones to compare with.

Beside the check, record these:

1. **The share of slots removed, and the papers replaced since the last build.** Do it after every batch. A rising share warns of work, and a rising count warns of recall. When either passes the value that it had at your last useful rebuild, run the check that day.

2. **Removed papers that come back.** Search the sample for them after each batch. The churned graph returned {{out:turn-over-the-collection:churned_removed_returned}}. If you ever find one, stop serving that index and rebuild it, because it's a fault and no setting will tune it away.

3. **The largest cluster list.** Compare its size with its size at the build, and with the growth of the collection. If it's growing much faster, learn the centres again from every paper.

4. **The embedding model and its version.** Write them beside the index. If either changes, embed every paper again and build a new index, because scores between vectors from two models mean nothing.

5. **Papers that must be erased, each with its deadline.** Being removed doesn't take one off this list. Only a rebuild does, once the old index and its copies are destroyed.

What this chapter decided:

- A changed index is judged against a fresh build of the same papers, by the work each needs for the same recall.
- usearch {{version:usearch}} is the library for deletes and churn, on 20,000 papers, with one build thread.
- The weekly check watches recall and work together, since some changes show in only one of them.
- A crossed limit leads to one fresh build. If that needs less work for the same recall, serve it; if not, widen the search.
