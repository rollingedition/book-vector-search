---
chapter_id: nearest-clusters
---

# Search only the nearest clusters

By the end of this chapter you can sort a collection into clusters, search only the few nearest to a question, and choose how many to open on one set of queries while reporting on another.

A mathematician types a title about modular curves of prime level into the finder. Before exact search answers, it compares that title with all {{out:ivf-by-hand:computer_science_papers}} computer science papers in the collection, and with every paper on galaxies and proteins too. Almost all of that is waste, and a person could say so at a glance. The finder can't, because [a score](#what-near-means) exists only once the comparison has been made.

So the sorting has to happen before anyone asks. If papers that point the same way are filed together in advance, a search can compare the title with one stand-in for each group, and open only the groups whose stand-ins score well. The risk is as plain as the gain: a paper in a group that stays shut is never compared, and the finder won't say that it was skipped. This chapter builds such an index, then measures both sides of that bargain.

## Where clusters come from {#k-means-by-hand}

Nobody has to name the groups. Picture six papers as dots on a sheet, three towards the left edge and three towards the right, and two centres dropped at random, both among the dots on the left. File each dot under the centre nearest to it. One centre gets a dot or two on the left, and the other gets the rest, including everything on the right. Now move each centre to the middle of its own dots. The second centre is pulled to the right, so when the dots are filed again, the ones on the left that it had taken go over to the first centre. File, move, and repeat, and the two centres drift apart until each sits among three dots.

That loop is called k-means. K-means is an algorithm that sorts points into a chosen number of groups. It files each point under its nearest centre, moves each centre to the mean of its points, and repeats until little changes, which keeps each group's points close to its centre. A cluster is a group of points that a clustering method puts together because they lie near one another. In k-means, it is the set of points filed under the same centre.

The finder ranks by dot product, so its clusters must use the same measure of near. After each move we rescale the centre to length 2,000, the length that [chapter 1](#what-near-means) gave every paper, because otherwise a longer centre would attract papers by its length alone. Spherical k-means is k-means that compares points by direction: each joins the centre with the highest dot product, and each centre is rescaled to a fixed length after it moves. That is the form used here. On the whole collection the loop starts from 316 papers picked at random and runs for 15 rounds. Watch how many papers change list in each. Whether 316 is a good number comes [later](#the-rule-of-thumb).

[Example: clusters-by-hand](../examples/clusters-by-hand.py)

Most of the sorting happens early. In round 2, {{out:clusters-by-hand:moved_round_02}} papers change list, and by round 15 only {{out:clusters-by-hand:moved_round_15}} do, because the centres move less as their papers settle. The loop hasn't finished: {{out:clusters-by-hand:moved_in_last_round}} papers would still move if it ran again. Fifteen rounds is a budget that we set, and a search doesn't need the centres to be final. It needs only that every paper is filed under the centres it will be searched with.

Even a loop that ran until nothing moved would not have found the one right grouping. It stops at a grouping that another round can't change, and a different random start ends in a different one.

The loop never sees a field, yet it mostly recovers them. In {{out:clusters-by-hand:lists_mostly_one_field}} of the 316 lists, more than half the papers share a field, and in {{out:clusters-by-hand:lists_nine_tenths_one_field}} at least nine in ten do. Don't read a cluster as a topic, though. The three commonest fields in the most mixed list are {{out:clusters-by-hand:list_most_mixed_fields}} papers, and its papers have in common only that this centre scored highest with them.

`ivf.kmeans`, which the rest of the book calls, gives the same centres bit for bit. It is faster because it updates each centre's sum only for the papers that changed list.

## Count one search in the inverted file {#inverted-file}

With the papers filed, the title about modular curves can skip most of them. The structure it searches is an inverted file, which faiss shortens to IVF. An inverted file, in vector search, is a vector index that sorts the vectors into clusters and keeps a list of the vectors in each. A search opens only the few lists whose cluster centres lie nearest the query, and skips the rest. It does that in three steps:

1. Compare the query with all 316 centres.
2. Pick the centres that score highest.
3. Compare the query with every paper on those centres' lists, and return the ten that score best.

Probing is opening one of the clusters of an inverted file during a search, and comparing the query with every vector on its list. The more clusters a search probes, the less it misses and the more it costs. `nprobe` is the number of clusters that a search probes. Here the title goes through the three steps twice, probing one cluster and then 16.

[Example: ivf-by-hand](../examples/ivf-by-hand.py)

One list is cheap and not enough. It holds {{out:ivf-by-hand:papers_on_lists_nprobe_1}} papers, so with the centres the search makes {{out:ivf-by-hand:work_nprobe_1}} comparisons, and it returns only {{out:ivf-by-hand:true_ten_found_nprobe_1}} of the title's [true ten](#ground-truth). Nothing went wrong in the scoring. The true ten are filed in {{out:ivf-by-hand:lists_holding_its_true_ten}} different lists, and the search opened one of them. A paper's list is fixed when the index is built, so however close a paper is to the query, a search that doesn't open its list can't return it.

Sixteen lists bring back all {{out:ivf-by-hand:true_ten_found_nprobe_16}}, for {{out:ivf-by-hand:work_nprobe_16}} comparisons. The waste that this chapter opened on is nearly gone: of the {{out:ivf-by-hand:computer_science_papers}} computer science papers, the search compared the title with {{out:ivf-by-hand:computer_science_compared_nprobe_16}}.

Those totals are what this book calls work. A search's work is how many stored vectors or codes it compares with the query, with an index's own centres counted. Exact search's work is always {{out:load-the-papers:papers}}. Chapter 1's graph has work too: the {{out:find-by-title:compared_per_title}} papers that it compared with each title are the same count. We count comparisons and not seconds because the count is the same on every machine.

One title proves little, so the example also runs the 2,000 [abstract queries](#two-query-sets) at 16 lists. On average they get {{out:ivf-by-hand:recall_abstracts}} of their true ten back, for {{out:ivf-by-hand:work_abstracts}} comparisons each. faiss's inverted file, given the same centres and lists, returns the same ten papers for every one of them, so the sections that follow use faiss to search.

## Choose how many lists to open {#nprobe-dial}

If you don't set `nprobe`, faiss opens one list: [its header file](https://raw.githubusercontent.com/facebookresearch/faiss/v{{version:faiss-cpu}}/faiss/IndexIVF.h) gives 1 as the default. On this collection, that default finds {{out:probe-sweep:titles_found_nprobe_1}} of the 2,000 titles. Nearly half the people who type a title exactly would be told, in effect, that the paper isn't there.

More lists find more, and cost more. The way to see the exchange is a sweep: run the same queries at 1, 2, 4 and so on up to 64 lists, and record recall, the share of the true ten that come back, and work at each.

[Example: probe-sweep](../examples/probe-sweep.py)

![Two lines of recall at ten against work on a log scale, one for titles and one for abstracts. The abstracts line is higher at every setting, and both lines flatten towards the right, where each step nearly doubles the work.](../examples/figures/probe-sweep.svg "Recall at ten against work, from 1 to 64 lists opened")

Each step buys less than the one before. In {{fig:probe-sweep}}, both lines climb steeply and then flatten. Going from 8 lists to 16 takes recall on titles from {{out:probe-sweep:recall_titles_nprobe_8}} to {{out:probe-sweep:recall_titles_nprobe_16}}. Going from 32 to 64 adds far less, from {{out:probe-sweep:recall_titles_nprobe_32}} to {{out:probe-sweep:recall_titles_nprobe_64}}, and it costs about ten thousand more comparisons a query. The curve has no corner that says "stop here", so someone has to say how much recall is enough.

That is the target: the recall that a setting must reach. This book's target is 0.97 on abstracts. We chose it, and nothing in the data did.

A target brings a trap with it. If you try seven settings and keep one that passes, the queries that you tried them on helped to choose it, and it may have passed partly by luck. So we split each query set in two. The tuning half, the 1,000 queries at even positions, is used to choose a setting. The judging half, the 1,000 at odd positions, is used to report how that setting did.

The pick is `nprobe` {{out:probe-sweep:chosen_nprobe}}. On the tuning half of the abstracts, 8 lists reach {{out:probe-sweep:tuning_recall_abstracts_nprobe_8}}, which is short of the target, and 16 reach {{out:probe-sweep:tuning_recall_abstracts_nprobe_16}}. The judging half gives {{out:probe-sweep:judged_recall_abstracts}}. That is the figure to report, and it still meets the target.

People who type titles get less. On the judging half of the titles the same setting scores {{out:probe-sweep:judged_recall_titles}}, below the target, because no title was used in the choice. Over all 2,000 titles it finds {{out:probe-sweep:titles_found_nprobe_16}}. A setting tuned on one kind of query promises nothing about another. We leave the shortfall standing for now, so that later chapters compare with one fixed setting, and [chapter 10](#tune-then-judge) repairs it by setting the target on both sets.

**Working rule:** Set a target first, then take the smallest `nprobe` on your sweep that reaches it on the tuning half, and report the judging half with the work beside it. Do this for each kind of query that you serve. If the next setting down comes close to the target, try the values in between, because a sweep that doubles can step over a cheaper one.

## How many clusters to build {#the-rule-of-thumb}

`nprobe` can change with every search. The number of clusters can't, because changing it means building the index again. Our 316 is the square root of 100,000, a common first count, and it comes from the simplest version of the cost.

Suppose that all lists are the same length. With N papers in K clusters, each list holds N/K papers, so a search that opens one list makes K + N/K comparisons. Few clusters mean long lists, and many clusters mean many centres to compare. The total is smallest when the two parts are equal, which is when K is the square root of N.

But we don't open one list. A search that opens p lists makes K + pN/K comparisons, and that is smallest when K is the square root of p times N. For the 16 lists that we open, it comes to 1,265 clusters, four times as many. The formula can't settle the matter either, because it holds p still. Shorter lists hold less of the true ten, so with more clusters a search has to open more of them.

Published advice doesn't settle it. faiss's [guidelines for choosing an index](https://github.com/facebookresearch/faiss/wiki/Guidelines-to-choose-an-index), read on Dec 31, 2026, suggest 4 to 16 times the square root for the clustering step of an index under a million vectors, which is 1,265 to 5,060 here. The same page puts the least training data at 30 vectors for each cluster, and that caps this collection at about 3,300. [pgvector's README](https://github.com/pgvector/pgvector/blob/v0.8.7/README.md) suggests a thousandth of the rows up to a million, which is 100. The two start more than ten times apart, so we measure.

We build 158, 316 and 1,265 clusters, and compare them twice: first with 16 lists open in each, then with as many as each needs to reach 0.97 on the tuning half of the abstracts.

[Example: how-many-clusters](../examples/how-many-clusters.py)

| Clusters | Recall at `nprobe` 16 | Work at `nprobe` 16 | `nprobe` to reach the target | Work at the target |
| --- | --- | --- | --- | --- |
| 158 | {{out:how-many-clusters:lists_158_nprobe_16_recall_abstracts}} | {{out:how-many-clusters:lists_158_nprobe_16_work_abstracts}} | {{out:how-many-clusters:lists_158_at_target_nprobe}} | {{out:how-many-clusters:lists_158_at_target_work_abstracts}} |
| 316 | {{out:how-many-clusters:lists_316_nprobe_16_recall_abstracts}} | {{out:how-many-clusters:lists_316_nprobe_16_work_abstracts}} | {{out:how-many-clusters:lists_316_at_target_nprobe}} | {{out:how-many-clusters:lists_316_at_target_work_abstracts}} |
| 1,265 | {{out:how-many-clusters:lists_1265_nprobe_16_recall_abstracts}} | {{out:how-many-clusters:lists_1265_nprobe_16_work_abstracts}} | {{out:how-many-clusters:lists_1265_at_target_nprobe}} | {{out:how-many-clusters:lists_1265_at_target_work_abstracts}} |

At a fixed `nprobe`, the comparison misleads. The 158 clusters look best, with recall of {{out:how-many-clusters:lists_158_nprobe_16_recall_abstracts}} on abstracts, but only because 16 of their long lists hold about a tenth of the collection. Held to the same target, the order turns round. The 1,265 clusters have to open {{out:how-many-clusters:lists_1265_at_target_nprobe}} lists where the 316 open {{out:how-many-clusters:lists_316_at_target_nprobe}}, and they still do about a fifth less work.

So 316 isn't the cheapest count to search, and we keep it anyway. It takes less time to build, since every round of k-means compares every paper with every centre, and as a fixed reference it lets every later chapter's numbers be compared. If comparisons on unfiltered searches were all that you paid for, you would take the 1,265. Whether more clusters would do better still is a question that this run, with three counts and one random start, can't answer.

**Working rule:** Start at the square root of N and also build four times that many. For each, find the smallest `nprobe` that reaches your target on the tuning half, and keep the count that does less work there. Stay with the smaller count when the saving is slight and you rebuild often, because more centres mean a longer build.

## Queries near a border {#border-queries-miss}

The target allows some misses, and they don't fall evenly. Imagine two centres, and a query that lands almost halfway between them. Its nearest papers lie all around it, some on one side of the border and some on the other, so they are filed in two lists. A search that opens only the nearer list loses every one on the far side, however close it is. A query deep inside a cluster has no such trouble, since its neighbours are filed where it is.

You can tell the two kinds apart before searching. Take the score of the query's best centre minus the score of its second best, and call that the gap. A small gap means that the query is near a border. Sorted by gap, the abstract queries show what a border costs when one list is open, which is where it does the most harm. After them comes one title, searched at our usual 16 lists.

[Example: border-queries](../examples/border-queries.py)

The nearer a query is to a border, the more of its true ten the search loses. With one list open, the tenth of the abstracts nearest a border get back {{out:border-queries:gap_closest_tenth_recall_abstracts}} of theirs. The tenth furthest from one get {{out:border-queries:gap_furthest_tenth_recall_abstracts}}, and the groups in between fall in order.

Opening 16 lists makes borders matter less, and doesn't remove them. Someone types the title of {{out:border-queries:first_unopened}}. Exact search puts that paper first. The clusters never compare it, because it is filed in the 17th nearest list and the search stops at 16. One more list would have found it, for {{out:border-queries:comparisons_for_one_more_list}} more comparisons.

You might conclude that 17 is the better setting. But {{out:border-queries:titles_like_it}} of the 2,000 titles are lost this way, first in exact search and filed outside the 16 lists, and only {{out:border-queries:in_the_17th_list}} of them are in the 17th. Count the lists from the nearest, and half of these papers are in list {{out:border-queries:middle_place}} or further, and one is in list {{out:border-queries:furthest_place}}. Wherever a search stops, some papers are filed one list past it and others far beyond. [Chapter 4](#neighbour-graph) builds an index that has no lists, and so no borders of this kind.

## What goes wrong with clusters in service {#clusters-in-service}

A cluster index depends on how evenly its lists filled and on a setting that is kept outside it. These figures are for this collection, and the same three things are worth recording for yours.

1. **Some searches cost twice as much as others.** The largest list holds {{out:clusters-by-hand:list_largest}} papers and the median one {{out:clusters-by-hand:list_median}}, so a query's work depends on where it lands. At 16 lists the cheapest abstract takes {{out:ivf-by-hand:work_cheapest_abstract}} comparisons and the costliest {{out:ivf-by-hand:work_costliest_abstract}}. Record the largest list at each build, and the highest work beside the average.
2. **A rebuild drops the setting.** If the code that builds an index again leaves out `nprobe`, the search goes back to one list and raises no error. Work shows it at once: an average of {{out:probe-sweep:work_titles_nprobe_1}} comparisons a title in place of {{out:probe-sweep:work_titles_nprobe_16}}. Record `nprobe` and the average work with every index.
3. **A setting that barely passes may not pass again.** All three counts in [the comparison of clusters](#the-rule-of-thumb) reached 0.97 on the tuning half, at the smallest `nprobe` that could. On the judging half all three fell a little short, and the 1,265 clusters scored {{out:how-many-clusters:lists_1265_at_target_judged_recall_abstracts}}. The gap is small, about what two sets of 1,000 queries can differ by. Record both halves, say which is which, and pick a setting with some room above the target.

If comparing every paper fits your time budget, exact search is still the better choice, since it has no lists to tune and loses nothing. At 16 lists the clusters do about eighteen times less work than exact search. That factor is what you are buying, and the {{out:border-queries:titles_like_it}} titles in the section on borders are part of the price.

**The decisions this chapter made:**

- The clusters, from here on, are 316 lists searched at `nprobe` 16.
- Work counts every comparison, the centres included, so that indexes of different kinds can be set side by side.
- A choice is made on the tuning half and reported on the judging half, and each recall is given with the query set it was measured on.
- Titles stay below the target until [chapter 10](#tune-then-judge), because abstracts alone were used to tune the setting.
