---
chapter_id: measure-misses
---

# Measure what a search misses

By the end of this chapter you can say how much of a result list an index misses, on two kinds of query, and how far to trust the figure.

The title that opened [chapter 1](#find-a-title) lost more than its own paper. Exact search has ten papers for that title, and the default graph, which is faiss's [graph index](#neighbour-graph) at its default settings apart from the metric, returned {{out:recall-by-hand:first_title_true_ten_returned}} of them. Chapter 1 counted this title as one loss, and nothing for the other papers that went missing with it. It also counted a title as found once its own paper came back, whatever filled the other nine places. For {{out:recall-by-hand:own_paper_found_but_below_nine_in_ten}} of the titles that it called found, the graph returned fewer than nine of the ten papers that exact search did.

Then there's the researcher who pastes in the abstract of a paper that isn't in the collection, to see what has been written near it. No paper of its own is there to find, so chapter 1's count can't score that search at all.

This chapter measures all ten places, first for titles and then for abstracts. After that it turns on the measurement itself, and asks whether the index and the reference rank by the same rule, whether the reference gives the same answer every time, and how many queries a figure needs.

## The true ten, and the rule for ties {#ground-truth}

[Exact search](#ask-in-words) gives you the list to compare with, but it leaves one case open: two papers can have the same score. Suppose that four papers score 9, 7, 7 and 5, that they sit in rows 40, 3, 12 and 8 of the table, and that you keep the best two. Row 40 takes the first place, and nothing in the scores says which 7 takes the second. One library may keep row 3 and another row 12, and then two searches that are both right return different lists.

So the book fixes the choice: on a tie, the paper in the lower row comes first, and here that's row 3. Ground truth is the set of right answers that a system's output is scored against. For a vector index, it is the list of true nearest neighbours of each query, found by exact search. In this book that list is ten papers long, with ties broken by row, and we also call it the true ten.

You can see how often the rule matters by running exact search twice. NumPy follows the rule. faiss's flat index, which also compares every paper, breaks ties in an order of its own.

[Example: exact-ground-truth](../examples/exact-ground-truth.py)

Ties are rare, and they can still change a list. The two searches agree on every score, and only {{out:exact-ground-truth:queries_with_tie_in_top_eleven}} of the 2,000 titles have a tie among their first eleven papers. For one of those, the tie falls between places ten and eleven. Rows {{out:exact-ground-truth:set_differs_numpy_row}} and {{out:exact-ground-truth:set_differs_faiss_row}} have the same score, NumPy keeps the lower, and faiss keeps the higher. Neither list is wrong. If you charged faiss with a miss there, you'd be measuring the tie rule and not the search, so the [next section](#recall-at-ten) counts hits by score.

## Recall at ten: how much of the list came back {#recall-at-ten}

Count one title by hand before you read any average. This is chapter 1's opening title again, with its [true ten](#ground-truth) beside the ten that the default graph returned. A star marks each paper that is in both lists.

[Example: recall-by-hand](../examples/recall-by-hand.py)

Count the stars on the left, and you get {{out:recall-by-hand:first_title_true_ten_returned}}. The title's own paper heads that column without one. The last four papers on the right have no star either, and each scores lower than every paper that the graph missed. The graph filled the page all the same, with papers from farther away.

That count, out of ten, is the measure. **Recall at k**, for a vector index, is the share of a query's k true nearest neighbours that a search returned among its first k results. It shows what an index lost against exact search. At a tie for tenth place, any of the tied papers counts: the code gives a hit to each returned paper that scores at least as high as the true tenth.

Some titles do far worse. Take `{{out:recall-by-hand:first_title_with_none}}`. Exact search ranks that paper first for its own title. The graph returns none of the true ten, and its first answer is `{{out:recall-by-hand:graph_first_for_it}}`. Someone who asked about training models on mazes gets a paper about readings from wearable sensors. In all, {{out:recall-by-hand:queries_with_none_titles}} of the 2,000 titles come back with nothing from their true ten.

The average gives no hint of them. Over all 2,000 titles, the default graph's recall is {{out:recall-by-hand:recall_titles}}, which sounds as if every page had about nine of its ten papers. In fact most pages have all ten or nine, and {{out:recall-by-hand:queries_below_nine_in_ten_titles}} have fewer.

Recall is not relevance. The Primer's [recall@k](https://rollingedition.com/primer-on-search-relevance/s/count-relevant-in-top-k) counts products that judges marked relevant. Ours counts the papers that score nearest the query, whether or not they'd help the person who asked. An index with a recall of 1.000 has lost nothing that exact search would have shown, and that is all it says.

## Two query sets: titles and abstracts {#two-query-sets}

Every query so far has been a title, and [recall on titles](#recall-at-ten) says nothing about the researcher who pastes in an abstract. So the book keeps two query sets. The title queries are chapter 1's 2,000 titles, each with its own paper in the collection. The abstract queries are 2,000 later papers, each embedded from its title and abstract as the collection's papers are. None of them is in the collection, so they have no paper of their own to find, and recall is the measure that both sets share.

What does the default graph score on each?

[Example: titles-against-abstracts](../examples/titles-against-abstracts.py)

It misses more on titles. Recall is {{out:titles-against-abstracts:recall_titles}} on titles and {{out:titles-against-abstracts:recall_abstracts}} on abstracts, so a team that tested with abstracts alone would promise more than a researcher typing a title gets. We haven't measured the cause, so we report the difference and don't explain it.

The gap is widest among the worst queries. {{out:titles-against-abstracts:queries_below_nine_in_ten_titles}} titles get fewer than nine of their true ten, against {{out:titles-against-abstracts:queries_below_nine_in_ten_abstracts}} abstracts, and {{out:titles-against-abstracts:queries_with_none_titles}} titles get none, against {{out:titles-against-abstracts:queries_with_none_abstracts}}. {{fig:titles-against-abstracts}} sorts each set from its worst query to its best. Both lines start at zero and end flat at 1.0, and the titles' line takes longer to climb.

![Two lines of recall at ten, one for titles and one for abstracts, each sorted from its worst query: both climb from 0 to 1, and the titles line climbs later](../examples/figures/titles-against-abstracts.svg "Recall at ten for 2,000 title queries and 2,000 abstract queries, sorted from the worst")

A recall without its query set is half a figure, so this book names the set each time. [Chapter 3](#nprobe-dial) shows what happens to a setting that was chosen on one set and used on the other.

## Same measure: does the index score what the truth scores? {#same-measure}

[Chapter 1](#find-a-title) had to tell the default graph to use the inner product, because faiss's constructor measures squared distance unless told otherwise. Suppose that someone had left that out. Would the figures have shown it?

Squared distance takes the difference between two vectors at each position, squares it and adds up the results. When all the papers have the same length, it ranks them as the dot product does. When they don't, it counts a paper's extra length against it. Take the query (10, 0) and two papers, (8, 7) and (7, 6). Their dot products with the query are 80 and 70, so the first is nearer. Their squared distances are 4 + 49 = 53 and 9 + 36 = 45, so the second is nearer. The first paper is the longer one, and squared distance charged it for that.

The collection's vectors are far closer in length than those two. To the nearest whole number, the shortest is {{out:wrong-metric-by-default:shortest_vector_length}} long and the longest {{out:wrong-metric-by-default:longest_vector_length}}, a difference that comes from [rounding their numbers](#the-collection). To see whether so little can matter, run exact search by squared distance and score its lists against the truth. It skips no paper, so whatever it misses is the measure's doing.

[Example: wrong-metric-by-default](../examples/wrong-metric-by-default.py)

It's enough to change the ten for {{out:wrong-metric-by-default:queries_that_differ_titles}} of the 2,000 title queries, and for {{out:wrong-metric-by-default:queries_that_differ_abstracts}} of the abstract queries. For {{out:wrong-metric-by-default:top_paper_differs_abstracts}} of the abstracts, even the first paper is a different one.

The usual figures don't give it away. Recall is {{out:wrong-metric-by-default:recall_titles}} on titles and {{out:wrong-metric-by-default:recall_abstracts}} on abstracts, which most reviewers would pass, and the count of titles found is {{out:wrong-metric-by-default:titles_found_l2}}, the same as with the dot product. Put an index on top of this mistake, and you'd blame the index for misses that none of its settings can repair. Some engines have no dot product to offer, and [chapter 9](#one-file-search-too) uses one.

**Working rule:** Before you read an index's recall, run exact search with the index's own measure and score it against the truth. If it comes to less than 1.000, the two measures differ, so change the index's. Where the engine gives you no choice, print that figure beside the index's recall, so nobody tunes the index to win back what the measure lost.

## Whole numbers: the same scores in any order {#whole-numbers}

A reference also has to give the same answer every time, and with ordinary decimal vectors that isn't certain. A computer keeps a fixed number of significant digits, so an addition can round, and what it rounds away depends on what was added before. Suppose that it kept two significant digits. Start at 1.0 and add 0.04 twice, and each addition rounds back to 1.0. Add the two small numbers first, and 0.08 plus 1.0 rounds to 1.1. A dot product here adds 384 products, and a library may add them in whatever order suits the processor.

[Chapter 1](#the-collection) rounded the vectors to whole numbers to rule this out. Each product is then a whole number, and no running total goes above the two lengths multiplied together, about 4 million. A 32-bit float holds every whole number up to about 16.7 million. Nothing is ever rounded, so every order gives the same score.

The example tests that claim directly. It scores one title against all 100,000 papers twice, adding the 384 products from first to last and then from last to first. It does so with the whole numbers, and again with the same vectors divided by 2,000, which makes them decimals. It also runs faiss's flat index on one, two and four threads.

[Example: same-answer-any-thread-count](../examples/same-answer-any-thread-count.py)

Reversing the order changes {{out:same-answer-any-thread-count:scores_changed_whole_numbers}} of the whole-number scores and {{out:same-answer-any-thread-count:scores_changed_decimals}} of the 100,000 decimal ones. Each change is tiny, {{out:same-answer-any-thread-count:largest_change_decimals}} at most, and few lists would show it. But this is the title whose tenth and eleventh papers [tie](#ground-truth), and in decimals they no longer do, in either order. Rounding has settled which paper is tenth, before the tie rule can apply.

The threads make no difference either: the ten papers for every title come back the same, in the same order, at all three counts. That check couldn't have made the case alone, because more threads needn't change the order of the additions. Whether a graph comes out the same on several threads is another question, and [chapter 4](#build-with-threads) takes it up.

Other people's exact searches do go wrong in this way. A 2026 preprint, [arXiv 2611.22474](https://arxiv.org/abs/2611.22474), ran 20 library and database configurations on queries built to provoke rounding and overflow, and each configuration returned a wrong top ten for at least one query that applied to it. It gives no rate for ordinary data. Neither error can reach the truth in this book, because its sums are exact. If your vectors are decimals, we recommend computing the truth in 64-bit floats, which round far less.

## How many queries are enough? {#how-many-queries-are-enough}

The default graph's [recall on titles](#recall-at-ten) is {{out:recall-by-hand:recall_titles}}, but only 2,000 titles were asked, and the collection has 100,000. Another 2,000 would have held a few more of the bad ones, or a few fewer, and given a slightly different figure. So beside the figure you want to know how far off it could be from the luck of the draw.

You could find out by drawing another 2,000 titles, and another, and watching the recall move. Usually you have only the queries you have. The bootstrap lets those stand in for the rest. Ours were drawn from the collection at random, so good and bad titles should turn up among them about as often as they do in the whole collection.

Write each title's recall on a card, and put the 2,000 cards in a hat. Draw one, note it, put it back, and go on until you've noted 2,000. Because each card goes back, some come up twice and some never, so the mean of the draw lands a little away from {{out:recall-by-hand:recall_titles}}, as another sample's would. Do all of that 10,000 times, sort the 10,000 means, and cut off the lowest 2.5 per cent and the highest 2.5 per cent. The range that's left is the bootstrap interval. A bootstrap interval is a range for a figure measured on a sample, found by redrawing the sample many times, with repeats, working out the figure again each time and keeping the middle of those results, usually 95 per cent. It estimates how far another sample could have moved the figure. *Evaluating LLM Applications* covers [the bootstrap](https://rollingedition.com/evaluating-llm-applications/s/bootstrap-over-items) in full.

To see what the number of queries buys, suppose that we had stopped after 50 titles, or after 200:

[Example: how-many-queries](../examples/how-many-queries.py)

Fifty titles leave the answer wide open. Their interval runs from {{out:how-many-queries:interval_50_queries}}, so the graph might be losing one paper in seven, or fewer than one in twenty. With all 2,000, it runs from {{out:how-many-queries:interval_2000_queries}}.

Narrowing it gets expensive. As a rule, you need four times as many queries to halve the width. Going from 200 titles to 2,000 takes ten times as many, and the width falls to about a third, from {{out:how-many-queries:width_200_queries}} to {{out:how-many-queries:width_2000_queries}}. With as few as 50, treat the interval itself as rough, because one or two very bad titles more or fewer would change its width.

An interval covers the luck of which titles were drawn, and nothing else. It doesn't tell you about abstracts, about another build of the graph or about next year's collection.

**Working rule:** Put the interval beside any recall that a decision rests on. If you need recall to clear a bar, ask enough queries that the whole interval is above it. To compare two indexes, don't check whether their intervals overlap. Ask both the same queries, take the difference for each query, and put the interval on that, as [chapter 10](#gate-a-change) does.

## When recall misleads {#when-recall-misleads}

A recall can be right and still mislead whoever reads it. On this collection it did so in four ways, and a fifth waits for the day the collection changes. Each has something to record beside the figure:

- **The average hides the worst pages.** A recall of {{out:recall-by-hand:recall_titles}} on titles includes {{out:recall-by-hand:queries_with_none_titles}} titles that got [nothing from their true ten](#recall-at-ten). Record how many queries got none.
- **One query set speaks for everyone.** The default graph scores {{out:titles-against-abstracts:recall_abstracts}} on abstracts. Keep [a set for each way](#two-query-sets) that people search, and record its name with its figure.
- **Index and truth measure different things.** Exact search by squared distance reached only {{out:wrong-metric-by-default:recall_titles}} on titles. Record [the measure](#same-measure) that each one uses.
- **Too few queries carry three decimals.** Fifty titles gave {{out:how-many-queries:recall_50_queries}}, with an interval {{out:how-many-queries:width_50_queries}} wide. Record [the count and the interval](#how-many-queries-are-enough).
- **The truth is out of date.** Ground truth belongs to the papers it was computed over. Add a month of papers without computing it again, and a paper that arrived since isn't in anyone's true ten, so an index that never returns it is charged with nothing. Record which papers the truth covers, and compute it again when they change.

The chapter settled four things that the rest of the book relies on:

- The truth is exact search by dot product, with ties broken by row.
- A returned paper is a hit when it scores at least as high as the true tenth.
- Each recall names its query set, and titles come first.
- An interval comes from 10,000 draws over the queries that were asked.

An average tells you how the index does on the whole. The researcher at the desk gets one page, so keep the count of the worst pages beside it.
