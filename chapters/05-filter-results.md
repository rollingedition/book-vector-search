---
chapter_id: filter-results
---

# Filter without losing results

By the end of this chapter you can predict how much a filter will empty a page, measure recall under a filter, and choose, for each filter, between scanning the papers that pass and searching the graph widely enough to find them.

A researcher types a title into the finder and asks for papers from one day only: {{out:filter-after:opening_title}}. The page comes back empty. Yet the collection holds {{out:filter-after:one_day_papers}} papers from that day, and one of them is {{out:filter-after:opening_missed}}. Exact search ranks it {{out:filter-after:opening_missed_rank}}th for this title, two places below the ten that the finder took before it looked at the date.

Under that filter, {{out:filter-after:one_day_share_with_none}} of the title queries come back with nothing. The papers are there, and the search stops before it reaches them.

There are two repairs: scan the papers that pass, or filter inside the graph's walk with a search wide enough to find them. The second has a trap in it. A width tuned on the size of a filter alone can lose two-thirds of the right papers. Every recall here is for title queries.

## Cut the ten, and count what is left {#after-the-search}

**Post-filtering** is running a search first and then removing the results that fail a condition. It works with any index, but a strict condition can leave few results or none. The finder of [chapter 1](#the-filter-comes-last) filters this way, so its page depends on how many of the ten nearest papers happen to pass.

You can work out what to expect. The one day holds 1,774 of the 100,000 papers, or 1.8%. If the day of a paper has nothing to do with the question, each of the ten has a 1.8% chance of being from that day. Ten such chances leave 0.18 papers on the page on average. The chance that all ten miss is 0.982 multiplied by itself ten times, or about 84%.

[Example: filter-after](../examples/filter-after.py)

The count agrees: {{out:filter-after:one_day_left_of_ten}} papers left on average, and {{out:filter-after:one_day_share_with_none}} of pages empty. The same count for four filters is set out below, with two more columns for what a longer list would have done: the last two cut the true 100 and the true 1,000 nearest papers instead of the ten.

| Filter and its papers | Left of ten | Empty pages | Empty after 100 | Empty after 1,000 |
| --- | --- | --- | --- | --- |
| econ, {{out:filter-after:econ_papers}} papers | {{out:filter-after:econ_left_of_ten}} | {{out:filter-after:econ_share_with_none}} | {{out:filter-after:econ_share_with_none_of_100}} | {{out:filter-after:econ_share_with_none_of_1000}} |
| one day, {{out:filter-after:one_day_papers}} papers | {{out:filter-after:one_day_left_of_ten}} | {{out:filter-after:one_day_share_with_none}} | {{out:filter-after:one_day_share_with_none_of_100}} | {{out:filter-after:one_day_share_with_none_of_1000}} |
| one week, {{out:filter-after:one_week_papers}} papers | {{out:filter-after:one_week_left_of_ten}} | {{out:filter-after:one_week_share_with_none}} | {{out:filter-after:one_week_share_with_none_of_100}} | {{out:filter-after:one_week_share_with_none_of_1000}} |
| CC BY 4.0, {{out:filter-after:cc_by_papers}} papers | {{out:filter-after:cc_by_left_of_ten}} | {{out:filter-after:cc_by_share_with_none}} | {{out:filter-after:cc_by_share_with_none_of_100}} | {{out:filter-after:cc_by_share_with_none_of_1000}} |

Asking for more is the usual workaround, and for the one day it nearly works. With 1,000 papers to cut from, no page is empty, and only {{out:filter-after:one_day_share_under_ten_of_1000}} hold fewer than ten.

The same 1,000 leave {{out:filter-after:econ_share_with_none_of_1000}} of the econ pages empty. By the arithmetic above, 1,000 papers should hold about seven from economics. They hold none for most titles, because economics papers lie close to one another and most titles are about something else. How long the list must be depends on where the passing papers lie as well as on how many there are, and no single length suits every filter. The filter has to act before the ten are taken.

## Scan the papers that pass {#scan-the-survivors}

If the [ten were taken too early](#after-the-search), take them later: set aside the papers that don't pass, compare the question with every one that does, and keep the best ten.

That puts two ideas together. **Pre-filtering** is applying a condition before a search ranks anything, so that only the items that meet it can take a place in the results. An **exact scan** is [exact search](#ask-in-words) over a chosen set of candidates, with no index to skip any. Its results are the true nearest, and it costs one comparison for each candidate. Here the candidates are the papers that pass.

The scan also settles what a right answer is. **Recall under a filter** is the share of a query's k nearest items, chosen only from those that pass the filter, that a search returned among its first k results. When fewer than k items pass, it is the share of all that pass. Here ten are asked for, as in [chapter 2](#recall-at-ten). Suppose that only three papers pass and a search returns two of them. Dividing by ten would give 0.2 to a search that could never have scored above 0.3, so its recall is two out of three.

A scan's [work](#inverted-file), the number of vectors that it compares with the question, is the number of papers that pass.

[Example: scan-what-is-left](../examples/scan-what-is-left.py)

Each scan is checked against faiss's flat index limited to the same papers, and the scores agree for every title. An econ search takes {{out:scan-what-is-left:work_econ}} comparisons, fewer than the {{out:filter-inside:graph_work_unfiltered}} that the graph of [chapter 4](#search-width) makes with no filter at all. A one-day search takes {{out:scan-what-is-left:work_one_day}}, and a one-week search takes {{out:scan-what-is-left:work_one_week}}.

So the rarer the filter, the better the scan. For the two filters that emptied most pages in the last section, the exact answer takes less than twice the comparisons of a walk. Comparisons aren't time, though, and here the difference favours the scan: it can read its vectors in order, while [a walk fetches each one from wherever it lies](#graph-against-clusters).

The scan becomes expensive as the filter widens. One week costs ten times a walk, and CC BY 4.0 would cost more than forty. For filters like those, you'd want the index to do the filtering.

## Filter inside the walk {#inside-the-index}

A graph can't leave out the papers that a filter rejects. Its [walk](#neighbour-graph) reaches a paper only through the links of another, and a rejected paper may hold the only link to one that passes. So the filter has to work during the walk.

**In-search filtering** is checking a condition while an index is being searched, so that only items that meet it can enter the results, though the search may pass through others on its way. faiss does this in [its graph search](https://raw.githubusercontent.com/facebookresearch/faiss/v1.16.1/faiss/impl/HNSW.cpp) by keeping two lists. The first is the walk's own, as wide as the search width. It takes papers whether they pass or not, it gives the next paper to open, and it alone ends the walk. The second is the answer: each paper that the walk scores goes onto it if the paper passes and is among the best ten so far.

[Chapter 4](#neighbour-graph) walked five papers by hand, and the same five show what follows. Paper A scores 1 and links to B and C. B scores 5 and links to A and D. C scores 4 and links to A and E. D scores 2, and E, the nearest, scores 7. Say that only D and E pass the filter, and that you want one paper.

At width 1, the walk starts at A, scores B and C, and moves to B. From B it scores D. D is too low for the walk's list, but it passes, so it goes onto the answer. Nothing beats B, so the walk stops and the answer is D. The page is full, and it holds the wrong paper. If only E had passed, the page would be empty.

At width 2, the walk keeps C as well, opens it, and scores E. E passes, scores higher than D, and replaces it, so the page holds the right paper. If only E had passed, width 2 would still have found it, where width 1 left the page empty. The filter was the same both times. What changed is how far the walk went.

So in faiss, a filter can neither lengthen a walk nor turn it toward the papers that pass. The walk scores the same papers as it would with no filter, and the answer is whatever happens to pass among them. A walk of {{out:filter-inside:graph_work_unfiltered}} comparisons should meet about 17 papers from the one day, if they were scattered evenly, and about seven from economics. Seven can't fill a page of ten.

[Example: filter-inside](../examples/filter-inside.py)

A **short list** is a search result that holds fewer items than were asked for, although the collection has more that qualify. Out of 2,000 titles, econ leaves {{out:filter-inside:graph_econ_short}} short lists, and the one day leaves {{out:filter-inside:graph_one_day_short}}. The example also asserts that no filter changes the graph's work.

| Filter | Graph, width 64: recall | Short lists | Graph, width 512: recall | Clusters, 16 lists: recall |
| --- | --- | --- | --- | --- |
| econ | {{out:filter-inside:graph_econ_recall_titles}} | {{out:filter-inside:graph_econ_short}} | {{out:filter-inside:graph_512_econ_recall_titles}} | {{out:filter-inside:clusters_econ_recall_titles}} |
| one day | {{out:filter-inside:graph_one_day_recall_titles}} | {{out:filter-inside:graph_one_day_short}} | {{out:filter-inside:graph_512_one_day_recall_titles}} | {{out:filter-inside:clusters_one_day_recall_titles}} |
| one week | {{out:filter-inside:graph_one_week_recall_titles}} | {{out:filter-inside:graph_one_week_short}} | {{out:filter-inside:graph_512_one_week_recall_titles}} | {{out:filter-inside:clusters_one_week_recall_titles}} |
| CC BY 4.0 | {{out:filter-inside:graph_cc_by_recall_titles}} | {{out:filter-inside:graph_cc_by_short}} | {{out:filter-inside:graph_512_cc_by_recall_titles}} | {{out:filter-inside:clusters_cc_by_recall_titles}} |

Widening the walk helps, as it did by hand. At width 512 the graph makes {{out:filter-inside:graph_512_work}} comparisons, and its one-day recall rises to {{out:filter-inside:graph_512_one_day_recall_titles}}.

The [clusters](#inverted-file) are filtered in the same way, inside the lists that a search opens. At their usual 16 lists they do better than the graph at width 64 on the three rarer filters, but only by comparing {{out:filter-inside:clusters_work_titles}} vectors. The graph at width 512 compares fewer than that and is ahead under all four. The rest of the chapter therefore uses the graph.

Your code can detect a short list. faiss puts row -1 in each empty slot, so count them, and scan instead when there are any. For econ that lifts recall to {{out:filter-inside:graph_econ_recall_short_lists_scanned}}. For the one day it lifts recall only to {{out:filter-inside:graph_one_day_recall_short_lists_scanned}}, because most of the damage there is on full pages: {{out:filter-inside:graph_one_day_full_with_a_miss}} full lists lack at least one of the true ten, as D's page did. When ten or more papers pass, a short list proves that something is missing. A full one proves nothing, and only measured recall will tell you.

## Unrelated questions walk away from the papers that pass {#related-questions}

The [last section](#inside-the-index) estimated what a walk would meet by supposing that the passing papers are scattered evenly. For the one day they nearly are: the [arithmetic](#after-the-search) that assumed it matched the count. For a subject they aren't, and then the question matters as much as the filter.

Take the hep-th filter, which passes the {{out:related-or-random:hep_th_papers}} papers in high-energy theory.

[Example: related-or-random](../examples/related-or-random.py)

Two kinds of question are put to it. Related ones are titles whose own paper is in hep-th. The others are computer-science titles, as from a researcher who left the filter on from an earlier search. Beside the real filter runs a random one that passes as many papers, and the same is done for econ. Each row also counts how many of the 1,000 papers nearest the title pass, since a walk at width 64 compares about that many.

| Filter and titles (questions) | Passing, of the nearest 1,000 | Recall | Random filter: passing | Random filter: recall |
| --- | --- | --- | --- | --- |
| econ, related ({{out:related-or-random:econ_related_real_questions}}) | {{out:related-or-random:econ_related_real_passing_of_nearest_1000}} | {{out:related-or-random:econ_related_real_recall_titles}} | {{out:related-or-random:econ_related_random_passing_of_nearest_1000}} | {{out:related-or-random:econ_related_random_recall_titles}} |
| econ, computer science ({{out:related-or-random:econ_cs_real_questions}}) | {{out:related-or-random:econ_cs_real_passing_of_nearest_1000}} | {{out:related-or-random:econ_cs_real_recall_titles}} | {{out:related-or-random:econ_cs_random_passing_of_nearest_1000}} | {{out:related-or-random:econ_cs_random_recall_titles}} |
| hep-th, related ({{out:related-or-random:hep_th_related_real_questions}}) | {{out:related-or-random:hep_th_related_real_passing_of_nearest_1000}} | {{out:related-or-random:hep_th_related_real_recall_titles}} | {{out:related-or-random:hep_th_related_random_passing_of_nearest_1000}} | {{out:related-or-random:hep_th_related_random_recall_titles}} |
| hep-th, computer science ({{out:related-or-random:hep_th_cs_real_questions}}) | {{out:related-or-random:hep_th_cs_real_passing_of_nearest_1000}} | {{out:related-or-random:hep_th_cs_real_recall_titles}} | {{out:related-or-random:hep_th_cs_random_passing_of_nearest_1000}} | {{out:related-or-random:hep_th_cs_random_recall_titles}} |

A computer-science title has about 15 papers from the random filter among its nearest 1,000, and almost none from high-energy theory: {{out:related-or-random:hep_th_cs_real_passing_of_nearest_1000}} on average. The papers that pass are in another part of the graph, and the walk is heading for the question. Its recall is {{out:related-or-random:hep_th_cs_real_recall_titles}}, and {{out:related-or-random:hep_th_cs_real_short}} of its 900 lists are short.

A related title starts where the passing papers are, so the filter hardly gets in its way. Sixteen and 27 related titles are too few to fix a rate, but in both groups their recall is well above the random filter's.

{{fig:recall-by-share-let-through}} draws both kinds against selectivity. **Selectivity** is the share of a collection that a filter passes, so a low selectivity means a filter that few items pass. Along the dashed line, random filters behave as you'd hope: the more they pass, the higher the recall. The real filters don't keep to the line. Related titles sit above it and computer-science titles below it, and hep-th, which passes twice as many papers as econ, has the lower recall of the two for computer science.

![Under real subject filters, related titles have higher recall than a random filter of the same size gives, and computer-science titles have lower](../examples/figures/recall-by-share-let-through.svg "Recall at ten against the share of papers that a filter lets through: random filters as a dashed line, subject filters as labelled dots.")

A filter's selectivity is therefore half of what you need. The other half is whether the questions come from inside the filter or from outside it. A test set drawn only from economists would pass the econ filter and tell you nothing about anyone else who uses it.

## Choose a scan or a width for each filter {#a-routing-rule}

You now have two ways to run a filter. A scan is exact and costs the papers that pass. The graph costs what its width costs, and its recall has to be measured. For each filter that the finder offers, which should it use?

Size suggests an answer. Take a random filter that passes as many papers as yours, find the narrowest width at which the graph reaches the recall you want, and use the cheaper of that width and a scan. Tuning such a rule takes no questions about your filter, only its size. Tune it here on the [tuning half](#nprobe-dial) of the titles, with recall 0.9 as the bar. That bar is this chapter's own, low enough for either method to win. Then run each choice on the judging half.

[Example: route-by-size](../examples/route-by-size.py)

| Filter and its papers | Choice by size | Recall, random filter | Recall, questions inside | Recall, questions outside |
| --- | --- | --- | --- | --- |
| math, {{out:route-by-size:math_papers}} papers | {{out:route-by-size:math_by_size_choice}} | {{out:route-by-size:math_random_recall}} | {{out:route-by-size:math_by_size_recall_inside}} | {{out:route-by-size:math_by_size_recall_outside}} |
| computer science, {{out:route-by-size:cs_papers}} papers | {{out:route-by-size:cs_by_size_choice}} | {{out:route-by-size:cs_random_recall}} | {{out:route-by-size:cs_by_size_recall_inside}} | {{out:route-by-size:cs_by_size_recall_outside}} |
| quantum physics, {{out:route-by-size:quant_ph_papers}} papers | {{out:route-by-size:quant_ph_by_size_choice}} | {{out:route-by-size:quant_ph_random_recall}} | {{out:route-by-size:quant_ph_by_size_recall_inside}} | {{out:route-by-size:quant_ph_by_size_recall_outside}} |
| one week, {{out:route-by-size:one_week_papers}} papers | {{out:route-by-size:one_week_by_size_choice}} | {{out:route-by-size:one_week_random_recall}} | {{out:route-by-size:one_week_by_size_recall_inside}} | {{out:route-by-size:one_week_by_size_recall_outside}} |

On random filters the rule keeps its word, and for one week it does too. For the three subjects it fails. A question is inside a filter when its own paper passes, and those questions clear the bar. From outside, a math search returns about a third of the papers that it should: {{out:route-by-size:math_by_size_recall_outside}}. Being large doesn't save a filter. Computer science passes nearly half the collection, and its outside questions get {{out:route-by-size:cs_by_size_recall_outside}}.

The rule was tuned on filters whose papers are everywhere, and a subject's papers aren't. So tune on the filter itself, and make both kinds of question reach the bar separately. Averaging them would let the inside questions hide the others.

Follow that for quantum physics. The width starts at 32 and doubles. The inside questions reach 0.9 early, but the outside ones are still below it when the graph's work passes {{out:route-by-size:quant_ph_papers}} comparisons. A scan costs exactly that and misses nothing, so the search for a width stops there, and the filter is scanned. For math the scan would cost {{out:route-by-size:math_papers}}, which leaves the graph room to go on widening until both kinds reach the bar.

| Filter | Choice by both kinds | Recall, questions inside | Recall, questions outside | Work per query; of a scan |
| --- | --- | --- | --- | --- |
| math | {{out:route-by-size:math_by_kind_choice}} | {{out:route-by-size:math_by_kind_recall_inside}} | {{out:route-by-size:math_by_kind_recall_outside}} | {{out:route-by-size:math_by_kind_work}}; {{out:route-by-size:math_papers}} |
| computer science | {{out:route-by-size:cs_by_kind_choice}} | {{out:route-by-size:cs_by_kind_recall_inside}} | {{out:route-by-size:cs_by_kind_recall_outside}} | {{out:route-by-size:cs_by_kind_work}}; {{out:route-by-size:cs_papers}} |
| quantum physics | {{out:route-by-size:quant_ph_by_kind_choice}} | {{out:route-by-size:quant_ph_by_kind_recall_inside}} | {{out:route-by-size:quant_ph_by_kind_recall_outside}} | {{out:route-by-size:quant_ph_by_kind_work}}; {{out:route-by-size:quant_ph_papers}} |
| one week | {{out:route-by-size:one_week_by_kind_choice}} | {{out:route-by-size:one_week_by_kind_recall_inside}} | {{out:route-by-size:one_week_by_kind_recall_outside}} | {{out:route-by-size:one_week_by_kind_work}}; {{out:route-by-size:one_week_papers}} |

On titles that played no part in the tuning, every filter reaches 0.9 for both kinds of question. One week keeps the width that its size gave it, so the second rule costs nothing where the first was right.

Two of those results are close. For outside questions, the 95% [bootstrap interval](#how-many-queries-are-enough) runs from {{out:route-by-size:math_by_kind_interval_outside}} for math and from {{out:route-by-size:cs_by_kind_interval_outside}} for computer science, and both start below the bar. If 0.9 is a promise to someone, ask for the lower end of the interval to reach it. That may take the next width up, so compare its work with the scan's again.

The price is high as well. A math search makes about 13 times the comparisons that it made at width 64, and the inside questions, which were already served, pay it too. It is still cheaper than a scan, and it is what the filter costs when anyone may ask anything.

Some engines attack that cost in the graph itself. [Qdrant](https://qdrant.tech/documentation/manage-data/indexing/) scans below a size threshold and can add links for the fields that you filter on. [Weaviate](https://docs.weaviate.io/weaviate/concepts/filtering) changes the walk, and recommends its method when a filter has "low correlation with the query vector", which is the outside question under another name. Neither is measured in this chapter. The test above applies to them unchanged: two kinds of question, one bar for each.

**Working rule:** For each filter that you offer, find the narrowest width at which questions from inside it and from outside it both reach your bar, and use the graph at that width if it makes fewer comparisons than a scan. Otherwise scan. When you have no such questions for a filter, scan it, however large it is, until you do. The size of a filter is enough only when it has nothing to do with the subject, as with a date.

## Keep permission out of the filter {#what-a-filter-is-not}

It's tempting to use the same mechanism for a different job, and hide the papers that a reader isn't allowed to see. Look at what the filter was in every example. It was an argument to one search, passed by the code that called it. Leave the argument out and the same index returns the other papers, with no error. And [inside the walk](#inside-the-index) the rejected papers were still read and scored. A filter shapes an answer, and nothing about it checks who asked.

A permission has to hold when the caller forgets it. So put the check in the layer where readers sign in, and have that layer add the condition to every search. Databases have such a layer for tables: in [*Data Governance as Code*](https://rollingedition.com/data-governance-as-code/s/narrow-by-attribute), a policy turns facts about the reader into a row filter, which the engine adds to the query. If you put one in front of an index, tune its filters as you would any other. A permission often follows a department or a subject, and those are the filters that [size alone gets wrong](#a-routing-rule).

## Run filters in service {#filters-in-service}

A choice between a scan and a width is made once, on one collection and one set of questions. Both will change, so keep what you'd need to make the choice again.

1. **Record the choice for each filter with its evidence.** Keep the width or the word "scan", the recall for inside and for outside questions, how many questions of each kind there were, and the work. Measure all of it again after any rebuild, and whenever the library or the settings change.

2. **Count the papers that pass, on a schedule.** The count is a scan's whole cost. In a growing collection, a fixed day becomes a smaller share, and a subject passes more papers every week. When a scanned filter's count rises above the work of a width that reached the bar, tune it again.

3. **Count the empty slots in each answer, by filter.** Row -1 marks them in faiss. When a list is short and more papers pass than it holds, scan for that question and log it. A filter whose short lists increase is being asked more questions from outside.

4. **Log the questions that arrive with each filter.** A title tells you its field, but a typed question doesn't, so sample some and sort them into inside and outside by hand. If the outside ones are missing from your test set, its recall describes other people's searches.

What this chapter decided:

- Under a filter, recall is measured against the exact ten among the papers that pass.
- A filter is scanned unless the graph reaches the bar for fewer comparisons, for questions from inside and from outside the filter alike.
- The bar of 0.9 on titles is the one used in this chapter, and the index target from [chapter 3](#nprobe-dial) is unchanged.
- A filter is never used as a permission.
