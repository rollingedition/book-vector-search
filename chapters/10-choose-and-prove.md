---
chapter_id: choose-and-prove
---

# Choose an index, and prove it before you switch

By the end of this chapter you can choose an index by what your server runs out of, and show from evidence whether replacing the one you have would cost people papers that they can find today.

The university still runs the book's graph, at width 64, in a faiss index outside the database, and that graph can't delete. When a paper is withdrawn, faiss has no way to take it out of an HNSW index, so it stays until somebody rebuilds the whole graph. The plan is to move to [clusters](#inverted-file), where a withdrawn paper is taken off its list, and to search them at `nprobe` 24. On a thousand title queries, the average recall of the clusters is even a little higher than the graph's, by {{out:upgrade-gate:nprobe_24_recall_titles_mean}}. The move looks safe.

Then somebody types *{{out:upgrade-gate:first_lost_title}}*. The graph returns that paper, and the clusters don't. It is the first of {{out:upgrade-gate:nprobe_24_lost}} titles in that thousand whose own paper would disappear in the move. Another {{out:upgrade-gate:nprobe_24_gained}} titles would find theirs for the first time. Average recall counts all ten places on a page alike, so it has no line for the {{out:upgrade-gate:nprobe_24_lost}} people who typed an exact title and lost their paper.

Two other graphs can delete, and each has its price. pgvector's drops a withdrawn paper when VACUUM cleans the index, as [chapter 9](#deletes-and-vacuum) showed, but the vectors have to live in PostgreSQL. usearch's needs no database, and [chapter 8](#deletes) measured what it costs: the removed papers stay in the graph, searches keep walking through them, and with 60% of the papers gone a search needs {{out:delete-and-search:removed_60_work_ratio}} times the work of a fresh build.

Our recommendation is neither design. At 100,000 papers, use [exact search](#ask-in-words): it loses nothing, and it deletes a paper by dropping a row. It stops being the answer when something runs out, and what runs out tells you which design to take. This chapter makes that choice for the university, then builds a gate that judges the next plan by the people it would fail as well as by its average.

## Ask what runs out {#the-exact-baseline}

An approximate index gives up papers to save something. So before you give up any, ask whether you are short of what it saves.

Exact search spends two things. It compares the query with every paper, which is {{out:the-decision-table:exact_work_titles}} comparisons for each question, and it keeps every full vector in memory, which is {{out:the-decision-table:full_vectors_mb}} MB. In return there is no setting to tune, and a filter only leaves it fewer papers to compare. On the finder's collection neither cost is a strain. Yours may differ, and comparisons count work, not seconds, so try exact search on your own server with the questions of your busiest hour.

Growth is what changes the answer. Bytes grow in step with the papers, so you can work them out before you build anything.

[Example: bytes-at-scale](../examples/bytes-at-scale.py)

| Design | Memory at 1 million papers, GB | At 10 million | At 100 million | Full vectors |
| --- | --- | --- | --- | --- |
| Exact search | {{out:bytes-at-scale:1000000_papers_exact_memory_gb}} | {{out:bytes-at-scale:10000000_papers_exact_memory_gb}} | {{out:bytes-at-scale:100000000_papers_exact_memory_gb}} | in memory |
| Clusters | {{out:bytes-at-scale:1000000_papers_clusters_memory_gb}} | {{out:bytes-at-scale:10000000_papers_clusters_memory_gb}} | {{out:bytes-at-scale:100000000_papers_clusters_memory_gb}} | in memory |
| Graph | {{out:bytes-at-scale:1000000_papers_graph_memory_gb}} | {{out:bytes-at-scale:10000000_papers_graph_memory_gb}} | {{out:bytes-at-scale:100000000_papers_graph_memory_gb}} | in memory |
| One-byte codes | {{out:bytes-at-scale:1000000_papers_one_byte_memory_gb}} | {{out:bytes-at-scale:10000000_papers_one_byte_memory_gb}} | {{out:bytes-at-scale:100000000_papers_one_byte_memory_gb}} | on disk |
| One-bit codes | {{out:bytes-at-scale:1000000_papers_one_bit_memory_gb}} | {{out:bytes-at-scale:10000000_papers_one_bit_memory_gb}} | {{out:bytes-at-scale:100000000_papers_one_bit_memory_gb}} | on disk |

Clusters and graphs save comparisons, and they need more memory than exact search does. Codes save memory, and they still compare the query with a code for every paper. So each kind is the remedy for a different shortage.

For codes, the disk must have room for everything in the exact search row, because rescoring reads a few full vectors for each question.

That is as far as arithmetic goes. Recall and settings have to be measured again at each size. In [chapter 6](#a-depth-for-your-size) the depth doubled as the collection grew fourfold, and in [chapter 8](#more-papers) a graph lost recall as papers arrived under fixed settings.

## Tune on one half, judge on the other {#tune-then-judge}

Chapters 3 and 4 tuned the clusters and the graph on abstracts alone, and left titles short. At `nprobe` 16 the clusters reach {{out:tuned-and-held-out:clusters_316_16_tuning_abstracts}} on the abstracts of the tuning half and {{out:tuned-and-held-out:clusters_316_16_tuning_titles}} on its titles. Whoever types a title is then served by a setting that was chosen for somebody else. The repair is to ask more of a setting: its recall has to reach 0.97 on both query sets before it can be picked.

The pick is made on the even-numbered queries, [as before](#nprobe-dial), and the odd-numbered ones are kept for the report.

A held-out set is the part of a dataset kept out of training and every tuning decision, then scored once at the end. Because nothing was chosen on it, its score is a fair estimate of how the system will do on data it has not seen. The judging half plays that part for every setting here.

[Example: tuned-and-held-out](../examples/tuned-and-held-out.py)

| Design | Setting tuned on abstracts | Tuned on both | Recall on titles, judging half | On abstracts |
| --- | --- | --- | --- | --- |
| Clusters, 316 lists | `nprobe` 16 | {{out:tuned-and-held-out:pick_clusters_316}} | {{out:tuned-and-held-out:judging_clusters_316_titles}} | {{out:tuned-and-held-out:judging_clusters_316_abstracts}} |
| Clusters, 1,265 lists | `nprobe` {{out:how-many-clusters:lists_1265_at_target_nprobe}} | {{out:tuned-and-held-out:pick_clusters_1265}} | {{out:tuned-and-held-out:judging_clusters_1265_titles}} | {{out:tuned-and-held-out:judging_clusters_1265_abstracts}} |
| Graph | width 64 | {{out:tuned-and-held-out:pick_graph}} | {{out:tuned-and-held-out:judging_graph_titles}} | {{out:tuned-and-held-out:judging_graph_abstracts}} |

At 100,000 papers every setting had to rise, and titles set how far. The planned `nprobe` of 24 isn't among the picks: it reaches {{out:tuned-and-held-out:clusters_316_24_tuning_titles}} on the tuning titles.

Codes need some thought before the same rule is let loose on them. Their setting is the rescoring depth, the number of candidates whose full vectors are read. When the codes hand over ten candidates for a page of ten, rescoring only sorts those ten into exact order. Recall counts which papers are there, not where they stand, so it can't change. So the sweep for codes starts at 20, twice the page.

[Example: tuned-codes](../examples/tuned-codes.py)

Starting lower would have hidden this. The ten best one-byte codes, with no rescoring at all, already reach {{out:tuned-codes:sq8_alone_tuning_titles}} on the tuning titles and {{out:tuned-codes:sq8_alone_tuning_abstracts}} on the abstracts. A rule that takes the smallest passing setting would have stopped at ten, and read ten vectors from disk for every question without winning back one paper. With ten candidates more, recall on that half is {{out:tuned-codes:sq8_20_tuning_titles}} on titles and {{out:tuned-codes:sq8_20_tuning_abstracts}} on abstracts. One-bit codes blur more, so they need {{out:tuned-codes:pick_rabitq}} candidates.

No setting was chosen on the judging half, so it is fair to each of them. It is less fair to the choice that comes next, because we compare designs on it, and earlier chapters have reported from it. The winner's score may be a little flattering. So once you have settled on a design and its setting, judge that one design on questions that nobody has used. Titles won't run short, since every paper brings one.

## Choose by what runs out {#choosing-a-design}

| What runs out | What to take | What you give up |
| --- | --- | --- |
| Nothing, as at 100,000 papers | Exact search | A comparison with every paper, for every question |
| Memory | One-byte codes with the full vectors on disk; one-bit codes when those don't fit | A code is still compared for every paper, and every question reads from the disk |
| Comparisons | Clusters; a graph if papers are rarely withdrawn | Some titles, and each filter becomes a setting to tune |
| Both | One-byte codes inside clusters | All that clusters give up, and the reads from disk |

The last row is where a collection of many millions ends up, because memory and comparisons run out together. Each paper is filed in a cluster as in chapter 3, and its list holds its one-byte code in place of its vector. A question opens a few lists, compares codes, and rescores the best from disk. faiss calls it `IndexIVFScalarQuantizer`.

Every design below was measured on the judging half, at the setting that tuning gave it for 100,000 papers. Take the design with you to another size, and leave the setting behind.

[Example: the-decision-table](../examples/the-decision-table.py)

| Design, setting at 100,000 papers | Titles found, of 1,000 | Recall, titles | Recall, abstracts | Compared for each title |
| --- | --- | --- | --- | --- |
| Exact search | {{out:the-decision-table:exact_titles_found_of_1000}} | {{out:the-decision-table:exact_recall_titles}} | {{out:the-decision-table:exact_recall_abstracts}} | {{out:the-decision-table:exact_work_titles}} vectors |
| Clusters, 316 lists, `nprobe` 32 | {{out:the-decision-table:clusters_316_titles_found_of_1000}} | {{out:the-decision-table:clusters_316_recall_titles}} | {{out:the-decision-table:clusters_316_recall_abstracts}} | {{out:the-decision-table:clusters_316_work_titles}} vectors |
| Clusters, 1,265 lists, `nprobe` 64 | {{out:the-decision-table:clusters_1265_titles_found_of_1000}} | {{out:the-decision-table:clusters_1265_recall_titles}} | {{out:the-decision-table:clusters_1265_recall_abstracts}} | {{out:the-decision-table:clusters_1265_work_titles}} vectors |
| Graph, width 96 | {{out:the-decision-table:graph_titles_found_of_1000}} | {{out:the-decision-table:graph_recall_titles}} | {{out:the-decision-table:graph_recall_abstracts}} | {{out:the-decision-table:graph_work_titles}} vectors |
| One-byte codes, depth 20 | {{out:the-decision-table:sq8_titles_found_of_1000}} | {{out:the-decision-table:sq8_recall_titles}} | {{out:the-decision-table:sq8_recall_abstracts}} | {{out:the-decision-table:sq8_work_titles}} codes, {{out:the-decision-table:sq8_vectors_rescored}} vectors |
| One-bit codes, depth 100 | {{out:the-decision-table:rabitq_titles_found_of_1000}} | {{out:the-decision-table:rabitq_recall_titles}} | {{out:the-decision-table:rabitq_recall_abstracts}} | {{out:the-decision-table:rabitq_work_titles}} codes, {{out:the-decision-table:rabitq_vectors_rescored}} vectors |
| One-byte codes in 316 lists, `nprobe` 32, depth 20 | {{out:the-decision-table:sq8_in_lists_titles_found_of_1000}} | {{out:the-decision-table:sq8_in_lists_recall_titles}} | {{out:the-decision-table:sq8_in_lists_recall_abstracts}} | {{out:the-decision-table:sq8_in_lists_work_titles}} codes and centres, {{out:the-decision-table:sq8_vectors_rescored}} vectors |

Read the titles found first, because recall hides who is behind a loss. The one-bit codes and the graph have nearly the same recall on titles, and they fail different people. Codes [blur every score and skip nobody](#blurred-not-lost), and a title's own paper leads the rest by enough to survive the blur, so both kinds of code find as many titles as exact search does. Clusters and the graph skip papers. When they skip the one that was asked for, nothing later in the search can bring it back, and that happens to twenty or more of these thousand people.

Skipping buys a great deal, all the same. For each title the graph compares {{out:the-decision-table:graph_work_titles}} vectors, where exact search compares {{out:the-decision-table:exact_work_titles}}. If your server can't compare every paper at your busiest hour, those titles are the price of answering at all. Putting codes in the lists doesn't add to it: the last row loses what the clusters lose and no more.

Averages also hide the slowest question. The costliest abstract compares {{out:the-decision-table:clusters_316_costliest_abstract}} vectors in the 316 clusters, where the average abstract compares {{out:the-decision-table:clusters_316_work_abstracts}}. Size the server for the first number.

### What happens when a filter arrives {#a-filter-nobody-tuned}

None of these settings was tuned for a filter. That's how a filter usually arrives: somebody adds a box to the page, and the index behind it stays as it was. The next table shows what each design does on that day, when only math papers may be returned, for titles [from inside math and from outside it](#related-questions). Beside that it sets the other two needs, deleting a paper and living in PostgreSQL.

[Example: the-decision-table-filtered](../examples/the-decision-table-filtered.py)

| Design | Recall from inside math, from outside | Short lists, of 1,000 | Can it delete? | In PostgreSQL |
| --- | --- | --- | --- | --- |
| Exact search | {{out:the-decision-table-filtered:exact_recall_inside}}, {{out:the-decision-table-filtered:exact_recall_outside}} | {{out:the-decision-table-filtered:exact_short_answers}} | Yes: drop the row | [Yes, by a scan](#exact-first) |
| Clusters, 316 lists | {{out:the-decision-table-filtered:clusters_316_recall_inside}}, {{out:the-decision-table-filtered:clusters_316_recall_outside}} | {{out:the-decision-table-filtered:clusters_316_short_answers}} | [Yes, at no extra work](#deletes) | `ivfflat` |
| Clusters, 1,265 lists | {{out:the-decision-table-filtered:clusters_1265_recall_inside}}, {{out:the-decision-table-filtered:clusters_1265_recall_outside}} | {{out:the-decision-table-filtered:clusters_1265_short_answers}} | As above | `ivfflat` |
| Graph | {{out:the-decision-table-filtered:graph_recall_inside}}, {{out:the-decision-table-filtered:graph_recall_outside}} | {{out:the-decision-table-filtered:graph_short_answers}} | Not in faiss; [usearch leaves a mark](#deletes) that costs work | `hnsw`, [cleaned by VACUUM](#deletes-and-vacuum) |
| One-byte codes | {{out:the-decision-table-filtered:sq8_recall_inside}}, {{out:the-decision-table-filtered:sq8_recall_outside}} | {{out:the-decision-table-filtered:sq8_short_answers}} | Yes, with a number kept for each paper | No |
| One-bit codes | {{out:the-decision-table-filtered:rabitq_recall_inside}}, {{out:the-decision-table-filtered:rabitq_recall_outside}} | {{out:the-decision-table-filtered:rabitq_short_answers}} | As above | Not these |
| One-byte codes in 316 lists | {{out:the-decision-table-filtered:sq8_in_lists_recall_inside}}, {{out:the-decision-table-filtered:sq8_in_lists_recall_outside}} | {{out:the-decision-table-filtered:sq8_in_lists_short_answers}} | Yes, off its list | No |

Somebody from outside math who filters for math papers gets {{out:the-decision-table-filtered:graph_recall_outside}} of the right ones from the graph. The search goes where the question leads, which is away from the papers that pass. In {{out:the-decision-table-filtered:graph_short_answers}} of the thousand searches it returns fewer than ten papers. Plenty pass this filter, {{out:the-decision-table-filtered:papers_that_pass}} of them, and the search stopped before it had met ten. Both kinds of code hold for both kinds of question, because every paper that passes has its code scored.

This isn't the last word on clusters or graphs. [Chapter 5](#a-routing-rule) has the repair: tune a width for each filter, or scan the papers that pass, which for math costs one comparison for each and loses nothing. But every filter you offer is then one more setting to find, and to check after each change.

Deleting from codes needs one precaution. Every code is scored in every search, so taking one away breaks no path to another. What can go wrong is the name that a paper answers to.

[Example: delete-from-codes](../examples/delete-from-codes.py)

After a tenth of the papers are withdrawn, a plain faiss index of codes closes the gaps and counts again from the start. Paper {{out:delete-from-codes:last_paper}} then answers as {{out:delete-from-codes:one_byte_last_paper_answers_as}}, and the finder would print another paper's title beside its score. Wrap the index in `IndexIDMap2`, which keeps a number for each paper, or put the codes in lists, which keep the numbers already. With its numbers kept, the paper answers as {{out:delete-from-codes:one_byte_numbered_last_paper_answers_as}}. The recall on titles is still {{out:delete-from-codes:recall_titles_after}}, and the withdrawn papers that come back number {{out:delete-from-codes:withdrawn_papers_returned}}.

The last column rules out the codes for a team that keeps its vectors in PostgreSQL. [pgvector](https://github.com/pgvector/pgvector/blob/v0.8.7/README.md) {{out:exact-in-sql:pgvector_16}} has no one-byte code. Its nearest relatives are half-precision vectors, at two bytes a number, and plain sign bits, rescored with the vectors in the database. We measured neither, so put them through the [gate](#gate-a-change) below like any other change.

**Working rule:** Stay with exact search until you can name what has run out. If it's memory, take codes. If it's comparisons, take clusters, or a graph when papers are rarely withdrawn. If it's both, put the codes inside the clusters. Tune whatever you take again at the size you have.

## Gate a change before it ships {#gate-a-change}

Go back to the plan that looked safe. To see what its average hid, take five invented titles and a change of index. Write 1 when a title finds its own paper and 0 when it doesn't.

| Title | Old index | New index | Change |
| --- | --- | --- | --- |
| A | 1 | 1 | 0 |
| B | 1 | 0 | −1 |
| C | 0 | 1 | +1 |
| D | 1 | 1 | 0 |
| E | 0 | 0 | 0 |

The old index finds three titles of five, and so does the new one. The average change is zero. Whoever needed B has lost a paper, though, and only the last column says so.

Two very different changes can have that average. In one, nobody's page moves. In the other, people change places. These five stand for everyone who will type a title next month, and next month may bring more people like B than like C. To see how far that could move the average, draw five titles from the table at random, allowing repeats, and average their changes. B, B, A, D and E give −0.4. C, C, A, D and E give +0.4. Draw many times, keep the middle 95% of the averages, and you have a [bootstrap interval](#how-many-queries-are-enough) for the change. Counting all 3,125 ways to draw five titles from five, the narrowest range that holds 95% of the averages runs from −0.6 to +0.6. For a change that moves nobody's page it runs from 0 to 0. The average is the same, and the interval shows that people changed places.

Comparing the two designs title by title is what makes this work, and [*Evaluating LLM Applications*](https://rollingedition.com/evaluating-llm-applications/s/paired-comparisons) sets out the method. A 95% interval comes from a procedure that would catch the true average change about 95 times in 100, if you repeated it with fresh questions each time. Its lower end shows how large a loss your questions can't rule out.

How large a loss would you accept? Somebody has to say, and before the results are in.

A margin, in full a non-inferiority margin, is how much worse a change may make a measure before a team rejects it, fixed before the change is tested. It turns "no worse" into something that a test can check. Ours are 0.005 of recall on titles, 0.005 of recall on abstracts, and 0.01 of titles found, which is ten people in a thousand. They are our judgement. Yours should come from what your readers would put up with.

A gate is an automatic check that stops a change from shipping unless its measurements meet rules fixed in advance. It puts the decision in the rules, before anyone has seen the results. This one has three clauses, one for each margin. A clause passes when the whole interval lies above minus its margin, and the change ships only if all three pass. Statisticians call each clause a non-inferiority test.

[Example: upgrade-gate](../examples/upgrade-gate.py)

{{fig:upgrade-gate}} puts two changes from the university's graph through it: the clusters at `nprobe` 24, which was the plan, and at 32, which passed on the tuning half.

![Two changes from the graph at width 64, each with an interval for recall on titles, titles found and recall on abstracts. At nprobe 24 the interval for titles found reaches past its dashed margin. At nprobe 32 all three intervals stay to the right of their margins.](../examples/figures/upgrade-gate.svg "The gate's three intervals for two changes from the graph; a dashed line marks minus each margin")

The plan fails. Its average change in titles found is {{out:upgrade-gate:nprobe_24_titles_found_mean}}, which is inside the margin, so a gate that read only averages would have let it through. But {{out:upgrade-gate:nprobe_24_lost}} titles were lost and {{out:upgrade-gate:nprobe_24_gained}} gained, and with that many changing hands the interval reaches down to {{out:upgrade-gate:nprobe_24_titles_found_low}}. A loss of twenty people in a thousand can't be ruled out.

At 32 the clusters pass every clause. The average change in titles found is {{out:upgrade-gate:nprobe_32_titles_found_mean}}, and the interval goes no lower than {{out:upgrade-gate:nprobe_32_titles_found_low}}. The university could ship this change, and gain an index that deletes. We still recommend exact search at this size, for reasons that the gate doesn't test: the clusters find fewer titles than exact search does, they need tuning for every filter, and they save no memory. A pass says that a change is no worse than what you have, within your margins. It can't say that no better change exists.

Nor does a pass mean that nobody loses. At 32 there are still {{out:upgrade-gate:nprobe_32_lost}} titles that only the graph finds, beside {{out:upgrade-gate:nprobe_32_gained}} that only the clusters find. Print both counts next to the verdict, so that whoever signs the change sees them.

### When a clause fails {#when-a-clause-fails}

A failed clause means that your questions can't rule out a loss larger than the margin. It doesn't mean that the loss is real. The tempting response is to raise `nprobe` until the gate opens. That uses the judging questions to choose a setting, and then they can no longer judge it.

Ask first whether the gate could have passed at all. Suppose that a change is harmless: as many titles change hands as at `nprobe` 24, which is {{out:how-many-titles:titles_changing_hands_of_1000}} in a thousand, and in the long run as many are gained as lost. How often would it pass the clause for titles found?

[Example: how-many-titles](../examples/how-many-titles.py)

| Title queries | Interval, either side of the average | Harmless changes that pass |
| --- | --- | --- |
| 1,000 | {{out:how-many-titles:1000_titles_half_width}} | {{out:how-many-titles:1000_titles_harmless_passes}} |
| 2,000 | {{out:how-many-titles:2000_titles_half_width}} | {{out:how-many-titles:2000_titles_harmless_passes}} |
| 3,000 | {{out:how-many-titles:3000_titles_half_width}} | {{out:how-many-titles:3000_titles_harmless_passes}} |
| 4,000 | {{out:how-many-titles:4000_titles_half_width}} | {{out:how-many-titles:4000_titles_harmless_passes}} |
| 5,000 | {{out:how-many-titles:5000_titles_half_width}} | {{out:how-many-titles:5000_titles_harmless_passes}} |

With 1,000 titles the interval reaches further than the margin on either side, so this clause blocks about two harmless changes in three. The cure is more questions. Four times as many titles halve the interval, and then nearly nine harmless changes in ten pass. So if a change matters to you and fails here, collect about 4,000 titles that nobody has used, and run the same setting through the same gate once more.

### What you have now sets the bar {#the-bar-is-what-you-have}

The gate compares a change with the index in service. Put the codes through it from two starting points, and its answer depends on which one is yours.

[Example: gate-the-codes](../examples/gate-the-codes.py)

| Change | Lost, gained | Titles found, lower end | Recall on titles, on abstracts, lower ends | Passes? |
| --- | --- | --- | --- | --- |
| Graph to one-bit codes, depth 100 | {{out:gate-the-codes:graph_to_one_bit_100_lost}}, {{out:gate-the-codes:graph_to_one_bit_100_gained}} | {{out:gate-the-codes:graph_to_one_bit_100_titles_found_low}} | {{out:gate-the-codes:graph_to_one_bit_100_recall_titles_low}}, {{out:gate-the-codes:graph_to_one_bit_100_recall_abstracts_low}} | Yes, barely |
| Graph to one-byte codes, depth 20 | {{out:gate-the-codes:graph_to_one_byte_20_lost}}, {{out:gate-the-codes:graph_to_one_byte_20_gained}} | {{out:gate-the-codes:graph_to_one_byte_20_titles_found_low}} | {{out:gate-the-codes:graph_to_one_byte_20_recall_titles_low}}, {{out:gate-the-codes:graph_to_one_byte_20_recall_abstracts_low}} | Yes |
| Exact search to one-bit codes, depth 100 | {{out:gate-the-codes:exact_to_one_bit_100_lost}}, {{out:gate-the-codes:exact_to_one_bit_100_gained}} | {{out:gate-the-codes:exact_to_one_bit_100_titles_found_low}} | {{out:gate-the-codes:exact_to_one_bit_100_recall_titles_low}}, {{out:gate-the-codes:exact_to_one_bit_100_recall_abstracts_low}} | No |
| Exact search to one-bit codes, depth 200 | {{out:gate-the-codes:exact_to_one_bit_200_lost}}, {{out:gate-the-codes:exact_to_one_bit_200_gained}} | {{out:gate-the-codes:exact_to_one_bit_200_titles_found_low}} | {{out:gate-the-codes:exact_to_one_bit_200_recall_titles_low}}, {{out:gate-the-codes:exact_to_one_bit_200_recall_abstracts_low}} | No |
| Exact search to one-byte codes, depth 20 | {{out:gate-the-codes:exact_to_one_byte_20_lost}}, {{out:gate-the-codes:exact_to_one_byte_20_gained}} | {{out:gate-the-codes:exact_to_one_byte_20_titles_found_low}} | {{out:gate-the-codes:exact_to_one_byte_20_recall_titles_low}}, {{out:gate-the-codes:exact_to_one_byte_20_recall_abstracts_low}} | Yes |

One-bit codes are good enough to replace the graph and not good enough to replace exact search, whose readers have more to lose. One-byte codes at depth 20 pass against both. If you take our advice and run exact search until memory runs out, the last row is the change you'll make. At this size it costs nothing that we could measure: no question on the judging half scores differently.

Be careful with an interval from zero to zero. Redrawing a thousand zeros gives only zeros, and that isn't certainty. If 3 people in 1,000 were going to lose a paper, a sample of a thousand would show none about one time in twenty. So a thousand questions without a loss leave room for a few in every thousand. A question can lose at most its whole page, which puts even that inside all three margins, and the clauses hold.

**Working rule:** Write the margins down first, compare question by question with the index in service, and ship when every interval clears its margin. When one doesn't, keep the setting, and bring fresh questions or another design.

## Keep a record, and check it every week {#in-service}

The gate describes one collection on one day. Papers arrive, questions change and libraries are upgraded, and whoever has to notice may not be the person who ran the gate. Leave them a record that a script wrote, so that no number in it is typed.

[Example: index-record](../examples/index-record.py)

**The record.** It names the papers, the embedding model, the libraries, the design and its setting, then the scores on both query sets, and under each filter for questions from inside and outside. The digest is a fingerprint of the index. Two builds gave {{out:index-record:index_digest}} both times, so anyone can find out whether the index in service is the one that was measured. When anything in the record changes, build again and put the result through the gate. For a graph, add the [papers with no way in](#papers-with-no-way-in), and find them again whenever you build with other papers: this one has {{out:the-decision-table:graph_papers_no_way_in}}.

**The weekly check, with two readings.** Chapter 8 searches [one fixed set of titles](#drift-in-service) each week and sets limits in advance. Because the titles never change, a fall has to come from the papers or from the index. It can't show that your readers have started asking something else. For that, send some live searches through exact search as well, over the same papers and with the same filter, and compare the two pages.

The natural alarm is a day that falls below the record. Work it through for the clusters at `nprobe` 32, which lose about 2 places in 100. Fifty searches a day fill 500 places, and on an average day {{out:weekly-check:places_lost_on_an_average_day}} of them go wrong. On eight days in ten the count is anywhere from {{out:weekly-check:places_lost_on_eight_days_in_ten}}, with nothing wrong. The record is an average, and an average has days on both sides, so a daily alarm would ring on a large share of ordinary days.

Two changes quieten it: pool the week, and allow a fall that you fixed in advance. A week holds 3,500 places, of which about {{out:weekly-check:places_lost_in_an_average_week}} go wrong. With chapter 8's limit, a fall of 0.02, it rings at {{out:weekly-check:places_lost_that_ring_in_a_week}}. Chance alone would have to double the losses for a whole week.

[Example: weekly-check](../examples/weekly-check.py)

Drawn from the judging half's titles with nothing wrong, {{out:weekly-check:ordinary_days_below_the_record}} of days fall below the record, and {{out:weekly-check:ordinary_weeks_past_the_limit_of_20000}} of 20,000 weeks cross the limit. It still rings when it should. If we put the same clusters at `nprobe` 16 in place of a worn index, recall is {{out:weekly-check:recall_at_16}} and {{out:weekly-check:worse_weeks_past_the_limit}} of weeks cross the limit. These figures come from the titles here, and not from live searches. Live searches mix titles, abstracts and much shorter questions, so take the starting value for this reading from your own first week in service.

The two readings together say what to do:

| Fixed titles | Live searches | What it points to | What to do |
| --- | --- | --- | --- |
| steady | steady | nothing | keep the index |
| fallen | either | the papers or the index | build fresh and compare, as in chapter 8 |
| steady | fallen | the questions, or a filter | tune again on recent questions, then run the gate |

**What a code was cut with.** One-byte codes store each number as its place between the lowest and the highest value seen at the build. A later paper with a number outside that range is stored at its edge. Record the range, and count the arrivals that fall outside. If the count climbs week after week, build again, so that the range is learned from the papers you have.

**Short lists and withdrawn papers.** These need no average, so look at them every day. A withdrawn paper on a page is a fault: take the index out of service. A page with fewer papers than pass its filter means a filter that needs tuning, and a scan of the papers that pass will fill that page meanwhile.

### On Monday, with your own collection {#on-monday}

1. Put exact search in front of your real questions for an hour, and write down its time and its memory. If it keeps up and it fits, use it, and stop here until one of the two changes.
2. If it doesn't, write down which one ran out. Take the design in [that row of the table](#choosing-a-design).
3. Collect two sets of questions, one of them with answers that you can check, such as titles. Split each in half, and add questions from outside each filter that you offer.
4. Tune on one half until every set reaches your target. Start codes at twice the page.
5. Agree the margins with someone who will hear the complaints, and write them down with the date.
6. Run the gate against the index that you have, on the other half. Read the titles lost before you read the averages.
7. If it passes, judge that one design once more on fresh questions. Then save the record, switch, and keep the old index until the first two weekly checks are in.
