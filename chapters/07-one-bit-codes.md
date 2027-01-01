---
chapter_id: one-bit-codes
---

# Search one bit per dimension, then rescore

By the end of this chapter you can shorten a paper to about 50 bytes with nothing learned but an average, correct the scores that such a code gives, and choose how many candidates to rescore.

The finder's recall check has failed, and this time a deeper list doesn't repair it. For the person who looks after the index, that means a day's work. They draw a fresh sample of papers, learn 48 codebooks from it, encode the whole collection again, and switch codes and codebooks at the same moment, because [a mismatch ruins every answer](#codes-belong-to-codebooks). How large a sample? How many rounds? Nobody is sure, and the result has to be measured before anyone can trust it.

What they'd like is a code with nothing to train. Suppose that all you may take from the collection is its average, one vector that a single pass over the papers gives you. Can you still get a paper down to about 50 bytes, and does such a code rank better or worse than the product codes it replaces?

This chapter builds one, a step at a time, from the crudest code there is: one bit for each number. You'll work every step by hand on the same three small papers before you measure it on [the collection](#the-collection), choose how deep to rescore, and see what the code needs in service. On the way you'll meet a ranking that misses about four of the ten nearest papers and still loses almost no title.

## Keep only the sign {#keep-the-sign}

The least that you can keep of a number is one bit: is it above zero or not? A paper's 384 numbers become 384 bits, which is 48 bytes.

**Binary quantization** is a way to shorten a vector to one bit for each number, set when the number is above a reference value, usually zero. The result is called a sign code, or a binary code. Two sign codes of equal length can be compared by counting the bits in which they differ.

That count has a name. **Hamming distance** is the number of positions at which two sequences of equal length, such as two strings of bits, differ. A search with sign codes ranks the papers by it, smallest first.

Here are a query and three papers of four numbers each, all invented. Every one has length 1, much as the collection's vectors all have nearly the same length. The dot product in the last column is the score that [exact search](#ask-in-words) would use.

| Vector | Numbers | Bits | Hamming distance from the query | Dot product with the query |
| --- | --- | --- | --- | --- |
| query | (0.3, 0.9, 0.3, −0.1) | 1110 | | |
| A | (0.5, −0.1, 0.7, 0.5) | 1011 | 2 | 0.22 |
| B | (0.9, −0.1, −0.3, 0.3) | 1001 | 3 | 0.06 |
| C | (0.4, −0.4, 0.8, −0.2) | 1010 | 1 | 0.02 |

The right order is A, B, C. The bits put C first, and C is the worst of the three. It disagrees with the query in one place only, but that place is the second number, where the query has 0.9 and C has −0.4. To a count of bits, a disagreement over the query's largest number weighs no more than one over its smallest.

[Example: sign-bits-by-hand](../examples/sign-bits-by-hand.py)

On the collection, the sign code's recall at ten for titles is {{out:sign-bits-by-hand:recall_alone_titles}}. [Rescoring](#rescore-the-short-list) its best 100 papers with the full vectors lifts that to {{out:sign-bits-by-hand:recall_depth_100_titles}}. Both fall well short of the product codes of the same size, which give {{out:recall-for-bytes:product_48_recall_alone_titles}} and {{out:recall-for-bytes:product_48_recall_rescored_100_titles}}. So far, giving up the training costs recall.

## Centre the vectors first {#centring-the-vectors}

Look at the papers' bits again. The first is 1 for all three, and the second is 0 for all three. A bit that every paper shares adds the same amount to every distance, so it can't put one paper ahead of another. Half of this small code is wasted.

The reference is at fault. All three papers lie above zero in their first number, so zero doesn't divide them. Their average does.

**Centring** a set of vectors means subtracting the set's average from each one. Each number then says how far its vector lies above or below the average, so a code that keeps only the sign can tell apart vectors that all lean one way. A query is centred with the same average, which is fixed before any query arrives.

The mean of A, B and C is (0.6, −0.2, 0.4, 0.2). Subtract it from all four vectors and take the signs again:

| Vector | Centred numbers | Bits | Hamming distance from the query |
| --- | --- | --- | --- |
| query | (−0.3, 1.1, −0.1, −0.3) | 0100 | |
| A | (−0.1, 0.1, 0.3, 0.3) | 0111 | 2 |
| B | (0.3, 0.1, −0.7, 0.1) | 1101 | 2 |
| C | (−0.2, −0.2, 0.4, −0.4) | 0010 | 2 |

Each of the four bits divides the papers, and C no longer ranks first on a false lead. But the three are tied, so the code still can't say which to show first.

[Example: centre-first](../examples/centre-first.py)

The collection gains in the same modest way. Recall goes from {{out:sign-bits-by-hand:recall_alone_titles}} to {{out:centre-first:recall_alone_titles}} for the codes alone, and from {{out:sign-bits-by-hand:recall_depth_100_titles}} to {{out:centre-first:recall_depth_100_titles}} after rescoring 100. Better bits aren't enough.

## Keep the query whole {#keep-the-query-whole}

The papers are cut to bits because there are 100,000 of them to store. There is one query, and it isn't stored at all. Cutting it to bits saved nothing worth having, and it threw away which of its numbers are large.

So leave the query's centred numbers as they are, and let each paper's bits say only whether to add or subtract them: add where the bit is 1, subtract where it is 0.

| Paper | Bits | Sum over the query's centred numbers | Result |
| --- | --- | --- | --- |
| A | 0111 | 0.3 + 1.1 − 0.1 − 0.3 | 1.0 |
| B | 1101 | −0.3 + 1.1 + 0.1 − 0.3 | 0.6 |
| C | 0010 | 0.3 − 1.1 − 0.1 + 0.3 | −0.6 |

The tie is gone, and the order is right. The query's second number, 1.1, is far larger than its others. A and B agree with its sign and C doesn't, and that settles C's place. The papers' codes haven't changed by a single bit.

[Example: query-kept-whole](../examples/query-kept-whole.py)

On the collection this is a larger step than centring was. Recall rises from {{out:centre-first:recall_alone_titles}} to {{out:query-kept-whole:recall_alone_titles}} for the codes alone, and from {{out:centre-first:recall_depth_100_titles}} to {{out:query-kept-whole:recall_depth_100_titles}} after rescoring. With no byte added, the code has passed the product code of the same size, and all it has taken from the collection is a mean.

## Add RaBitQ's two corrections {#rabitq-by-hand}

The sum treats every centred number of a paper as plus or minus one, so it can't tell a paper close to the mean from one far away. It also leaves out part of the score. RaBitQ repairs both, with two numbers stored for each paper.

**RaBitQ** is a method that shortens vectors to one or a few bits for each number, after subtracting a centre, such as their mean, and rotating all in the same random way. Stored corrections let it estimate distances and dot products with an error bound that holds with high probability.

This section builds the one-bit form with the mean as its centre, and without the rotation. faiss leaves that step to you: its [header](https://github.com/facebookresearch/faiss/blob/v1.16.1/faiss/impl/RaBitQuantizer.h) says that the rotation "is performed externally". The error bound in [the method's paper](https://arxiv.org/html/2405.12497) depends on it, so the codes here come without that promise. On your own vectors, measure with a rotation and without.

The **first correction** is a multiplier. Divide the sum of a paper's squared centred numbers by the sum of their absolute values. For A that is 0.20 / 0.80 = 0.25, and for B it is 0.60 / 1.20 = 0.50. Multiplying by it puts the sum on the scale of a real dot product between centred vectors.

The **second correction** is an addition. Centring took something away from the score: the paper's own dot product with the mean. It doesn't depend on the query, so it can be worked out once, stored, and added back. One more part depends on the query alone. It is the same for every paper and can't change the order, so it is left out.

| Paper | Sum from the bits × multiplier | After the first correction | Product with the mean | After both |
| --- | --- | --- | --- | --- |
| A | 1.0 × 0.250 | 0.25 | 0.70 | 0.95 |
| B | 0.6 × 0.500 | 0.30 | 0.50 | 0.80 |
| C | −0.6 × 0.333 | −0.20 | 0.60 | 0.40 |

After both corrections the order is right: A, B, C. After the first alone, B has overtaken A. A step that makes each estimate more faithful has made the ranking worse. Why?

Compare the multipliers with the products. B has the largest multiplier and the smallest product with the mean, and A has the reverse. That is no accident of these three. When all the vectors have the same length, a paper far from the mean has a large multiplier, because its centred numbers are large, and a small product with the mean, because it points elsewhere. So the first correction raises exactly the papers that the second would pull down. Apply it alone, and they stay up.

[Example: rabitq-two-corrections](../examples/rabitq-two-corrections.py)

The collection's vectors are tied together in the same way. Over the 100,000 papers, the correlation between the two stored numbers is {{out:rabitq-two-corrections:scale_and_own_product_correlation}}, where −1 would mean that one falls in exact step as the other rises. The recall follows:

| What the code uses | Recall at ten, titles |
| --- | --- |
| Signs of the paper and the query | {{out:sign-bits-by-hand:recall_alone_titles}} |
| The same, centred on the mean | {{out:centre-first:recall_alone_titles}} |
| The query kept whole | {{out:query-kept-whole:recall_alone_titles}} |
| With the first correction alone | {{out:rabitq-two-corrections:recall_first_correction_titles}} |
| With both corrections | {{out:rabitq-two-corrections:recall_both_titles}} |

The corrections are one repair in two parts, and half of it is worse than none. If you write this code yourself, test it against exact search after both are in.

faiss's index agrees with the hand version: with the query kept whole, its recall is {{out:rabitq-two-corrections:recall_faiss_query_whole_titles}}, and the example checks that at least 99% of titles get the same ten papers. By default, though, faiss rounds the query to four bits a number, a setting called `qb`. That costs little here, as the next section's {{out:recall-for-bytes:rabitq_1bit_recall_alone_titles}} shows. Cut the query to one bit, and recall falls to {{out:rabitq-two-corrections:recall_faiss_query_cut_to_one_bit_titles}}. The query's numbers were worth keeping.

## See what each byte buys {#what-each-byte-buys}

The two stored numbers take 8 bytes, so a one-bit RaBitQ code is {{out:recall-for-bytes:rabitq_1bit_bytes}} bytes a paper. That is more than the 48 of chapter 6's product code, and a larger code ought to win. To be fair to product codes, give them more: 64 parts, and so 64 bytes. RaBitQ can also keep more than one bit for each number, so the table includes its 2-bit and 4-bit forms. (Above one bit, faiss stores 20 bytes of corrections for each paper, not 8.)

[Example: recall-for-bytes](../examples/recall-for-bytes.py)

| Code | Bytes a paper | Recall at ten, titles | After rescoring 100 |
| --- | --- | --- | --- |
| Product code, 48 parts | {{out:recall-for-bytes:product_48_bytes}} | {{out:recall-for-bytes:product_48_recall_alone_titles}} | {{out:recall-for-bytes:product_48_recall_rescored_100_titles}} |
| Product code, 64 parts | {{out:recall-for-bytes:product_64_bytes}} | {{out:recall-for-bytes:product_64_recall_alone_titles}} | {{out:recall-for-bytes:product_64_recall_rescored_100_titles}} |
| RaBitQ, 1 bit | {{out:recall-for-bytes:rabitq_1bit_bytes}} | {{out:recall-for-bytes:rabitq_1bit_recall_alone_titles}} | {{out:recall-for-bytes:rabitq_1bit_recall_rescored_100_titles}} |
| RaBitQ, 2 bits | {{out:recall-for-bytes:rabitq_2bit_bytes}} | {{out:recall-for-bytes:rabitq_2bit_recall_alone_titles}} | {{out:recall-for-bytes:rabitq_2bit_recall_rescored_100_titles}} |
| RaBitQ, 4 bits | {{out:recall-for-bytes:rabitq_4bit_bytes}} | {{out:recall-for-bytes:rabitq_4bit_recall_alone_titles}} | {{out:recall-for-bytes:rabitq_4bit_recall_rescored_100_titles}} |

The code with no training beats the trained one that is larger than it, alone and after rescoring. That answers the opening's question for plain product codes like chapter 6's.

![Recall at ten on title queries for the one-bit RaBitQ code at 56 bytes is above the 64-byte product code, alone and after rescoring 100; the two- and four-bit codes reach higher at more bytes.](../examples/figures/recall-against-bytes.svg "Recall at ten against the bytes a paper takes, for product codes and RaBitQ codes, alone and after rescoring 100")

{{fig:recall-against-bytes}} also shows where to stop. Without rescoring, every extra byte raises RaBitQ's recall. With it, the one-bit code already reaches {{out:recall-for-bytes:rabitq_1bit_recall_rescored_100_titles}}, and the second bit adds the little that is left for about twice the memory. Among these codes, if you will rescore, start with one bit. Where memory allows a byte a number, the [one-byte codes](#one-byte-per-number) come first.

Would a better-trained product code win? It depends on what the training learns. The next example trains the 64-byte code in two other ways: with three times the papers, and with a rotation learned first. The rotation turns all the vectors together, so that the directions in which papers vary most are shared out among the parts. It comes from [*Optimized Product Quantization*](https://www.microsoft.com/en-us/research/publication/optimized-product-quantization-for-approximate-nearest-neighbor-search/), whose parametric solution computes it in one step from the covariance of a sample. faiss has an OPQ of its own, which alternates the rotation with the codebooks.

[Example: train-it-better](../examples/train-it-better.py)

| 64-byte product code | Recall at ten, titles | After rescoring 100 |
| --- | --- | --- |
| Trained on three times the papers | {{out:train-it-better:three_times_the_papers_recall_alone_titles}} | {{out:train-it-better:three_times_the_papers_recall_rescored_100_titles}} |
| With a learned rotation | {{out:train-it-better:learned_rotation_recall_alone_titles}} | {{out:train-it-better:learned_rotation_recall_rescored_100_titles}} |

More papers change almost nothing. The learned rotation changes the winner: this product code ranks better than one-bit RaBitQ, for 8 more bytes a paper. RaBitQ's advantage is that it gets this close with no sample to draw, no rounds to choose and no codebooks to keep. We recommend RaBitQ as the first code to try at about 50 bytes. Choose a product code with a learned rotation when those last points of recall are worth a training run each time the collection changes.

Every recall here comes from a flat index, which compares the query with all 100,000 codes. One-bit codes don't require that. faiss's [`IndexIVFRaBitQ`](https://github.com/facebookresearch/faiss/blob/v1.16.1/faiss/IndexIVFRaBitQ.h) keeps them inside the lists of [chapter 3](#inverted-file). A query then reads only the lists that it opens, and the papers in the others are missed, as they are with [product codes inside lists](#rescore-the-short-list). Before you train one with the inner product, set `cp.spherical = False`, unless your vectors have length 1. By default [faiss scales the lists' centres to length 1](https://github.com/facebookresearch/faiss/blob/v1.16.1/faiss/IndexIVF.cpp), and subtracting such a short centre from a long vector hardly centres it.

## Choose the depth on tuning queries {#the-depth-to-rescore}

Depth 100 has served for comparing codes. Depth is how many of the codes' best candidates are rescored with the full vectors to give the final ten. To serve people, choose it as [chapter 6](#a-depth-for-your-size) did: on the book's [target](#nprobe-dial), recall at ten of 0.97 on the 1,000 tuning abstracts, and then report the 1,000 judging queries, which had no part in the choice. The target is set on abstracts, the harder test of a code: no abstract has a paper of its own in the collection, so most have a first paper that is not far ahead of the second.

[Example: choose-a-depth](../examples/choose-a-depth.py)

| Depth | Recall at ten, tuning abstracts |
| --- | --- |
| 10 | {{out:choose-a-depth:tuning_abstracts_depth_10}} |
| 20 | {{out:choose-a-depth:tuning_abstracts_depth_20}} |
| 50 | {{out:choose-a-depth:tuning_abstracts_depth_50}} |
| 100 | {{out:choose-a-depth:tuning_abstracts_depth_100}} |
| 200 | {{out:choose-a-depth:tuning_abstracts_depth_200}} |

Past depth 50 the gains flatten, and every step deeper reads more full vectors for less recall.

The smallest of these depths that reaches the target is {{out:choose-a-depth:chosen_depth}}, where chapter 6's product codes, tried in steps of 50, needed {{out:deeper-for-more-papers:papers_100000_depth_at_target}}.

It holds on the judging half, with recall of {{out:choose-a-depth:judged_recall_abstracts}} on abstracts and {{out:choose-a-depth:judged_recall_titles}} on titles, and {{out:choose-a-depth:judged_titles_found}} of the 1,000 judging titles find their own paper.

This depth was measured at 100,000 papers. [Product codes needed a deeper list as the collection grew](#a-depth-for-your-size), and we haven't measured how fast one-bit codes do. Choose yours at the size that you'll serve.

## Blurred, not lost {#blurred-not-lost}

Take the rescoring away for a moment. Alone, the one-bit codes (faiss's RaBitQ, with its default four-bit query) return about six of the true ten. [Chapter 1's graph](#find-a-title), with faiss's default settings, returns more than nine. Suppose that you had to serve one of them as it is, to people who type a title and expect that paper. Which would turn more of them away? Decide before you read on.

[Example: blurred-or-lost](../examples/blurred-or-lost.py)

| Search | Recall at ten, titles | Titles found, of 2,000 | Work per query |
| --- | --- | --- | --- |
| One-bit codes, no rescoring | {{out:blurred-or-lost:recall_codes_titles}} | {{out:blurred-or-lost:titles_found_codes}} | {{out:blurred-or-lost:work_codes_per_query}} |
| Default graph | {{out:blurred-or-lost:recall_default_graph_titles}} | {{out:blurred-or-lost:titles_found_default_graph}} | {{out:blurred-or-lost:work_default_graph_per_query}} |
| Book's graph, width 64 | {{out:blurred-or-lost:recall_book_graph_titles}} | {{out:blurred-or-lost:titles_found_book_graph}} | {{out:blurred-or-lost:work_book_graph_per_query}} |

The graph turns away far more. Of the {{out:blurred-or-lost:titles_found_exact}} titles that exact search finds, it loses {{out:blurred-or-lost:titles_lost_default_graph}}, and the codes lose {{out:blurred-or-lost:titles_lost_codes}}.

Read the last column before you draw a lesson from that. The codes were compared with the query {{out:blurred-or-lost:work_codes_per_query}} times, once for every paper, and the graph made {{out:blurred-or-lost:work_default_graph_per_query}} comparisons. So this isn't a contest between two equal efforts, and bits have no special gift for finding titles. The same codes inside clusters would lose the papers in every list left unopened. What the table compares is two ways to be wrong: to score every paper a little wrongly, or to score a few exactly and never see the rest.

The difference shows when you ask which of the true ten come back:

| Place in the true ten | One-bit codes | Default graph | Book's graph, width 64 |
| --- | --- | --- | --- |
| 1 | {{out:blurred-or-lost:codes_returned_at_place_1}} | {{out:blurred-or-lost:default_graph_returned_at_place_1}} | {{out:blurred-or-lost:book_graph_returned_at_place_1}} |
| 2 | {{out:blurred-or-lost:codes_returned_at_place_2}} | {{out:blurred-or-lost:default_graph_returned_at_place_2}} | {{out:blurred-or-lost:book_graph_returned_at_place_2}} |
| 5 | {{out:blurred-or-lost:codes_returned_at_place_5}} | {{out:blurred-or-lost:default_graph_returned_at_place_5}} | {{out:blurred-or-lost:book_graph_returned_at_place_5}} |
| 10 | {{out:blurred-or-lost:codes_returned_at_place_10}} | {{out:blurred-or-lost:default_graph_returned_at_place_10}} | {{out:blurred-or-lost:book_graph_returned_at_place_10}} |

The codes keep the first place and lose more the further down you look. [Chapter 6](#product-codes) gave the reason, and it holds here too: an error does harm only where it is larger than the lead. Each paper is about 2,000 long, so a paper scored against itself gives about 4 million. For the median title, the first paper leads the second by {{out:blurred-or-lost:place_1_leads_2_thousands}} thousand. The one-bit codes' error, with the query kept whole, has a spread of about {{out:blurred-or-lost:codes_error_spread_thousands}} thousand. The tenth paper leads the eleventh by {{out:blurred-or-lost:place_10_leads_11_thousands}} thousand, and can't survive that.

A skip follows no such rule. The graph misses papers because its walk never reached them, and a paper that was never scored gains nothing from a clear lead. It loses the lower places somewhat more often, but the first isn't safe: in {{out:blurred-or-lost:own_first_among_lost_default_graph}} of the {{out:blurred-or-lost:titles_lost_default_graph}} titles that it lost, the missing paper was the true first.

The two mistakes also differ in what you can do about them. A blurred paper is usually still near the top, so rescoring a longer list brings it back. A skipped paper is on no list, and rescoring can't help it. Only more search can: the book's graph, which compares more papers, loses {{out:blurred-or-lost:titles_lost_book_graph}}.

None of this makes a blurred ranking good enough for every question. Someone who pastes in an abstract wants all ten of the nearest papers, and there the codes' lower places are most of the answer.

**Working rule:** When people look for one paper that should stand clear of the rest, judge a search by titles found as well as recall, and prefer a blurred score for every paper to an exact score for some, if you can afford the work. When all ten places matter, rescore, and judge by recall.

## Keep the codes with their mean {#codes-belong-to-the-mean}

A code with nothing to train still has something to lose. Each bit says "above the mean" or "below the mean", and it is true only of the mean that it was made with.

Suppose that a weekly job refreshes the index's settings and, by mistake, calls faiss's `train()` on the index that is already full, with only the papers from the largest field. faiss replaces the mean and keeps the old codes. It raises no error.

[Example: move-the-mean](../examples/move-the-mean.py)

| Mean and codes | Recall at ten, titles | After rescoring 100 | Titles found after rescoring, of 2,000 |
| --- | --- | --- | --- |
| The collection's mean, its own codes | {{out:move-the-mean:own_mean_recall_alone_titles}} | {{out:move-the-mean:own_mean_recall_rescored_100_titles}} | {{out:move-the-mean:own_mean_rescored_100_titles_found}} |
| The largest field's mean, the old codes | {{out:move-the-mean:only_mean_replaced_recall_alone_titles}} | {{out:move-the-mean:only_mean_replaced_recall_rescored_100_titles}} | {{out:move-the-mean:only_mean_replaced_rescored_100_titles_found}} |
| The largest field's mean, every paper encoded again | {{out:move-the-mean:mean_and_codes_replaced_recall_alone_titles}} | {{out:move-the-mean:mean_and_codes_replaced_recall_rescored_100_titles}} | {{out:move-the-mean:mean_and_codes_replaced_rescored_100_titles_found}} |

When [codebooks were replaced under their codes](#codes-belong-to-codebooks), recall fell to {{out:retrain-the-codebooks:only_codebooks_replaced_depth_10_recall_titles}}, and anyone who tried a search would have seen it. This mistake is quieter. Only {{out:move-the-mean:bits_that_would_change_percent}}% of the bits would be different under the other mean, so recall sags and doesn't collapse. People who search by title notice nothing, because titles found barely moves. You can't catch it by looking at answers.

The last row is a comfort. That mean describes one field and sits {{out:move-the-mean:distance_between_means}} away from the collection's. With codes of its own, it still gives nearly the recall of the right one. So an old mean isn't an emergency. As the collection grows, encode each new paper with the stored mean and leave the other codes alone. What does the damage is a mean and codes that don't match.

That calls for two checks, and they answer different questions. A fingerprint of the mean, stored with the codes, says whether the two belong together, yes or no. It says nothing about drift, since the stored mean is the one the codes were made with, however far the collection has moved from it. For drift, measure the distance between the stored mean and the collection's mean as it is today.

## Run one-bit codes in service {#one-bit-in-service}

Five things belong in the index's record, each with what to do when it changes.

1. **The mean and its fingerprint.** Store both with the codes, and compare the fingerprint each time the index is loaded or its settings are refreshed. If it doesn't match, don't serve: put the old mean back, or encode every paper with the new one and switch both together.

2. **How far the mean has drifted.** Once a month, record the distance from the stored mean to the current one, beside the month's recall. When recall at your depth falls and that distance has grown, encode a copy of the collection with the current mean and compare the two. Switch only if the copy's recall is better.

3. **Recall on both query sets, and titles found on titles.** Titles found alone hides a wrong mean, and recall alone hides missing first papers. If titles found drops, papers are being skipped, so look at the index around the codes: the lists opened, or the graph. If only recall drops, look at the mean first and then the depth.

4. **The depth, with its target and the number of papers.** Here that is {{out:choose-a-depth:chosen_depth}}, for 0.97 on tuning abstracts at 100,000 papers. Measure it again when the collection has grown by half. In a flat index the work grows in step with the collection, so record the codes compared for each query too. When that takes too long, put the codes inside clusters and measure the pair.

5. **The query's bits, and where the full vectors are.** `qb` belongs to the search and not to the codes, so a change of configuration can lower recall with no paper touched. Record it, and measure recall again if it changes. Rescoring and encoding both need the full vectors, which [can wait on disk](#full-vectors-on-disk). Alert when the file is missing, and don't fall back to the codes' own ranking without saying so.

**The decisions this chapter made:**

- At about 50 bytes a paper, start with one-bit RaBitQ codes: both corrections, the query at faiss's default of four bits, and no training beyond the mean.
- Use a product code with a learned rotation when its extra recall is worth repeating the training.
- Rescore to a depth chosen on tuning abstracts, {{out:choose-a-depth:chosen_depth}} here.
- Replace a mean and its codes together, or leave both alone.
- Report titles found beside recall, because a blurred paper can be rescored and a skipped one can't.
