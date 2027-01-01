---
chapter_id: shrink-vectors
---

# Shrink vectors with scalar and product codes

By the end of this chapter you can work out how many papers fit in the memory you have, store a paper in 384 bytes or in 48 in place of 1,536, and win back most of the recall that the smaller copies lose.

One morning the finder doesn't start. Nothing is wrong with its index or its settings. Over the year the collection has grown to a million papers, and the person who runs the server allows the finder 1 GB of memory. The vectors alone need 1.536 GB, so loading them stops partway.

The repairs of the earlier chapters don't help here. [Clusters](#inverted-file) and a [graph](#neighbour-graph) compare a question with fewer papers, but they still hold every paper's full vector, and the graph adds its links on top. That leaves three ways out: a larger server, fewer papers, or less kept of each paper.

This chapter takes the third. The scene is invented and its arithmetic isn't. You'll also see two ways to lose the recall again in service, one of which leaves pages with almost no right paper on them.

**Quantization** is the replacement of a vector's numbers, one at a time or in groups, by short codes that stand for approximate values. It saves memory, and scores computed from the codes are estimates. The same word is used for shrinking the weights of a model, which is a different job, and [*Small Open Models*](https://rollingedition.com/small-open-models/s/one-call-to-quantize-the-linear-layers) covers it.

## Work out how many papers fit {#where-the-bytes-go}

Memory runs out paper by paper, so start with the cost of one. Its vector has 384 numbers of four bytes each, which is 1,536 bytes. At 100,000 papers that made the {{out:load-the-papers:megabytes_in_all}} MB of [chapter 1](#the-collection), and it grows in step with the collection: by arithmetic, 15.36 GB at 10 million papers.

The vector is rarely all that an index keeps. Three other things can sit beside it:

- **The paper's number.** In a flat index a paper's position is its number, so nothing is stored. An index that files papers in lists has to keep the number, and faiss keeps it in [eight bytes](https://raw.githubusercontent.com/facebookresearch/faiss/v1.16.1/faiss/MetricType.h).
- **The links.** The graph of [chapter 4](#graphs-in-service) keeps {{out:ef-sweep:link_bytes_per_paper}} bytes of them for each paper.
- **Anything stored once,** however many papers there are, such as the centres of the clusters.

That gives a rule for any server:

> papers that fit = (memory for the index − bytes stored once) ÷ bytes kept for each paper

The memory for the index is what remains after the operating system, the program and the titles and abstracts it displays. If you replace an index while the old one still answers, both must fit at once, so halve it.

Take the 1 GB from the opening, which is 10^9 bytes. Full vectors in a flat index take 1,536 bytes a paper, and 651,041 papers fit. With the graph's links, each paper takes 1,536 plus {{out:ef-sweep:link_bytes_per_paper}} bytes, 1,680 in all, and 595,238 fit. Turned round, the same rule, by arithmetic, gives a budget. A million papers in 1 GB leave 1,000 bytes for each, and 10 million leave 100. The first budget is less than a full vector, and the second is less than a fifteenth of one.

Only the 100,000-paper collection was measured; every larger size here is arithmetic on bytes. If your own collection fits, stop here and keep the full vectors: [exact search](#ask-in-words) over them has nothing to tune and loses nothing.

## Store one byte a number {#one-byte-per-number}

A float32 can hold numbers from the tiny to the astronomical, and a vector's numbers use almost none of that range. In any one position, all the papers lie between some lowest value and some highest. Cut that range into 255 equal cells, numbered from 0, and give the highest value a number of its own, 255. Then store for each number only its cell. A cell number fits in one byte, so the vector takes 384.

Take one number, invented for the case. The lowest value in its position is −0.10, and the span, the highest minus the lowest, is 0.80. The number is 0.33. Its place in the range is (0.33 + 0.10) ÷ 0.80 × 255, which is 137.06, so it falls in cell 137. To get a number back, take the middle of that cell: −0.10 + (137.5 ÷ 255) × 0.80, which is 0.3314. The copy is 0.0014 away from 0.33. No number inside the range can come back more than half a cell from where it started, and half a cell here is 0.80 ÷ 255 ÷ 2, about 0.0016.

What we have done has a name. **Scalar quantization** is a way to shorten a vector: each number is stored on its own in fewer bits, often one byte in place of four. The result is a scalar code. It saves memory, and scores computed from it drift further from the true ones as the bits get fewer.

To score a paper, turn each of its cells back into the cell's middle, and take the dot product with the query. The query itself is never shortened. There is only one of it, so its 384 full numbers cost nothing worth saving.

Each of those middles is a little wrong, some too high and some too low, and 384 small errors partly cancel. Whether enough of them cancel to keep the ten nearest papers is a thing to measure. The codes below match those of faiss's 8-bit scalar quantizer exactly, and the recall printed after them is what the ranking kept.

[Example: one-byte-by-hand](../examples/one-byte-by-hand.py)

Very little was lost. At {{out:one-byte-by-hand:bytes_per_vector}} bytes a paper, recall at ten is {{out:one-byte-by-hand:recall_titles}} for title queries and {{out:one-byte-by-hand:recall_abstracts}} for abstract queries, and {{out:one-byte-by-hand:titles_found}} of the 2,000 titles bring back their own paper, as many as [exact search finds](#find-a-title). To stay readable, the script turns every code back into full numbers before it scores, so it shows the recall and not the saving. faiss turns them back as it scans and holds only the bytes.

If a quarter of the memory per paper is enough for you, take the one-byte codes and go straight to [rescoring](#rescore-the-short-list). By arithmetic, in the opening's 1 GB a million papers now take 0.384 GB. Ten million would take 3.84 GB, and for those a byte a number is still too much.

## Cut a vector into parts {#product-codes}

To get below one byte a number, several numbers have to share a byte. Eight numbers can't be squeezed into one byte separately, but that byte can point to one of 256 typical groups of eight, and the closest of those can stand in for them.

The list it points into is a codebook. A **codebook** is a numbered list of typical vectors, learned from data. Storing the number of the nearest entry in place of a vector saves space and loses the difference between the two. **Product quantization** is a way to shorten a vector: it is cut into parts, and each part is stored as the number of the nearest entry in that part's own list of typical values. The result is a product code. A few dozen bytes can stand for hundreds of numbers. The method comes from [*Product Quantization for Nearest Neighbor Search*](https://inria.hal.science/inria-00514462v2/document), published in 2011, which learns each part's list separately with k-means.

Work one code by hand. The vector is (0.5, 0.3, 0.4, 0.6), cut into two parts of two, and each part has a codebook of three centres, all invented. The query is (0.6, 0.4, 0.2, 0.7), cut the same way.

| Part | Centre | Values | Squared distance to the part | Dot product with the query's part |
| --- | --- | --- | --- | --- |
| 1 | 0 | (0.0, 0.0) | 0.34 | 0.00 |
| 1 | 1 | (0.6, 0.2) | 0.02 | 0.44 |
| 1 | 2 | (0.2, 0.6) | 0.18 | 0.36 |
| 2 | 0 | (0.9, 0.1) | 0.50 | 0.25 |
| 2 | 1 | (0.1, 0.9) | 0.18 | 0.65 |
| 2 | 2 | (0.5, 0.5) | 0.02 | 0.45 |

Centre 1 is nearest to the first part and centre 2 to the second, so the code is (1, 2): two bytes for four numbers. To score the paper, add the two dot products that its code names, 0.44 + 0.45 = 0.89. The true dot product is 0.92, so the estimate is 0.03 low. The last column doesn't depend on the paper. It is worked out once for each query, and after that every paper costs a few additions.

Centre 1 of part 2 scores higher, 0.65, and it's tempting to store that one. But a paper is encoded before anyone has asked a question, so there is no query to score with. The nearest centre is the choice that loses least of the part, whatever is asked later. Here the higher-scoring centre would have given 1.09, which is 0.17 too high. So codebooks are trained and papers encoded by squared distance, and the dot product is used only to search. faiss [trains its codebooks the same way](https://raw.githubusercontent.com/facebookresearch/faiss/v1.16.1/faiss/impl/ProductQuantizer.cpp), whatever measure the index searches with.

For the collection we cut the 384 numbers into 48 parts of eight, with 256 centres for each part. The codebooks are trained with ten rounds of [k-means](#k-means-by-hand) on 10,000 papers drawn at random, and then all 100,000 papers are encoded.

[Example: product-codes-by-hand](../examples/product-codes-by-hand.py)

A paper now takes {{out:product-codes-by-hand:code_bytes}} bytes, one thirty-second of its vector, and the codebooks add {{out:product-codes-by-hand:codebook_bytes}} bytes once. The price is steep: recall at ten for titles is {{out:product-codes-by-hand:recall_titles}}, so more than half of the right papers are missing from a page of results. Yet {{out:rescore-depth:product_depth_10_titles_found}} of the 2,000 titles still bring back their own paper. How can a code that loses half of the ten almost never lose that one?

Compare the size of its mistakes with the distance between papers. Suppose that a code can push any score up or down by as much as 5 points. The first paper scores 90 and the second 60. At worst the first falls to 85 and the second rises to 65, and their order holds. The tenth paper scores 41 and the eleventh 40. Push one down by 2 and the other up by 2, and the eleventh has taken the tenth's place. The mistakes are the same size in both places. Only the room between the papers differs.

That is what the collection looks like, measured in the example in [the next section](#rescore-the-short-list), on a scale where a paper scored against itself gives about 4 million. For the median title, the first paper leads the second by {{out:rescore-depth:place_1_leads_2_titles_thousands}} thousand, and the tenth leads the eleventh by {{out:rescore-depth:place_10_leads_11_titles_thousands}} thousand. The code's error varies from paper to paper by about {{out:rescore-depth:product_error_spread_titles_thousands}} thousand within a query (its standard deviation).

So the codes shuffle the places near the tenth, where a lead of {{out:rescore-depth:place_10_leads_11_titles_thousands}} thousand sits inside an error of {{out:rescore-depth:product_error_spread_titles_thousands}} thousand, and they hardly move the first, which leads by about six times that error. A title's first paper is usually its own, and it stays in the ten for {{out:rescore-depth:product_keeps_place_1_titles_percent}}% of titles. The paper in tenth place stays for {{out:rescore-depth:product_keeps_place_10_titles_percent}}%.

It follows that titles found is the wrong measure to trust on its own. An abstract has no paper of its own in the collection, and its first paper leads by only {{out:rescore-depth:place_1_leads_2_abstracts_thousands}} thousand, about half the error of {{out:rescore-depth:product_error_spread_abstracts_thousands}} thousand. The code keeps that paper for {{out:rescore-depth:product_keeps_place_1_abstracts_percent}}% of abstracts.

Better-trained codes may lose less; the ones here are trained for ten rounds and no more.

## Rescore the candidates {#rescore-the-short-list}

If the right papers are a little below the tenth place, take more than ten. Let the codes pick a longer list, called the candidates, and let the full vectors put it in order. **Rescoring** is a second pass that takes the candidates a search ranked first with shortened vectors and scores them again with the full ones. It repairs their order, but can't bring back an item that wasn't among them.

Here are four candidates for one query, invented again, in the order that the codes gave them:

| Candidate | Estimated score | Full score |
| --- | --- | --- |
| A | 0.91 | 0.88 |
| B | 0.90 | 0.95 |
| C | 0.89 | 0.80 |
| D | 0.85 | 0.93 |

On a page of three, the codes would show A, B and C, by their estimates. By full score the best three are B, D and A, and D was fourth. Rescoring four candidates puts it on the page. Rescoring three would have left it out, however exact the second scores were.

So the depth, the number of candidates rescored, sets how much comes back. At depth 10 nothing can, because the ten are only put in order. From there each step lets in papers that the error had pushed down.

[Example: rescore-depth](../examples/rescore-depth.py)

Each row rescores the candidates of all 2,000 title queries and all 2,000 abstract queries, against the 100,000 papers. The bar for the comparison below is 0.95 on titles.

| Candidates from product codes | Recall, titles | Titles found, of 2,000 | Recall, abstracts |
| --- | --- | --- | --- |
| 10 | {{out:rescore-depth:product_depth_10_recall_titles}} | {{out:rescore-depth:product_depth_10_titles_found}} | {{out:rescore-depth:product_depth_10_recall_abstracts}} |
| 20 | {{out:rescore-depth:product_depth_20_recall_titles}} | {{out:rescore-depth:product_depth_20_titles_found}} | {{out:rescore-depth:product_depth_20_recall_abstracts}} |
| 50 | {{out:rescore-depth:product_depth_50_recall_titles}} | {{out:rescore-depth:product_depth_50_titles_found}} | {{out:rescore-depth:product_depth_50_recall_abstracts}} |
| 100 | {{out:rescore-depth:product_depth_100_recall_titles}} | {{out:rescore-depth:product_depth_100_titles_found}} | {{out:rescore-depth:product_depth_100_recall_abstracts}} |
| 200 | {{out:rescore-depth:product_depth_200_recall_titles}} | {{out:rescore-depth:product_depth_200_titles_found}} | {{out:rescore-depth:product_depth_200_recall_abstracts}} |

Most of the loss was only disorder. Two hundred candidates are one paper in 500 of the collection, and with them recall on titles climbs from {{out:rescore-depth:product_depth_10_recall_titles}} to {{out:rescore-depth:product_depth_200_recall_titles}}. The gaps say why: the tenth paper leads the hundredth by {{out:rescore-depth:place_10_leads_100_titles_thousands}} thousand, about twice the spread of the error, so few of the true ten are pushed below that many others.

![Recall at ten for title queries rises with the rescoring depth for product codes, and the one-byte codes sit above them at depths 10 and 20.](../examples/figures/recall-against-rescoring-depth.svg "Recall at ten on title queries against papers rescored with the full vectors, for one-byte codes and product codes")

{{fig:recall-against-rescoring-depth}} draws the titles column and adds the one-byte codes, which need almost no help: {{out:rescore-depth:one_byte_depth_10_recall_titles}} at depth 10 and {{out:rescore-depth:one_byte_depth_20_recall_titles}} at 20. The product line climbs steeply at first and then flattens, so each further gain costs more candidates than the last.

To compare the two codes, hold both to at least 0.95 on titles, a bar for this comparison only. The one-byte codes pass at depth 10 and the product codes at 200. At 100,000 papers, each query scans, by arithmetic, 38.4 MB of one-byte codes and then rescores 10 full vectors, 15,360 bytes. Product codes scan 4.8 MB and rescore 200 full vectors, 307,200 bytes. Product codes have less to scan and leave more to the full vectors. As with [comparisons](#graph-against-clusters), a count of bytes doesn't say which is faster.

Those scans read every code because that is the cleanest way to see what a code loses. A service doesn't have to. Codes can stand in for the full vectors inside the lists of [chapter 3](#inverted-file) or the graph of [chapter 4](#neighbour-graph): the product quantization paper already combined its codes with an inverted file, and faiss has both pairings, as `IndexIVFPQ` and `IndexHNSWSQ`. A query then reads only part of the codes, and the losses add up, because the papers in unopened lists are missing before the codes blur the rest. Measure the recall of the pair, never of its halves.

## Choose a depth for your collection and your target {#a-depth-for-your-size}

Depth 200 passed a bar that we set for one comparison, and it doesn't pass the book's. The target from [chapter 3](#nprobe-dial) is recall of 0.97 on the 1,000 tuning abstracts. On the 100,000-paper collection, product codes at depth 200 reach {{out:deeper-for-more-papers:papers_100000_depth_200_tuning_recall_abstracts}}, and they need {{out:deeper-for-more-papers:papers_100000_depth_at_target}} candidates to reach the target. Before you copy a depth, ask which bar it passed, and on which queries.

Ask also how many papers it was measured on. Codes are for collections too large for memory, and all of these recalls come from one that fits. If 20 papers score between the tenth and some lower score, then doubling the collection with papers like the ones it has puts about 40 there. The code's error is as large as before, but twice as many papers are close enough for it to lift over the tenth. A list that was deep enough no longer is.

The next example finds the depth that reaches the book's target in a quarter of the collection, in half of it, and in all of it, in steps of 50. Each size gets codebooks and codes of its own.

[Example: deeper-for-more-papers](../examples/deeper-for-more-papers.py)

| Papers | Recall at depth 200, tuning abstracts | Depth that reaches 0.97 | Recall there, tuning abstracts | Recall there, judging abstracts |
| --- | --- | --- | --- | --- |
| 25,000 | {{out:deeper-for-more-papers:papers_25000_depth_200_tuning_recall_abstracts}} | {{out:deeper-for-more-papers:papers_25000_depth_at_target}} | {{out:deeper-for-more-papers:papers_25000_at_target_tuning_recall_abstracts}} | {{out:deeper-for-more-papers:papers_25000_at_target_judging_recall_abstracts}} |
| 50,000 | {{out:deeper-for-more-papers:papers_50000_depth_200_tuning_recall_abstracts}} | {{out:deeper-for-more-papers:papers_50000_depth_at_target}} | {{out:deeper-for-more-papers:papers_50000_at_target_tuning_recall_abstracts}} | {{out:deeper-for-more-papers:papers_50000_at_target_judging_recall_abstracts}} |
| 100,000 | {{out:deeper-for-more-papers:papers_100000_depth_200_tuning_recall_abstracts}} | {{out:deeper-for-more-papers:papers_100000_depth_at_target}} | {{out:deeper-for-more-papers:papers_100000_at_target_tuning_recall_abstracts}} | {{out:deeper-for-more-papers:papers_100000_at_target_judging_recall_abstracts}} |

With four times the papers, the list has to be twice as deep: {{out:deeper-for-more-papers:papers_25000_depth_at_target}} candidates become {{out:deeper-for-more-papers:papers_100000_depth_at_target}}. Don't extend that pattern to ten million. Three sizes show the direction, and they don't give a formula. The two smaller sizes also fall a little short on the judging half, the same warning as in [chapter 3](#clusters-in-service) against a setting that barely passes.

Choose your depth on your own collection at the size it will serve, with a little room above the target. A reasonable rule is to measure it again once the collection has grown by half. If you can't run exact search over all of it for every query, run it for a few hundred queries, one batch at a time from disk. It is slow, but you need it only when you tune.

## Keep the full vectors on disk {#full-vectors-on-disk}

Rescoring has brought back a problem. It needs the full vectors, and those are what didn't fit. If they stay in memory, the codes are an addition and not a saving. But rescoring reads only a few of them for each query, so they can wait in a file.

Here is the whole count for the opening's 1 GB, from the rule in [the first section](#where-the-bytes-go). It is arithmetic again, with the codebooks' {{out:product-codes-by-hand:codebook_bytes}} bytes taken off for product codes, and rounded down to the thousand.

| What memory holds for each paper | Bytes a paper | Papers in 1 GB | With an 8-byte number each |
| --- | --- | --- | --- |
| Full vector | 1,536 | 651,000 | 647,000 |
| One-byte code, full vector on disk | 384 | 2,604,000 | 2,551,000 |
| One-byte code and full vector | 1,920 | 520,000 | 518,000 |
| Product code, full vector on disk | 48 | 20,825,000 | 17,850,000 |
| Product code and full vector | 1,584 | 631,000 | 627,000 |

The rows that keep the full vector in memory hold fewer papers than having no codes at all. With the vectors on disk, the million papers of the opening fit as one-byte codes, with room to spare, and that is the code to take, since it loses less. Of the codes in this table, only product codes fit ten million. The last column matters most for the smallest code: eight bytes add a sixth to a product code. A graph's {{out:ef-sweep:link_bytes_per_paper}} bytes of links would be three times a product code.

A memory-mapped file lets the program treat the file as an array, and the operating system fetches the parts that are touched. Here the candidates are the first 20 by one-byte code for each title, and only those rows are read from the array.

[Example: rescore-from-disk](../examples/rescore-from-disk.py)

Every title gets the same ten papers as it did from memory, and the 20 vectors for a query come to {{out:rescore-from-disk:bytes_asked_for_per_query}} bytes. The disk reads more than that, because a file is read in whole pages. Take pages of 4,096 bytes, a common size. Vectors of 1,536 bytes lie end to end across them, and two in every eight cross from one page into the next. So on average a vector touches one page, and a second for the two in eight that cross: {{out:rescore-from-disk:pages_touched_per_vector_average}} pages, or 5,120 bytes.

Treat that as a floor. When a vector is cold, meaning that none of its pages is in memory yet, the system may guess that you're reading the file in order and fetch the pages that follow as well. On Linux with the default settings, a cold vector can bring in many times the pages it touches. Nearly all of that is waste, because the next candidate lies somewhere else. So tell the system that your reads will jump about, as the script does with [`MADV_RANDOM`](https://man7.org/linux/man-pages/man2/madvise.2.html), which the manual describes as advice to "expect page references in random order". With it, the cold vectors brought in only the pages they touched.

No timings are given here, because a test that reuses the same queries will flatter your disk: pages that have been read stay in memory while there is room. Before you rely on the disk, restart the server or clear its file cache, send queries it hasn't seen, and record the bytes read and the slowest answers.

## Retrain the codebooks, then encode every paper again {#codes-belong-to-codebooks}

Collections change, and a codebook learned from last year's papers may fit this year's less well. Training a new one takes only a sample, and replacing a small file looks harmless. It is the most destructive step in this chapter.

Go back to the code (1, 2) from [the worked case](#product-codes). Its second number points to centre 2 of part 2, which is (0.5, 0.5). Suppose that the new training finds exactly the same centres, but lists the last two in the other order. Now 2 points to (0.1, 0.9). The paper hasn't changed and its code hasn't changed, and its estimate goes from 0.89 to 1.09. Every paper in the collection is misread in this way, in up to 48 places at once.

To see how bad it gets, train a second set of codebooks on a different random 10,000 papers. Search once with the old codes left in place, and once after encoding every paper again.

[Example: retrain-the-codebooks](../examples/retrain-the-codebooks.py)

With only the codebooks replaced, the codes are read with the wrong centres, and recall on titles falls from {{out:rescore-depth:product_depth_10_recall_titles}} to {{out:retrain-the-codebooks:only_codebooks_replaced_depth_10_recall_titles}}. Rescoring can't rescue it: at depth 200, {{out:retrain-the-codebooks:only_codebooks_replaced_depth_200_titles_found}} of the 2,000 titles find their own paper. No error is raised. Each answer is still a page of ten real papers, and the full vectors even put them in the right order.

Encoding every paper again restores the answers. Recall at depth 200 is {{out:retrain-the-codebooks:codebooks_and_codes_replaced_depth_200_recall_titles}}, against {{out:rescore-depth:product_depth_200_recall_titles}} with the first codebooks.

A code belongs to the codebooks that made it, so treat the two as one thing. Encode every paper again with the new codebooks, into a new set of codes, and switch both at once. And since the accident makes no noise, give it some. Store with the codes a fingerprint of their codebooks, which is a short hash of the bytes, and compare it whenever the two are loaded. If they differ, don't serve. The script's last two lines make that comparison: they print yes for the old codes with the old codebooks, and no for the old codes with the new ones. The one-byte codes need the same care, because a cell means nothing without the lowest value and the span that it was cut from.

Encoding again needs the full vectors. That is a second reason to keep them, even for a service that never rescores.

## Run codes in service {#codes-in-service}

Keep these five records with the index. Each would show a fault in the codes that a page of results hides.

1. **The pair.** Record the fingerprint of the codebooks, or of the lowest values and spans, with the codes, along with the sample they were trained on and its date. Refuse to load a pair that doesn't match.

2. **Recall at the depth you serve.** A reasonable start is to keep one fixed set of titles and abstracts, search for them each month, and compare the answers with exact search over the current papers. A fall has two likely causes. If the collection has grown, try a deeper list first, which costs no rebuild. If the depth that used to work no longer does at a similar size, train again on current papers and encode all of them.

3. **The share of new papers outside the range.** In a one-byte code, a number beyond the lowest or highest value is clipped to the end cell. Expect a small share of papers with at least one such number even when nothing has changed, since each has 384 chances. Note the share in the first weeks after a build, and watch for a rise. A rise is a reason to measure recall, and a fall in recall is the reason to rebuild.

4. **Bytes a paper, and papers left.** Record what the running index takes in memory, divided by its papers, and compare it with your arithmetic. Something you didn't count, such as paper numbers or a second copy, shows up here. Plan the move to a smaller code while there is still room to hold both.

5. **Where the full vectors are.** They are the largest file and look like the one to delete. Without them you can't rescore, so title recall on these product codes returns to {{out:product-codes-by-hand:recall_titles}}, and you can't encode again. If someone decides to drop them, write down both consequences with the decision.

**The decisions this chapter made:**

- Full vectors stay in memory while they fit. After that come one-byte codes, and smaller codes only when one-byte codes don't fit either. Product codes are one kind, and [chapter 7](#what-each-byte-buys) sets them beside another.
- Codes are always rescored, and the full vectors wait on disk.
- A rescoring depth is given with its target, its queries and the number of papers it was measured on. The choice for codes of a single bit a number is made in [chapter 7](#the-depth-to-rescore).
- Codes and the codebooks that made them are replaced together or not at all.
