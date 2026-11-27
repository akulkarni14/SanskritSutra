# Option 2: Sanskrit-English embedding experiment

Actual measured run. Shared projection trained with symmetric contrastive loss; encoder frozen.
Selected epoch: 2 using development MRR@10. Test candidates/queries: 256.

| Method | Recall@5 | Recall@10 | MRR@10 | nDCG@10 |
|---|---:|---:|---:|---:|
| bm25 | 0.0312 | 0.0352 | 0.0228 | 0.0258 |
| base_dense | 0.2461 | 0.3516 | 0.1760 | 0.2169 |
| trained_dense | 0.3398 | 0.4258 | 0.2365 | 0.2815 |
| trained_hybrid | 0.3438 | 0.4375 | 0.2378 | 0.2851 |

## Limitations
- Translation retrieval proxy, not human-reviewed natural questions
- One aligned positive per query; other relevant passages unjudged
- Exact dedup only; near duplicates and pretraining contamination possible
- Bounded held-out candidate pool, not full 93k retrieval
- Projection training only; transformer frozen
- No semantic faithfulness claim

## Failure cases
- itihasa-test-11627: O Krishna, recollecting the duty of a Kshatriya, how can I from fear to day liberate the kings collected by me for the purpose of the god? (top candidate: itihasa-test-9725)
- itihasa-test-4424: They then all came to the fearfully roaring ocean which was as it were dancing with billows made by the winds and was, as it were laughing with masses of froth, created by the dashing of waves at the mountain cave. It was full of different water animals and birds. (top candidate: itihasa-test-4325)
- itihasa-test-6900: Parrying all the swift and strong arrows shot at him by Arjuna, Karna sent up a laud shout. And his great feat was applauded by all the warriors. (top candidate: itihasa-test-8539)
- itihasa-test-5719: O great monarch, we could not behold anything in the field, either favourable or unfavourable, owing to the thick darkness and especially on account of the dust, (top candidate: itihasa-test-8421)
- itihasa-test-7131: Out of compassion, took it home and brought it up. The lovely child grew up in the hermitage of the great Rishi. (top candidate: itihasa-test-2138)
- itihasa-test-9711: Wind is essence of the feet. The vital airs are made of wind. Wind is the essence of the sense of touch, and touch is the attribute of wind. (top candidate: itihasa-test-233)
- itihasa-test-5221: Who were intent speedily on going to the regions, by being killed in a fair fight, that are attained my means of sacrifices attended with profuse Dakshinas, and by means also of many such other rites, the foremost of which are Brahmacharya and the study of the Vedas. (top candidate: itihasa-test-3838)
- itihasa-test-11398: O king, there is the very sacred and ascetic surrounded, Ketumela, Medhaya also Gangadvara and the celebrated forest of Saindhava, frequented by the Brahmanas. (top candidate: itihasa-test-8445)
- itihasa-test-8271: Seated on that car. by the side of that Dasharha's hero, who held the bow called Sharnga, the two sons of Pandu shone highly beautiful, like the two Ashvins seated by the side of Vasava. (top candidate: itihasa-test-10422)
- itihasa-test-9608: From shamelessness good behaviour disappeared from among them. From their shamelessness, from their evil propensities, from their want of good conduct and virtuous vows, forgiveness, propensity and morality all forsook them. (top candidate: itihasa-test-11232)
- itihasa-test-6303: Thereafter the highly puissant Bhimasena regaining his senses, grasped, in that battle, a dreadful lance of golden staff and iron head. (top candidate: itihasa-test-9351)
- itihasa-test-6941: Those mighty warriors-all good shots and of unfailing aim-in a body and with a long line of war-chariots following them, advanced against Arjuna and began to pierce him with their sharp weapons. (top candidate: itihasa-test-9878)