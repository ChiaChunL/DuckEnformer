# DuckEnformer genomic partitions

DuckEnformer, DuckEnformer-SFT and CNN-only used the same genomic intervals and 196,608-bp input windows from the ASM874695v1 duck assembly. The dataset identifier is `duck_l197k_stride50-251225`.

| Split | Contig intervals | Input windows |
| --- | ---: | ---: |
| Training (`train`) | 379 | 8,900 |
| Validation (`valid`) | 195 | 904 |
| Test (`test`) | 202 | 896 |
| Total | 776 | 10,700 |

[contigs.bed](contigs.bed) lists the genomic intervals assigned to each split. [sequences.bed](sequences.bed) lists the input windows in their original order. Both files have four tab-separated columns without a header, giving the reference sequence name, start, end and split. Coordinates are zero-based and the end is exclusive.

Different intervals on one chromosome can belong to different splits. Windows within a split can overlap at the 98,304-bp stride. Each window lies within exactly one interval of its own split. No intervals overlap between splits.

[windows_to_contigs.tsv](windows_to_contigs.tsv) maps every window to its containing interval. The first and sixth columns are one-based row numbers in the two BED files. Genomic coordinates follow the same convention as the BED files.

[statistics.json](statistics.json) gives dataset dimensions. [targets.txt](targets.txt) lists the 240 output tracks in training order. Its file column contains BigWig basenames. Resolve them against the extracted tracks before preparing records.

The [DuckEnformer repository](https://github.com/ChiaChunL/DuckEnformer) provides the training code and configurations. The [Zenodo record](https://zenodo.org/records/25079027) provides the BigWig tracks and three trained checkpoints. The split files contain coordinates and metadata only.
