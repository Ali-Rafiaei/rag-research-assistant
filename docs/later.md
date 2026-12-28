# Later

Ideas worth doing, but not now. Each one says what it would fix and how we'd know it helped.

## OCR for scanned PDFs
- **Problem:** scanned pages are images, so no text is extracted and the PDF is skipped.
- **Idea:** run OCR only on pages where normal extraction finds no text.
- **Watch out for:** speed on a CPU-only Space, and misread characters ending up in answers.
- **Check:** questions about a scanned copy of a paper vs. the original.

## Tables and figures
- **Problem:** table text is usually extracted, but its rows and columns get scrambled. Figures are images, so only their captions are searchable.
- **Idea:** a layout-aware parser for tables, and a vision model that describes each figure. OCR alone only reads the words inside a figure.
- **First candidate:** Docling (`langchain-docling`), which also handles columns and scans. It is a much heavier install than `pypdf`.
- **Check:** the results-table questions in the evaluation set.

## Text that crosses a page break
- **Problem:** pages are split separately, so a sentence that continues on the next page is cut in two. Chunk overlap doesn't help, because it only applies within a page.
- **Idea:** join the pages before splitting, track where each page starts, and cite ranges such as "pp. 3-4".
- **Check:** retrieval scores before and after.

## Pin every package on the Space
- **Problem:** the Space pins only direct dependencies, so a rebuild can pull newer indirect ones than CI tested.
- **Idea:** generate `requirements.txt` from `uv.lock`.
- **Watch out for:** ZeroGPU supports only certain `torch` versions, so leave `torch` to the platform.
- **Check:** deploy to a separate test Space first.
