# Pomegranate

A local search engine over all the files on my laptop. I ask questions in Claude Desktop; Claude calls Pomegranate's tools through MCP, and they search an index that lives on the laptop. Files and the index never leave the machine.

Laptop: Windows 11, i5-11400H, 16 GB RAM, GTX 1650 with 4 GB.

## What it does

- **Scans every drive** and records each file: path, size, dates and a fingerprint, so moved, renamed and copied files are recognised as the same file.
- **Reads text**: documents, PDFs page by page, code, Telegram chat exports and Claude Code sessions. Scanned pages, photos of documents and screenshots go through OCR (RapidOCR, PP-OCRv5 Cyrillic model: Kazakh, Russian, English).
- **Searches in two ways at once**: keywords (SQLite FTS5, plus a trigram index for file names) and meaning (bge-m3 vectors). The two lists are merged, then a reranker (bge-reranker-v2-m3, on the GPU) reorders the best candidates. Every result is labelled high, medium or low. When everything comes back low, the answer is "this is probably not on the laptop" instead of a guess.
- **Understands the question**: file types and time words in Russian, Kazakh and English ("фото с олимпиады в октябре", "pdf from last spring") raise matching files without throwing others away.
- **Knows projects**: finds project folders (git, package.json, Unity, Blender, Godot, Android Studio and others), names them from their README, page title or package, and accepts names I teach it ("my SAT site" = the satwhiteboard folder).
- **Has a timeline**: git commits, the last time Windows opened a file, Claude Code's copies of files before an edit, and the dates of chat messages. It answers "what did I download right after X" and "show this file before I added Y" (every version of a file from git, copies and backups).
- **Keeps private files private**: ID scans, receipts and bank cards are detected. Claude only gets a short safe summary; ИИН, card numbers, IBANs and API keys are masked in every snippet. Claude can open a private file on my screen for me to see; reading it itself needs my yes each time.
- **Gallery**: a local page of my own videos (9 frames each) and photos, sorted into phone videos, photos, screen recordings, renders and screenshots.

## Numbers (25 December 2026)

Output of `python stats.py`:

| | |
|---|---|
| Files indexed | 448,209 (208 GB on three drives) |
| Read in full | 300,855 |
| Searchable pieces | 1,511,403 (21,676 of them from OCR) |
| PDF pages | 69,799 |
| Scanned pages and images read by OCR | 18,852, from 6,090 files |
| Chat windows | 12,349 |
| Projects | 105, under 554 names |
| Git commits on the timeline | 288, from 12 repos |

## How well it works

`eval_run.py` scores the search on questions with known answers, on a test copy of about 1,200 of my files (`--test`). Each new method is tried on that copy before it touches the real index.

Latest run: the right file is in the top 3 for 22 of 29 questions (18 of 29 in first place). All 5 questions about things that are not on the laptop came back as "not found". Median search time 2.85 s.

The questions themselves are not in this repo: they name my own files.

## Not done yet

- Searching pictures by what they show (the image index here is an experiment; the first model squashed pictures and gave poor results).
- Video and audio: finding a moment in a video, songs, voice messages.
- Mail and the full Telegram export.

## Layout

```
mcp_server.py       the tools Claude calls: search, read, timeline, versions, teach, find_picture, ...
pom/config.py       drives, folders to skip, models, test mode
pom/scanner.py      file list, fingerprints, moves and copies
pom/extract.py      text from documents, PDFs and code
pom/textindex.py    pieces of text and the keyword index
pom/chats.py        Telegram exports and Claude Code sessions as windows of messages
pom/ocr.py, ocrindex.py   OCR of scans and screenshots
pom/embed.py, embedindex.py, vectors.py   meaning vectors
pom/rerank.py       the reranker
pom/search.py       the search: keyword + meaning + projects, merge, rerank, confidence
pom/qparse.py       file-type and time words in the question
pom/things.py       projects and their names
pom/timeline.py     commits, opened times, backups, chat dates, file versions
pom/private.py      private-file detection and masking
eval_run.py         the search test
test_setup.py       builds the test copy
gallery_build.py    the video and photo gallery
stats.py            the numbers above
```

The other top-level scripts are the steps that build the index (`scan.py`, `index_text.py`, `ocr_index.py`, `embed_index.py`, `things_build.py`, `timeline_build.py`) and checks I ran along the way (GPU, speed, OCR and model tests).

## Running it

It is set up for my laptop: drives, folder names and paths are in `pom/config.py`. To try it elsewhere, change the roots there, then run `scan.py`, `index_text.py`, `embed_index.py` and `setup_mcp.py`, and restart Claude Desktop. Python 3.13; packages in `requirements.txt`.

Most of the code was written together with Claude.
