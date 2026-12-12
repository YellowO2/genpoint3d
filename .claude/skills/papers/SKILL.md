---
name: papers
description: Find and read papers, code, datasets and priors, once, and keep what they say in references/. Use before any paper or dataset search, before opening any paper (arXiv link, id or title), and before answering from one read earlier.
---

# Papers

## 1. Check what we already have

references/README.md is the menu (one row per work), references/searches.md the search log (each search with its date and what it covered), references/<tag>/summary.md what a paper says. If these answer the question, stop there. If a summary lacks a detail, grep references/<tag>/source/ before going online. Do not repeat a search; extend it.

## 2. Search, when the question is which works exist

Start from the benchmarks the task's papers report on: find each benchmark's leaderboard and its best recent methods, then the newest strong papers on the task, their citations, 2026 surveys, then each candidate's paper and code.

For each candidate say how credible it is (a paper and released code, a venue, results others reproduced; a leaderboard entry with neither counts little) and how fast we could iterate with it: its training cost and run time (the work per example, not only its size), and whether it is pretrained so that it learns our task in few steps. 2025 work is probably outdated. Search for tools and generators too, not only released results (a dataset can be made with a public generator).

Write the search into references/searches.md: the question, the date, how it was searched (which sites and queries), what was found, and what was not checked. Add each work worth keeping as one row in its category's table in references/README.md (newest first); keep every work found, with a weak one's row shorter.

## 3. Read each paper that matters, from its source

For arXiv, fetch the TeX source, not the PDF or the HTML page: https://arxiv.org/src/<id> (a .tar.gz). Unpack it into references/<tag>/source/ (gitignored), with a short tag not taken yet, e.g. `molmo_motion`. If there is no TeX source, save the PDF's text as references/<tag>/source/paper.txt (pdftotext). If the paper's code matters, clone it into references/<tag>/repo/ (gitignored).

Find the entry file (main.tex or the one with \documentclass) and follow its \input and \include files: method, experiments, tables, appendix. Read the tables from the .tex, not from a summariser.

## 4. Write references/<tag>/summary.md

Short, plain, for this project:
- what it does, in 2 to 3 lines
- its key numbers, each with its table or section
- short quotes (under 15 words) with their section
- what it means for our design (docs/design.md): what to use, what to test, what it rules out
- how much was read (whole paper, which appendices, which code files)

Then add or update its row in references/README.md: name, arXiv id, one-line point, and the path to the summary.
