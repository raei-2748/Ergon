# IJHSR submission checklist (Ergon Mini)

Journal: IJHSR – Business and Social Sciences (https://ijhsr.terrajournals.org/submissions.html).
Submission file: `Wang_Ray.docx`, built inside IJHSR's official research template (`template/IJHSR_Research_Template.docx`).
Source of truth: `main_ijhsr.tex`. Rebuild the Word file with `python build_docx.py` (needs pandoc 3 and python-docx), then open it in Word and export `Wang_Ray.pdf`. Figures: `python paper/ijhsr/make_ijhsr_figures.py` from the repo root.
The `Wang_Ray.pdf` in the repo is a LibreOffice preview of the Word file; re-export from Word before submitting so Arial is embedded.

## Already done in the draft
- Required headings in template order: Abstract, Keywords, Glossary, Introduction, Literature Review, Methods, Results and Discussion, Conclusion, AI Acknowledgement, Acknowledgements, References, Authors.
- Abstract is one paragraph, 192 words, no citations.
- Five keywords, general field first, then subfield, separated by commas.
- Built in the official template's own styles (Style1 headings, Style2 subheadings, Normal 10 pt Arial body), single column, single spacing, 11 pages (limit 15).
- Superscript numbered citations after punctuation, numbered in order of first use, ranges compressed (e.g. 3–5), ACS style with DOIs.
- Every figure and table is cited in the text, captions lead with the main finding, figure captions include a creation statement naming Python, matplotlib and Claude.
- Table captions above tables, figure captions below figures.
- Software versions stated in Methods; dataset (AEMO NEMWEB) cited.
- PDF named `Wang_Ray.pdf`; figures and the four equations exported as separate 300+ dpi PNGs in `figures/`.

## Only you can do these
1. Get Plínio's sign-off on the venue (a student journal first likely rules out IJFE for this paper).
2. Rewrite the text in your own words, and complete the AI Acknowledgement truthfully. IJHSR screens every submission for AI use.
3. Fill the author block: school name and full address, mentor, and a personal (not school) email.
4. Open and check every reference against the original source. IJHSR may reject papers with unverifiable references. Add the NEMWEB access date in `references_ijhsr.bib`.
5. Check the 4.3% margin source: the draft now says "food manufacturers", because the Oxford Economics report appears to be national, not South Australian.
6. Optional author bio, up to 50 words.
7. Prepare 3 to 6 suggested reviewers in finance or energy economics (name, institution, location, email). The official template says IJHSR requires this. Plínio is the right person to suggest them.
8. Submit through the Terra Journals App (not email). Enter the abstract and keywords in the online form exactly as they appear in the PDF.
9. Email the figure and equation PNGs as separate attachments, as the template asks.
10. Publication fee is USD 350, charged only after acceptance.
