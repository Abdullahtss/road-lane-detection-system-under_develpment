import fitz
doc = fitz.open(r'd:\semester8\fundamentals of autonomous robots\Assignment _Roadlane\First Programming Assignment.pdf')
for i, page in enumerate(doc):
    print(f'--- PAGE {i+1} ---')
    print(page.get_text())
