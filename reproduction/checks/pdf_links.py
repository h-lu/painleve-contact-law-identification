"""Check that the complete paper has valid internal links and no companion PDF."""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

from pypdf import PdfReader


ROOT = Path(__file__).resolve().parents[1]


def check(directory):
    name = 'main.pdf'
    pdf = PdfReader(directory / name)
    counts = Counter()
    for number, page in enumerate(pdf.pages, 1):
        for ref in page.get('/Annots', []):
            annotation = ref.get_object()
            if annotation.get('/Subtype') != '/Link':
                continue
            action = annotation['/A']
            kind = action['/S']
            counts[kind] += 1
            if kind == '/URI':
                if not str(action['/URI']).startswith('https://'):
                    raise ValueError(f'Unexpected URL on {name} p. {number}')
                continue
            if kind != '/GoTo':
                raise ValueError(f'Unexpected noninternal action on {name} p. {number}: {kind}')
            dest = action['/D']
            if dest not in pdf.named_destinations:
                raise ValueError(f'Missing destination on {name} p. {number}: {dest}')
            if pdf.get_destination_page_number(pdf.named_destinations[dest]) < 0:
                raise ValueError(f'Missing target page for {dest} on {name} p. {number}')
    if not counts['/GoTo']:
        raise ValueError('No internal links found')
    print(f"{name}: {len(pdf.pages)} pages, {counts['/GoTo']} internal links, "
          f"{counts['/URI']} web links, no external-PDF links")


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path, nargs='?', default=ROOT)
    check(parser.parse_args().directory)
