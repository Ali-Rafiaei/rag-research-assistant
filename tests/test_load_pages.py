from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

from paperqa.ingest import load_pages


def write_pdf(path, page_texts):
    writer = PdfWriter()
    font = DictionaryObject(
        {
            NameObject("/Type"): NameObject("/Font"),
            NameObject("/Subtype"): NameObject("/Type1"),
            NameObject("/BaseFont"): NameObject("/Helvetica"),
        }
    )
    for text in page_texts:
        page = writer.add_blank_page(width=300, height=300)
        page[NameObject("/Resources")] = DictionaryObject(
            {NameObject("/Font"): DictionaryObject({NameObject("/F1"): font})}
        )
        content = DecodedStreamObject()
        content.set_data(f"BT /F1 12 Tf 20 200 Td ({text}) Tj ET".encode())
        page[NameObject("/Contents")] = writer._add_object(content)
    writer.write(path)


def test_each_page_becomes_one_document_with_its_page_number(tmp_path):
    path = str(tmp_path / "paper.pdf")
    write_pdf(path, [" First page ", "Second page"])

    pages = load_pages(path)

    assert [page.page_content for page in pages] == ["First page", "Second page"]
    assert [page.metadata for page in pages] == [
        {"source": path, "page": 0},
        {"source": path, "page": 1},
    ]
