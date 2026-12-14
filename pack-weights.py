#!/usr/bin/env python3
"""Pack the published GGUF image into visible ODS cells and index its tensors."""

import base64
from hashlib import file_digest
import math
from pathlib import Path
import sys
from xml.sax.saxutils import escape
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

from gguf import GGUFReader


SOURCE = 'https://huggingface.co/ggml-org/Qwen3.5-0.8B-GGUF/blob/1c0b5292de5ccd62235595d1557c0d70d46c3d9d/Qwen3.5-0.8B-Q4_0.gguf'
SHA256 = '57d1997790d1744fba5b40a7317df71ea5e2acee28c47e78f0cce39c0703f8cf'
CHUNK_BYTES = 18_000
MIME = 'application/vnd.oasis.opendocument.spreadsheet'
ODF = 'urn:oasis:names:tc:opendocument:xmlns'


def cell(value, header=False):
    style = ' table:style-name="header"' if header else ''
    if isinstance(value, (int, float)):
        return f'<table:table-cell{style} office:value-type="float" office:value="{value}"/>'
    return f'<table:table-cell{style} office:value-type="string"><text:p>{escape(value)}</text:p></table:table-cell>'


def formula(text, result):
    return f'<table:table-cell table:formula="of:={text}" office:value-type="float" office:value="{result:.16g}"/>'


def raw_row(cells):
    return '<table:table-row>' + ''.join(cells) + '</table:table-row>\n'


def row(*values, header=False):
    return raw_row(cell(value, header) for value in values)


def sheet(name, columns):
    return f'<table:table table:name="{name}">' + ''.join(
        f'<table:table-column table:style-name="{style}"/>' for style in columns
    )


def pack(source, destination):
    with source.open('rb') as original:
        digest = file_digest(original, 'sha256').hexdigest()
    if digest != SHA256:
        raise ValueError('Source GGUF does not match the published SHA-256.')
    nbytes = source.stat().st_size
    reader = GGUFReader(source)
    floats = next(t for t in reader.tensors if t.name == 'output_norm.weight')
    gains = floats.data.flatten().tolist()
    epsilon = reader.fields['qwen35.attention.layer_norm_rms_epsilon'].contents()
    sample = [round(math.sin(i * 0.37) + 0.25 * math.cos(i * 0.11), 12) for i in range(len(gains))]
    rms = math.sqrt(sum(x*x for x in sample) / len(sample) + epsilon)

    temporary = destination.with_suffix('.partial')
    try:
        with ZipFile(temporary, 'w', ZIP_DEFLATED, compresslevel=1) as book:
            book.writestr('mimetype', MIME, compress_type=ZIP_STORED)
            book.writestr('META-INF/manifest.xml', f'''<?xml version="1.0" encoding="UTF-8"?>
<manifest:manifest xmlns:manifest="{ODF}:manifest:1.0" manifest:version="1.3">
<manifest:file-entry manifest:full-path="/" manifest:media-type="{MIME}" manifest:version="1.3"/>
<manifest:file-entry manifest:full-path="content.xml" manifest:media-type="text/xml"/>
</manifest:manifest>''')
            with book.open('content.xml', 'w', force_zip64=True) as xml:
                def write(text):
                    xml.write(text.encode('utf-8'))

                write(f'''<?xml version="1.0" encoding="UTF-8"?>
<office:document-content xmlns:office="{ODF}:office:1.0" xmlns:table="{ODF}:table:1.0" xmlns:text="{ODF}:text:1.0" xmlns:style="{ODF}:style:1.0" xmlns:fo="{ODF}:xsl-fo-compatible:1.0" xmlns:of="{ODF}:of:1.2" office:version="1.3">
<office:automatic-styles>
<style:style style:name="label" style:family="table-column"><style:table-column-properties style:column-width="2.65in"/></style:style>
<style:style style:name="wide" style:family="table-column"><style:table-column-properties style:column-width="8in"/></style:style>
<style:style style:name="short" style:family="table-column"><style:table-column-properties style:column-width="1.25in"/></style:style>
<style:style style:name="tensor" style:family="table-column"><style:table-column-properties style:column-width="3in"/></style:style>
<style:style style:name="header" style:family="table-cell"><style:table-cell-properties fo:background-color="#194D3B"/><style:text-properties fo:color="#ffffff" fo:font-weight="bold"/></style:style>
</office:automatic-styles><office:body><office:spreadsheet>''')
                write(sheet('Model', ['label', 'wide']))
                write(row('Qwen 3.5 0.8B', 'Spreadsheet checkpoint', header=True))
                for label, value in [
                    ('Filename', 'Qwen3.5-0.8B-Q4_0.gguf'), ('Source', SOURCE), ('License', 'Apache-2.0'),
                    ('Byte count', nbytes), ('SHA-256', digest), ('Tensors', len(reader.tensors)),
                    ('Stored parameter elements', sum(int(t.n_elements) for t in reader.tensors)),
                    ('Bytes per block', CHUNK_BYTES), ('Blocks', math.ceil(nbytes / CHUNK_BYTES)),
                    ('Weight Bytes', 'Column C stores ordered Base64 blocks of the entire GGUF file, including the tokenizer.'),
                    ('Tensor Index', 'Maps each tensor to its byte offset, size, and first and last rows on Weight Bytes.'),
                    ('RMSNorm', 'Recalculates one Qwen operation from the actual checkpoint gains and an editable sample vector.'),
                    ('Chat', 'Start the companion chat launcher to recover the GGUF from these cells and load it into llama.cpp.'),
                ]:
                    write(row(label, value))
                write('</table:table>')

                write(sheet('Tensor Index', ['tensor', 'short', 'label', 'short', 'short', 'short', 'short']))
                write(row('GGUF tensor', 'Type', 'Dimensions', 'Byte offset', 'Bytes', 'First block row', 'Last block row', header=True))
                for tensor in reader.tensors:
                    start, size = int(tensor.data_offset), int(tensor.n_bytes)
                    write(row(tensor.name, tensor.tensor_type.name, ' × '.join(map(str, tensor.shape.tolist())),
                              start, size, start // CHUNK_BYTES + 2, (start + size - 1) // CHUNK_BYTES + 2))
                write('</table:table>')

                write(sheet('RMSNorm', ['short', 'short', 'label', 'label', 'short', 'short']))
                write(row('Final RMSNorm', 'Qwen 3.5', header=True))
                write(row('Lane gain', 'output_norm.weight from the published GGUF, in its runtime representation.'))
                write(row('Sample input', 'Edit any value in column B to recalculate. This example uses a synthetic activation vector.'))
                write(row('', '', '', '', 'Epsilon', epsilon))
                write(raw_row([cell('')] * 4 + [cell('RMS'), formula(f'SQRT(SUMSQ([.B8:.B{7+len(gains)}])/{len(gains)}+[.F4])', rms)]))
                write(row(''))
                write(row('Lane', 'Sample input', 'Checkpoint gain', 'Normalized activation', header=True))
                for index, (activation, gain) in enumerate(zip(sample, gains)):
                    r = index + 8
                    write(raw_row([cell(index), cell(activation), cell(gain),
                                   formula(f'[.B{r}]*[.C{r}]/[.$F$5]', activation*gain/rms)]))
                write('</table:table>')

                write(sheet('Weight Bytes', ['short', 'short', 'wide', 'short']))
                write(row('Block index', 'Byte offset', 'Base64 payload', 'Decoded bytes', header=True))
                with source.open('rb') as original:
                    for index, block in enumerate(iter(lambda: original.read(CHUNK_BYTES), b'')):
                        write(row(index, index * CHUNK_BYTES, base64.b64encode(block).decode('ascii'), len(block)))
                write('</table:table></office:spreadsheet></office:body></office:document-content>')
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)


if __name__ == '__main__':
    pack(Path(sys.argv[1]), Path(sys.argv[2]))
