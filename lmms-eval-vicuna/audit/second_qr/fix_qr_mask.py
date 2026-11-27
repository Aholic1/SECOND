"""One-line fix for an already-installed QR patch (run from lmms-eval-vicuna/).

SECOND's recursion receives pad_token_ids=None (llava.py passes `pad_token_id`, the recursion pops
`pad_token_ids`), so the generic-prompt pass must not build its mask from it. Use an all-ones mask of the
same dtype/device as the real one, which is what the original forward gets for a single, unpadded question.
"""
import py_compile
import sys
from pathlib import Path

p = Path("LLaVA-NeXT/llava/model/language_model/llava_recursion.py")
old = "                            attention_mask=qr_ids.ne(pad_token_ids),\n"
new = ("                            attention_mask=None if attention_mask is None else torch.ones(\n"
       "                                qr_ids.shape, dtype=attention_mask.dtype, device=attention_mask.device\n"
       "                            ),\n")
text = p.read_text()
if text.count(new) == 1:
    sys.exit("already fixed")
if text.count(old) != 1:
    sys.exit(f"expected the old line once, found {text.count(old)}; nothing changed")
p.write_text(text.replace(old, new))
py_compile.compile(str(p), doraise=True)
print("fixed: generic-prompt pass now uses an all-ones attention mask")
